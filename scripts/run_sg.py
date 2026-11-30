"""Run the Apollo 15 Whisper/CTC pipeline against every source in the mission catalog."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
import sys

from snapshot_sources import ROOT, rows

SHARE = Path(r"\\192.168.0.6\Misc\Projects\Apollo")
CATALOG = ROOT / "inputs/sg_runs/sources.tsv"
RUN = ROOT / "runs/sg"
FIRST = ("sg11/938-AAG", "sg13/410-AAA-tr3", "sg13/410-AAA-tr5", "sg17/771-AAA")


def exact_mp3_frames(path, cache, sha):
    # Count output PCM frames with the same FFmpeg decoder used by Apollo 15's Reader.
    key = f"decoded-ffmpeg|{sha}|0"
    if key not in cache.values:
        probe = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-nostats", "-i", str(path),
                                "-map", "0:a:0", "-af", "astats=measure_perchannel=none:measure_overall=Number_of_samples",
                                "-f", "null", "-"], capture_output=True, check=True)
        count = re.findall(rb"Number of samples:\s*(\d+)", probe.stderr)
        if len(count) != 1 or int(count[0]) <= 0:
            raise ValueError(f"Could not measure the decoded length of {path}")
        cache.values[key] = int(count[0])
        cache.changed = True
    return cache.values[key]


def archive_path(row, share):
    return share / "Mission Data" / f"Apollo {row['mission']}" / "Audio" / row["relative_path"]


def describe_source(row, path, stat, cache, sha, read_path):
    from audio_sources import Source, wav_layout
    if stat.st_size != int(row["size"]):
        raise ValueError(f"Archive size changed since inventory: {path}")
    rate, channels = int(row["sample_rate"]), int(row["channels"])
    if path.suffix.lower() == ".wav":
        layout = wav_layout(read_path)
        if (layout.rate, layout.channels) != (rate, channels):
            raise ValueError(f"Archive format changed: {path}")
        frames = min(layout.frames, (stat.st_size - layout.data_offset) // layout.block)
        fmt, container = layout.description, "wav"
    else:
        frames, fmt, container = exact_mp3_frames(read_path, cache, sha), "FFmpeg decoded float32", "mp3"
    cache.save()
    return Source(key=row["key"], collection=row["key"].split("/")[0], relpath=row["relative_path"],
                  path=str(path), sample_rate=rate, frames=frames, source_channels=channels,
                  mix="single_channel" if channels == 1 else "equal_weight_mean", container=container,
                  sample_format=fmt, content_sha256=sha, hash_origin="computed", size=stat.st_size,
                  mtime_ns=stat.st_mtime_ns, time_domain="sg_reel_elapsed_seconds", label=row["feed"])


def source_from(row, share, cache):
    path = archive_path(row, share)
    stat = path.stat()
    print(f"Opening {row['key']}  {path.name}", flush=True)
    return describe_source(row, path, stat, cache, cache.get(path), path)


def status():
    from collections import Counter
    counts = {}
    for p in (RUN / "timings").glob("*/sources/*/*/*/chunks/*/chunk.json"):
        receipt = json.loads(p.read_bytes())
        mission = receipt["source_key"].split("/")[0]
        c = counts.setdefault(mission, Counter())
        c["chunks"] += 1
        c["aligned_chunks"] += int(bool(receipt.get("alignment")))
        c["words"] += receipt["words"]
        c["failed_contexts"] += (receipt.get("alignment") or {}).get("failed_contexts", 0)
        c["source_seconds"] += receipt["owned_seconds"]
    print(json.dumps(counts, indent=2))


def run(args):
    engine = ROOT.parent / "Apollo_15/scripts"
    sys.path.insert(0, str(engine))
    from _bootstrap import install
    install()
    from audio_sources import HashCache
    from mission_asr import Settings, WhisperRecognizer
    from mission_align import Aligner, is_aligned
    from mission_store import Store
    import transcribe_run
    from transcribe_cli import CUDA_DIRS, add_cuda

    handles = add_cuda(CUDA_DIRS)
    settings = Settings()
    store = Store(RUN / "timings", RUN / "evidence")
    all_rows = {r["key"]: r for r in rows(CATALOG)}
    remaining = [r for r in all_rows.values() if not args.mission or r["mission"] in args.mission]
    # Start the newly added missions with reels containing flight dialogue.
    first_reels = ("sg7/archive-255-avt-07-03001", "sg8/archive-001-AAA", "sg9/archive-066-AAA",
                   "sg10/archive-094-AAA", "sg12/archive-359-AAA", "sg14/archive-442-AAA",
                   "sg16/archive-658-AAA")
    starters = [all_rows[k] for k in first_reels if k in all_rows and all_rows[k] in remaining]
    first = [all_rows[k] for k in FIRST if k in all_rows and all_rows[k] in remaining]
    represented = {r["mission"] for r in first}
    for row in starters + remaining:
        if row["mission"] not in represented:
            first.append(row)
            represented.add(row["mission"])
    remaining = [r for r in remaining if r not in starters]
    # Interleave missions so a slow network file cannot delay another mission's entire first pass.
    by_mission = [[r for r in remaining if r["mission"] == m] for m in dict.fromkeys(r["mission"] for r in remaining)]
    ordered = starters + [group[i] for i in range(max(map(len, by_mission), default=0)) for group in by_mission if i < len(group)]
    work = [(first, {"*": (0, 600)})]
    if not args.pilot_only:
        work.extend((ordered[i:i + 6], None) for i in range(0, len(ordered), 6))
    recognizer = aligner = None

    def get_recognizer(s):
        nonlocal recognizer
        if recognizer is None:
            recognizer = WhisperRecognizer(s)
        return recognizer

    def get_aligner():
        nonlocal aligner
        if aligner is None:
            aligner = Aligner()
        return aligner

    failed = []
    def process(sources, windows):
        for attempt in range(2):
            session = transcribe_run.run(store, settings, sources, windows=windows, group_hours=1.0,
                                         prep_workers=2, scope={"source_keys": [s.key for s in sources]},
                                         recognizer_factory=get_recognizer, aligner_factory=get_aligner,
                                         log=lambda line: print(line, flush=True))
            if store.stop_requested():
                return
            missing, present = transcribe_run.plan(store, settings, sources, windows, verify=True)
            if not missing and all(is_aligned(receipt) for _, receipt in present):
                return
            print(f"Incomplete chunks after {session}. See its failures.jsonl.", flush=True)
        failed.extend(s.key for s in sources)

    def prepare_batch(batch, cache):
        sources, unavailable = [], []
        for row in batch:
            if store.stop_requested():
                break
            try:
                sources.append(source_from(row, args.share, cache))
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                unavailable.append(row["key"])
                print(f"Source unavailable: {row['key']}: {e}", flush=True)
        return sources, unavailable

    with store.lock("sg-queue"), ThreadPoolExecutor(max_workers=1) as reader:
        (store.evidence / "STOP").unlink(missing_ok=True)
        cache = HashCache(store.evidence / "hash_cache.json")
        if not args.direct_archive:
            from sg_staging import Stage, staged_batches
            stage = Stage(RUN / "scratch/staging", store.stop_requested)
            stage.open()
            settings_id = store.resolve_settings(settings)
            phases = [(first, {"*": (0, 600)})]
            if not args.pilot_only:
                phases.append((ordered, None))
            for selection, windows in phases:
                with staged_batches(stage, selection, windows, args.share, cache, store,
                                    settings, settings_id, failed) as batches:
                    for sources in batches:
                        if store.stop_requested():
                            break
                        process(sources, windows)
                if store.stop_requested():
                    return
            if failed:
                raise SystemExit(f"Queue has incomplete sources: {sorted(set(failed))}")
            print("Selected run verified.", flush=True)
            return
        print("Direct archive mode selected: preparation workers read the archive.", flush=True)
        ready = reader.submit(prepare_batch, work[0][0], cache)
        for index, (_, windows) in enumerate(work):
            if store.stop_requested():
                print("Queue stopped. Published chunks are reusable.", flush=True)
                return
            sources, unavailable = ready.result()
            failed.extend(unavailable)
            if index+1 < len(work):
                ready = reader.submit(prepare_batch, work[index+1][0], cache)
            if not sources:
                continue
            process(sources, windows)
            if store.stop_requested():
                return
        if failed:
            raise SystemExit(f"Queue has incomplete sources: {sorted(set(failed))}")
    print("Selected run verified.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "status", "stop"])
    parser.add_argument("--share", type=Path, default=SHARE)
    parser.add_argument("--mission", choices=sorted({r["mission"] for r in rows(CATALOG)}, key=int), action="append")
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--direct-archive", action="store_true", help="Bypass the SSD staging queue for rollback")
    args = parser.parse_args()
    if args.action == "status":
        status()
    elif args.action == "stop":
        (RUN / "evidence").mkdir(parents=True, exist_ok=True)
        (RUN / "evidence/STOP").touch()
    else:
        run(args)
