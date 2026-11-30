"""Add the Apollo 15 NARA space-to-ground collection to the HGX review corpus."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

from build_dataset import BASE
from run_nara_653 import REEL as ORIGINAL_REEL, STORE as ORIGINAL_TIMINGS
from sg_hgx import STORE, finished_source, historical_references, process, verify_source
from snapshot_sources import atomic_write
from training_data import validate_wav

TIMINGS = Path("F:/Apollo_15_data/processing/sg_nara/retimed_transcripts")
NARA_RESULTS = STORE / "hgx-historical-nara"
NARA_SETTINGS = "asr-08ce474a85b7"
NARA_REELS = {"608-AAA", *(f"{n}-AAA" for n in range(640, 656))}
VOICE = BASE / "sg/nara_voice_offsets.json"


def clock_from_render(source, reel, voice, voice_sha):
    wav = Path(source["path"])
    validate_wav(wav, dict(source, channels=source["source_channels"]))
    stat = wav.stat()
    if (stat.st_size, stat.st_mtime_ns) != (source["size"], source["mtime_ns"]):
        raise ValueError(f"NARA audio stat changed since transcription: {wav}")
    metadata = wav.with_name(reel + ".json").read_bytes()
    digest = hashlib.sha256(metadata).hexdigest()
    render = json.loads(metadata)
    if (digest != source["review"]["sha256"] or render["map"]["sha256"] != source["review"]["map_sha256"]
            or render["outputs"]["mix"]["file"] != wav.name or render["outputs"]["mix"]["frames"] != source["frames"]):
        raise ValueError(f"Respeed provenance differs from Whisper source: {wav}")
    late = voice["voice_late_s"]
    intervals = voice.get("intervals", [])
    pieces = []
    for span in render["segments"]:
        offset = span["get_equals_output_plus_s"]
        lo = span["output_start_s"] + span["untimed_before_s"]
        hi = span["output_end_s"] - span["untimed_after_s"]
        cuts = sorted({lo, hi, *(i[key] - offset for i in intervals for key in ("get_from_s", "get_to_s")
                                 if lo < i[key] - offset < hi)})
        for start, end in zip(cuts, cuts[1:]):
            mid = (start + end) / 2 + offset
            delay = next((i["voice_late_s"] for i in intervals if i["get_from_s"] <= mid < i["get_to_s"]), late)
            corrected = offset - (delay or 0.0)
            pieces.append({"usable": True, "knots": [(start, corrected), (end, corrected)]})
    return {"method": "nara_irig_b", "units": "knots are [file seconds, GET minus file seconds]",
            "respeed_sha256": digest, "voice_offsets_sha256": voice_sha,
            "voice_row_measured": late is not None, "timecode_coverage_share": render["timecode_coverage_share"],
            "pieces": pieces}


def ready_reels(timings, include_original):
    folders = list(timings.glob(f"{NARA_SETTINGS}/sources/sg_nara/*/*/source.json"))
    if include_original:
        folders.extend(ORIGINAL_TIMINGS.glob(f"*/sources/sg_nara/{ORIGINAL_REEL}/*/source.json"))
    selected = {}
    for path in sorted(folders):
        reel = path.parents[1].name
        if reel in NARA_REELS and (ready := finished_source(path.parent)):
            if reel in selected:
                raise ValueError(f"Multiple complete Whisper identities for {reel}")
            selected[reel] = (path.parent, *ready)
    expected = NARA_REELS if include_original else NARA_REELS - {ORIGINAL_REEL}
    if set(selected) != expected:
        raise ValueError(f"Expected complete NARA receipts for {sorted(expected - selected.keys())}")
    return selected


def run(timings, workers, include_original):
    selected = ready_reels(timings, include_original)
    ref, details = historical_references("15")
    voice_bytes = VOICE.read_bytes()
    voice = json.loads(voice_bytes)["tapes"]
    voice_sha = hashlib.sha256(voice_bytes).hexdigest()
    clocks = {reel: clock_from_render(source, reel, voice[reel], voice_sha)
              for reel, (_, source, _) in selected.items() if reel != ORIGINAL_REEL}
    catalog = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(process, source["key"], folder, source, receipts, out=NARA_RESULTS,
                               reference_data=ref, reference_details=details, source_clock=clocks.get(reel)): reel
                   for reel, (folder, source, receipts) in selected.items()}
        for future in as_completed(running):
            reel = running[future]
            report = future.result()
            folder, source, _ = selected[reel]
            report_path = NARA_RESULTS / "15" / reel / folder.name / "report.json"
            counts, totals = verify_source(folder, report_path)
            catalog[reel] = {"source_json": (folder / "source.json").as_posix(),
                             "report": report_path.relative_to(NARA_RESULTS).as_posix(),
                             "identity": folder.name, "settings": folder.parents[3].name,
                             "counts": counts, "totals": totals}
            print(f"NARA {len(catalog)}/{len(selected)} {reel}: {report['hgx_candidates']} HGX decisions, "
                  f"{counts['hgx_replace']} replacements, {counts['reference_match']} exact matches", flush=True)
    counts, totals = Counter(), Counter()
    catalog = dict(sorted(catalog.items()))
    for entry in catalog.values():
        counts.update(entry["counts"])
        totals.update(entry["totals"])
    summary = {"mission": "15", "collection": "NARA", "verified_recordings": len(catalog),
               "sources": catalog, "counts": counts, "totals": totals}
    atomic_write(NARA_RESULTS / "verification.json", json.dumps(summary, indent=2).encode())
    print(json.dumps({"counts": counts, "totals": totals}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, default=TIMINGS, help="Apollo 15 NARA respeeded transcription store")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--retimed-only", action="store_true", help="Begin with the 16 complete timecode-based mixes")
    args = parser.parse_args()
    run(args.timings.resolve(), args.workers, not args.retimed_only)
