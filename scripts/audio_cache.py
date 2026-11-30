"""Decode manifest clips once into a local 16 kHz float32 cache for training.

WAV clips use ApolloDataset's direct frame reads. MP3 manifest frames count FFmpeg's decoded
samples from the start of the stream, and seeking compressed audio is slow (libsndfile rescans)
or fails outright on some files. So each MP3 is decoded once, front to back, by FFmpeg and every
clip is sliced from that stream; the full decoded length must equal the manifest's source_frames.
Both paths share training_data.clip_to_16k, so the cache holds what the loader would return.

The cache is keyed to the manifest SHA-256. A journal records each finished file or WAV batch,
so an interrupted build resumes where it stopped.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from snapshot_sources import ROOT
from training_data import ApolloDataset, clip_to_16k

DEFAULT_CACHE = ROOT / "runs/audio_cache"
WAV_BATCH = 64
CHUNK_FRAMES = 1 << 18
_dataset = None


def _init(manifest):
    global _dataset
    _dataset = ApolloDataset(manifest)


def _decode_wavs(indices):
    return [(i, _dataset[i]["audio"]["array"].astype(np.float32)) for i in indices]


def _decode_mp3(indices):
    """Decode one MP3 sequentially with FFmpeg and cut every requested clip from the stream."""
    records = [_dataset.records[i] for i in indices]
    first = records[0]
    path = _dataset.audio_root / first["audio_file"]
    if "source_size" in first and path.stat().st_size != first["source_size"]:
        raise ValueError(f"Source size changed: {path}")
    channels, frames = first["channels"], first["source_frames"]
    order = sorted(range(len(records)), key=lambda k: records[k]["start_frame"])
    out = []
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
             "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
            stdout=subprocess.PIPE, stderr=errors)
        try:
            buffer, buffer_start, position = np.zeros((0, channels), np.float32), 0, 0
            bytes_per_frame = 4 * channels
            pending = b""

            def read_more():
                nonlocal buffer, position, pending
                data = pending + process.stdout.read(CHUNK_FRAMES * bytes_per_frame)
                if len(data) == len(pending):
                    return False
                whole = len(data) - len(data) % bytes_per_frame
                pending = data[whole:]
                block = np.frombuffer(data[:whole], "<f4").reshape(-1, channels)
                buffer = np.concatenate([buffer, block]) if len(buffer) else block
                position += len(block)
                return True

            for k in order:
                r = records[k]
                start, end = r["start_frame"], r["end_frame"]
                if start < buffer_start:
                    raise ValueError(f"Overlapping clips on one source: {r['id']}")
                while position < end:
                    if position < start:  # Drop audio before this clip to bound memory.
                        buffer, buffer_start = buffer[:0], position
                    if not read_more():
                        raise ValueError(f"Stream ended at frame {position} before {end}: {r['id']}")
                buffer, buffer_start = buffer[start - buffer_start:], start
                out.append((indices[k], clip_to_16k(np.array(buffer[:end - start]), r).astype(np.float32)))
            buffer = None
            rest = len(pending)  # Count the rest so the decoder clock is verified against the manifest.
            while data := process.stdout.read(CHUNK_FRAMES * bytes_per_frame):
                rest += len(data)
            if rest % bytes_per_frame:
                raise ValueError(f"FFmpeg output ends mid-frame: {path}")
            position += rest // bytes_per_frame
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(f"FFmpeg failed on {path}: {errors.read().decode(errors='replace')[-500:]}")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if position != frames:
        raise ValueError(f"FFmpeg decoded {position} frames, manifest says {frames}: {path}")
    return out


def manifest_sha256(manifest):
    return hashlib.sha256(Path(manifest).read_bytes()).hexdigest()


def cache_paths(manifest, cache_dir=DEFAULT_CACHE):
    folder = Path(cache_dir) / f"{Path(manifest).stem}-{manifest_sha256(manifest)[:16]}"
    return folder, folder / "audio.f32", folder / "index.json"


def _resume(audio_path, journal_path):
    """Return finished clip offsets and truncate audio written after the last journal entry."""
    done = {}
    if journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            try:
                i, offset, length = json.loads(line)
            except ValueError:
                break  # A torn last line; everything after it is rewritten.
            done[i] = (offset, length)
    end = max((o + n for o, n in done.values()), default=0)
    with open(audio_path, "ab") as f:
        f.truncate(end * 4)
    return done, end


def build(manifest, cache_dir=DEFAULT_CACHE, workers=12):
    folder, audio_path, index_path = cache_paths(manifest, cache_dir)
    if index_path.exists():
        print(f"Cache exists: {folder}")
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    partial, journal_path = audio_path.with_suffix(".partial"), folder / "journal.jsonl"
    dataset = ApolloDataset(manifest)
    done, position = _resume(partial, journal_path)

    mp3_groups, wavs = defaultdict(list), []
    for i, r in enumerate(dataset.records):
        if i in done:
            continue
        if r.get("container") == "mp3":
            mp3_groups[r["audio_file"]].append(i)
        else:
            wavs.append(i)
    units = [(_decode_mp3, g, "mp3") for g in sorted(mp3_groups.values(), key=len, reverse=True)]
    units += [(_decode_wavs, wavs[k:k + WAV_BATCH], "wav") for k in range(0, len(wavs), WAV_BATCH)]
    kinds = defaultdict(int)
    for i, r in enumerate(dataset.records):
        kinds[r.get("container", "wav")] += 1
    finished = defaultdict(int)
    for i in done:
        finished[dataset.records[i].get("container", "wav")] += 1

    name = Path(manifest).stem
    columns = (TextColumn("[bold]{task.description:<18}"), BarColumn(), MofNCompleteColumn(),
               TextColumn("{task.fields[hours]:.2f} h"), TimeElapsedColumn(), TimeRemainingColumn())
    with (Progress(*columns) as progress, partial.open("ab") as audio, journal_path.open("a", encoding="utf-8") as journal,
          ProcessPoolExecutor(workers, initializer=_init, initargs=(str(manifest),)) as pool):
        tasks = {kind: progress.add_task(f"{name} {kind} clips", total=kinds[kind], completed=finished[kind], hours=0.0)
                 for kind in ("mp3", "wav") if kinds[kind]}
        if "mp3" in tasks:
            files = progress.add_task(f"{name} mp3 files", total=len(mp3_groups), hours=0.0)
        futures = {pool.submit(fn, indices): kind for fn, indices, kind in units}
        hours = defaultdict(float)
        if done:
            progress.console.print(f"Resuming {name}: {len(done)} clips already cached")
        for future in as_completed(futures):
            kind = futures[future]
            entries = []
            for i, clip in future.result():
                audio.write(clip.tobytes())
                entries.append((i, position, len(clip)))
                position += len(clip)
                hours[kind] += len(clip) / 16000 / 3600
            audio.flush()
            os.fsync(audio.fileno())
            journal.write("".join(json.dumps(e) + "\n" for e in entries))
            journal.flush()
            for i, offset, length in entries:
                done[i] = (offset, length)
            progress.update(tasks[kind], advance=len(entries), hours=hours[kind])
            if kind == "mp3":
                progress.advance(files)

    if len(done) != len(dataset):
        raise RuntimeError(f"Cache incomplete: {len(done)} of {len(dataset)} clips")
    partial.replace(audio_path)
    index = {
        "manifest": str(Path(manifest).resolve()),
        "manifest_sha256": manifest_sha256(manifest),
        "samples": position,
        "clips": [{"id": r["id"], "text": r["text"], "offset": done[i][0], "length": done[i][1]}
                  for i, r in enumerate(dataset.records)],
    }
    index_path.write_text(json.dumps(index), encoding="utf-8")
    journal_path.unlink()
    return folder


class CachedDataset:
    """Drop-in for ApolloDataset that reads from the local cache."""

    def __init__(self, manifest, cache_dir=DEFAULT_CACHE):
        folder, audio_path, index_path = cache_paths(manifest, cache_dir)
        if not index_path.exists():
            raise FileNotFoundError(f"No audio cache for {manifest}; run scripts/audio_cache.py first")
        index = json.loads(index_path.read_text(encoding="utf-8"))
        self.clips = index["clips"]
        self.audio_path = audio_path
        self.samples = index["samples"]
        self._audio = None

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        if self._audio is None:  # Open lazily so each DataLoader worker maps the file itself.
            self._audio = np.memmap(self.audio_path, dtype=np.float32, mode="r", shape=(self.samples,))
        c = self.clips[index]
        audio = np.array(self._audio[c["offset"]:c["offset"] + c["length"]])
        return {"audio": {"array": audio, "sampling_rate": 16000}, "text": c["text"], "id": c["id"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifests", nargs="*", type=Path, default=[
        ROOT / "dataset/historical/train.jsonl", ROOT / "dataset/historical/validation.jsonl"])
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    for manifest in args.manifests:
        print(build(manifest, args.cache_dir, args.workers))
