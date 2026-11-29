"""Read manifest clips from the archive and prepare Whisper minibatches."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from snapshot_sources import INPUTS, ROOT, rows

DEFAULT_WAV_ROOT = Path(__file__).resolve().parent / "local_data/ia_wav"


def wav_root():
    return Path(os.environ.get("APOLLO15_WAV_ROOT", DEFAULT_WAV_ROOT))


def validate_wav(path, source):
    info = sf.info(path)
    if (info.samplerate, info.channels, info.frames) != tuple(
        int(source[k]) for k in ("sample_rate", "channels", "frames")
    ):
        raise ValueError(f"WAV layout disagrees with the source inventory: {path}")


def verify_sources(content_hash=False):
    reels = rows(INPUTS / "15/sg_reels.tsv")
    for row in reels:
        path = wav_root() / row["file"]
        validate_wav(path, row)
        if content_hash:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError(f"WAV checksum disagrees with inventory: {path}")
    print(f"Verified {len(reels)} WAV {'checksums and headers' if content_hash else 'headers'}")


class ApolloDataset:
    """Map-style dataset. Indexing decodes just one interval to float32 mono at 16 kHz."""

    def __init__(self, manifest, audio_root=None):
        self.audio_root = Path(audio_root) if audio_root else wav_root()
        self.records = [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines()]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        r = self.records[index]
        path = self.audio_root / r["audio_file"]
        if "source_size" in r and path.stat().st_size != r["source_size"]:
            raise ValueError(f"Source size changed: {path}")
        with sf.SoundFile(path) as f:
            start, end = r["start_frame"], r["end_frame"]
            frames = r["source_frames"]
            # libsndfile can estimate MP3 length. Use the sequential FFmpeg frame count
            # recorded at transcription for the bound, then enforce an exact range read.
            mp3 = r.get("container") == "mp3"
            if ((f.samplerate, f.channels) != (r["sample_rate"], r["channels"])
                    or (mp3 and f.format != "MP3") or (not mp3 and len(f) != frames)):
                raise ValueError(f"Source layout changed: {path}")
            if not 0 <= start < end <= frames or end - start > 30 * f.samplerate:
                raise ValueError(f"Invalid clip range: {r['id']}")
            f.seek(start)
            samples = f.read(end - start, dtype="float32", always_2d=True)
        if len(samples) != end - start:
            raise ValueError(f"Short read: {r['id']}")
        mono = samples.mean(axis=1)
        divisor = math.gcd(16000, r["sample_rate"])
        audio = resample_poly(mono, 16000 // divisor, r["sample_rate"] // divisor)
        if not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError(f"Non-finite or silent clip: {r['id']}")
        return {"audio": {"array": audio, "sampling_rate": 16000}, "text": r["text"], "id": r["id"]}


class WhisperCollator:
    """Pass the target checkpoint's WhisperProcessor to this collator."""

    def __init__(self, processor, decoder_start_token_id):
        self.processor = processor
        self.decoder_start_token_id = decoder_start_token_id

    def __call__(self, examples):
        features = self.processor.feature_extractor(
            [e["audio"]["array"] for e in examples], sampling_rate=16000, return_tensors="pt"
        )
        labels = self.processor.tokenizer([e["text"] for e in examples], padding=True, return_tensors="pt")
        ids = labels.input_ids.masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == self.decoder_start_token_id).all():
            ids = ids[:, 1:]
        return {"input_features": features.input_features, "labels": ids}


def check_clips(folder, sample_audio=False):
    report = json.loads((folder / "report.json").read_bytes())
    ids, events, intervals = set(), set(), defaultdict(list)
    if "train_sha256" in report:
        digests = {"train.jsonl": report["train_sha256"]}
        expected = {"train": report["clips"]}
    else:
        digests = report["files_sha256"]
        expected = {s: report["splits"][s]["clips"] for s in ("train", "validation", "test")}
    for name, digest in digests.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Output differs from build report: {name}")
    for split, count in expected.items():
        dataset = ApolloDataset(folder / f"{split}.jsonl")
        if not len(dataset) or len(dataset) != count:
            raise ValueError(f"Unexpected split size: {split}")
        samples = 0
        decoded = set()
        for i, r in enumerate(dataset.records):
            event = (r["mission"], r["event_id"])
            if r["id"] in ids or event in events or r["split"] != split or not r["text"].strip():
                raise ValueError(f"Duplicate, mislabeled or empty row: {r['id']}")
            if not 0 <= r["start_frame"] < r["end_frame"] <= r["source_frames"]:
                raise ValueError(f"Invalid source interval: {r['id']}")
            ids.add(r["id"])
            events.add(event)
            intervals[r["source_sha256"]].append((r["start_frame"], r["end_frame"]))
            group = (r["mission"], r.get("container", "wav"))
            if not sample_audio or group not in decoded:
                samples += len(dataset[i]["audio"]["array"])
                decoded.add(group)
        print(f"{split}: {len(dataset)} clips, {samples:,} decoded samples", flush=True)
    for parts in intervals.values():
        parts.sort()
        if any(left[1] > right[0] for left, right in zip(parts, parts[1:])):
            raise ValueError("Overlapping clip ranges on the same source")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hash-sources", action="store_true", help="Read and verify each complete WAV")
    parser.add_argument("--check-clips", action="store_true", help="Decode every exported range to 16 kHz")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    args = parser.parse_args()
    if args.hash_sources or not args.check_clips or args.dataset.resolve() == ROOT / "dataset":
        verify_sources(args.hash_sources)
    if args.check_clips:
        check_clips(args.dataset)
