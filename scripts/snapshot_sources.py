"""Snapshot text and word timings. Archive recordings stay on their original volumes."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_bytes(data)
        # On Windows a concurrent reader or file scanner can briefly block an atomic replacement.
        for attempt in range(8):
            try:
                os.replace(temp, path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 7:
                    raise
                time.sleep(0.05 * 2**attempt)
    finally:
        temp.unlink(missing_ok=True)


def snapshot(repos, timing):
    inventory = []

    def copy(source, target):
        data = source.read_bytes()
        dest = INPUTS / target
        if not dest.exists() or dest.read_bytes() != data:
            atomic_write(dest, data)
        inventory.append({"path": dest.relative_to(INPUTS).as_posix(), "origin": str(source.resolve()),
                          "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

    processing = repos / "AIRT-data-processing"
    if not processing.is_dir():
        processing = repos / "Apollo_15"
    missions = processing / "MISSION_DATA"
    legacy = {
        "11": ("Apollo_11", ["A11_merged_utterances.csv"]),
        "13": ("Apollo_13", ["A13_utterances.csv", "flight-director-loop.txt"]),
        "17": ("Apollo17.org", ["A17 master TEC and PAO utterances.csv"]),
    }
    for mission, (project, names) in legacy.items():
        data = missions / mission
        if not data.is_dir():
            data = repos / project / "MISSION_DATA"
        for name in names:
            copy(data / name, Path(mission) / name)
    for mission in ("11", "13"):
        tape_ranges = Path(mission) / "MOCRviz/data/tape_ranges.csv"
        roots = (repos / "AiRT2/public", repos / "apolloinrealtime.org/public",
                 repos / f"Apollo_{mission}" / "_website/_webroot")
        source = next((root / tape_ranges for root in roots if (root / tape_ranges).is_file()), None)
        if source is None:
            raise FileNotFoundError(f"Missing {tape_ranges} in {roots}")
        copy(source, Path(mission) / "tape_ranges.csv")
    data = missions / "15"
    catalog = data / "catalog"
    if not data.is_dir():
        data = missions
        catalog = processing / "catalog"
    for name in ("sg/sg_anchors.tsv", "scraped_data/utterance_events.tsv", "scraped_data/journal_afj.tsv",
                 "scraped_data/journal_alsj.tsv", "review/wording.tsv"):
        copy(processing / ".local/mission_data" / name, Path("15") / name)
    for name in ("sg_reels.tsv", "review/wording_choices.tsv"):
        copy(data / name, Path("15") / name)
    copy(catalog / "sg_drift/sg_drift_maps.json", Path("15/sg/sg_drift_maps.json"))
    copy(catalog / "nara_voice/nara_voice_offsets.json", Path("15/sg/nara_voice_offsets.json"))
    for setting in sorted({r["asr_settings_id"] for r in rows(INPUTS / "15/sg_reels.tsv")}):
        copy(timing / setting / "settings.json", Path("15/timing") / setting / "settings.json")
    for r in rows(INPUTS / "15/sg_reels.tsv"):
        origin = timing / r["asr_settings_id"] / "sources/sg" / r["reel"] / r["asr_identity_id"]
        dest = Path("15/timing") / r["asr_settings_id"] / r["reel"] / r["asr_identity_id"]
        copy(origin / "source.json", dest / "source.json")
        chunks = sorted((origin / "chunks").glob("c*/chunk.json"))
        if not chunks:
            raise ValueError(f"No chunk receipts for {origin}")
        for receipt in chunks:
            for p in (receipt, receipt.with_name("segments.jsonl.gz")):
                copy(p, dest / p.relative_to(origin))
    atomic_write(INPUTS / "snapshot.json", json.dumps(inventory, indent=1).encode())
    print(f"Snapshot contains {len(inventory)} files ({sum(i['bytes'] for i in inventory):,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repos", type=Path, default=ROOT.parent)
    parser.add_argument("--timing", type=Path, default=Path("F:/Apollo_15_data/processing/sg/timing_transcripts"))
    args = parser.parse_args()
    snapshot(args.repos, args.timing)
