"""Extract explicitly timed flight speech from the audited local journal snapshots."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import re
import sys

from bs4 import BeautifulSoup

from build_dataset import clean_reference
from flight_corpus import in_flight
from snapshot_sources import ROOT, atomic_write, rows

sys.path.insert(0, str(ROOT.parent / "Apollo_15/scripts/sg-audio/02_sg-transcript"))
sys.path.insert(0, str(ROOT.parent / "Apollo_15/scripts/00_common"))
from md_journals import linearize, parse_utterance, STAMP


def chapter_rows(receipt):
    path = Path(receipt["path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != receipt["sha256"]:
        raise ValueError(f"Changed chapter {path}")
    soup = BeautifulSoup(data, "lxml")
    for seq, seg in enumerate(linearize(soup.body or soup, lambda t: t.name in {"table", "iframe"})):
        if isinstance(seg, tuple) or "blockquote" in seg.tags or "comment" in seg.classes:
            continue
        text = seg.text()
        if not STAMP.match(text):
            continue
        turn = parse_utterance(text, seg.anchors())
        speaker = turn["speaker_label"]
        if not speaker:
            continue
        h, m, s = map(int, turn["stamp"].split(":"))
        get = h * 3600 + m * 60 + s
        if turn["stamp"].startswith("-") or max(m, s) >= 60 or not in_flight(receipt["mission"], get):
            continue
        spoken = clean_reference(re.sub(r"\[(?:(?:long|short) )?(?:pause|comm break)\.?\]", "",
                                        turn["body"], flags=re.I))
        if not spoken:
            continue
        anchor = next((a for a in seg.anchors() if a == turn["anchor"] or turn["stamp"] in a), "")
        url = receipt["final_url"] + ("#" + anchor if anchor else "")
        yield dict(event_id=f"{receipt['journal']}:{path.stem}:{seq}", get_seconds=get, speaker=speaker,
                   text=spoken, raw_text=turn["body"], edition=receipt["journal"].lower(),
                   url=url, chapter_sha256=receipt["sha256"])


MISSIONS = ("7", "8", "9", "10", "12", "14", "16")


def prepare(missions):
    manifest = rows(ROOT / "inputs/source_material/transcript_sources.tsv")
    for mission in missions:
        chapters = [r for r in manifest if r["mission"] == mission and r["role"] == "chapter"]
        events = [event for chapter in chapters for event in chapter_rows(chapter)]
        if not events:
            raise ValueError(f"No timed flight dialogue for Apollo {mission}")
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, events[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(events)
        atomic_write(ROOT / "inputs" / mission / "flight_journal.tsv", buf.getvalue().encode())
        print(f"Apollo {mission}: {len(events)} source-linked readings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", choices=MISSIONS, action="append")
    prepare(parser.parse_args().mission or MISSIONS)
