"""Extract timed flight speech from the audited journal chapters and original transcript PDFs."""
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
from md_transcripts import get_seconds, page_lines, SPEAKERS
import pymupdf


def chapter_rows(receipt):
    path = Path(receipt["path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != receipt["sha256"]:
        raise ValueError(f"Changed chapter {path}")
    soup = BeautifulSoup(data, "lxml")
    previous = ""
    for seq, seg in enumerate(linearize(soup.body or soup, lambda t: t.name in {"table", "iframe"})):
        if isinstance(seg, tuple) or "blockquote" in seg.tags or "comment" in seg.classes:
            continue
        text = seg.text()
        if not STAMP.match(text):
            continue
        turn = parse_utterance(text, seg.anchors())
        predecessor, previous = previous, ""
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
        event = f"{receipt['journal']}:{path.stem}:{seq}"
        yield dict(event_id=event, previous_event=predecessor, get_seconds=get, speaker=speaker,
                   text=spoken, raw_text=turn["body"], edition=receipt["journal"].lower(),
                   url=url, chapter_sha256=receipt["sha256"])
        if "comm break" not in turn["body"].lower():
            previous = event


MISSIONS = tuple(map(str, range(7, 18)))


def printed_rows(receipt):
    path = Path(receipt["path"])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != receipt["sha256"]:
        raise ValueError(f"Changed transcript {path}")
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page in doc:
            # The column spacing varies by edition. Require a complete printed
            # DD HH MM SS and a known speaker. Only join lines in its speech column.
            passage = None
            previous = ""
            for number, line in enumerate([*page_lines(page), []], 1):
                parts = [w[4] for w in line]
                if passage and line and abs(line[0][0] - text_x) <= 5:
                    passage["raw_text"] += " " + " ".join(parts)
                    continue
                if passage:
                    passage["text"] = clean_reference(passage["raw_text"])
                    if passage["text"]:
                        yield passage
                        previous = passage["event_id"]
                    else:
                        previous = ""
                    passage = None
                if len(parts) < 6 or parts[4] not in SPEAKERS or not all(re.fullmatch(r"\d\d", p) for p in parts[:4]):
                    previous = ""
                    continue
                get = get_seconds(" ".join(parts[:4]))
                if in_flight(receipt["mission"], get):
                    text_x = line[5][0]
                    page_no = page.number + 1
                    passage = dict(event_id=f"{path.stem.upper()}-p{page_no:04}-l{number:03}",
                                   previous_event=previous,
                                   get_seconds=get, speaker=parts[4], raw_text=" ".join(parts[5:]),
                                   edition="printed", url=f"{receipt['final_url']}#page={page_no}",
                                   chapter_sha256=receipt["sha256"])
                else:
                    previous = ""


def save_table(path, events):
    buf = io.StringIO(newline="")
    fields = ("event_id", "previous_event", "get_seconds", "speaker", "text", "raw_text", "edition", "url", "chapter_sha256")
    writer = csv.DictWriter(buf, fields, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(events)
    atomic_write(path, buf.getvalue().encode())


def prepare(missions):
    manifest = rows(ROOT / "inputs/source_material/transcript_sources.tsv")
    for mission in missions:
        chapters = [r for r in manifest if r["mission"] == mission and r["role"] == "chapter"]
        events = [event for chapter in chapters for event in chapter_rows(chapter)]
        # Keep the frozen legacy matcher inputs intact. Both editions share the new table.
        for r in manifest:
            if r["mission"] == mission and r["role"] == "PDF":
                events.extend(printed_rows(r))
        save_table(ROOT / "inputs" / mission / "historical_readings.tsv", events)
        print(f"Apollo {mission}: {len(events)} source-linked readings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", choices=MISSIONS, action="append")
    prepare(parser.parse_args().mission or MISSIONS)
