"""Export available crewed-flight training clips while reserving listening and evaluation material."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from build_dataset import jsonl, matching_excerpt, split_for, tokens
from flight_corpus import in_flight
from review_transcripts import (CATALOG, NARA_RESULTS, RUN, db_connect, published_inputs,
                                read_clips, repeated_transmissions, sample_rank)
from snapshot_sources import ROOT, atomic_write, rows
from sg_hgx import event_references
from training_data import check_clips, wav_root


def build(out, database, target):
    reports = published_inputs(RUN / "hgx-drift", NARA_RESULTS)
    sources, clips = {}, {}
    for entry in reports:
        media, part = read_clips([entry])
        sources.update(media)
        clips.update((k, c) for k, c in part.items() if c["candidate"])
    reserved = defaultdict(list)
    events, reviewed_ids = set(), set()
    held_out_frames = defaultdict(list)

    def reserve(mission, get, event):
        if event:
            events.add((mission, event))
        if get is not None:
            reserved[mission].append(get)

    if database.is_file():
        with db_connect(database) as db:
            for body, in db.execute("SELECT body FROM reviews"):
                saved = json.loads(body)
                reviewed_ids.add(saved["id"])
                held_out_frames[saved["source_sha256"]].append((saved["start_frame"], saved["end_frame"]))
                reference = saved["hgx"]
                reserve(str(saved["mission"]), reference.get("get", saved.get("clock_get")), reference.get("event_id"))

    repeats = repeated_transmissions(clips.values(), reviewed_ids)
    grouped = defaultdict(list)
    for key, clip in clips.items():
        if key not in repeats:
            grouped[clip["mission"]].append(clip)
    for candidates in grouped.values():
        done = sum(c["id"] in reviewed_ids for c in candidates)
        pending = sorted((c for c in candidates if c["id"] not in reviewed_ids), key=sample_rank)
        for c in pending[:max(0, target-done)]:
            held_out_frames[c["source_sha256"]].append((c["start_frame"], c["end_frame"]))
            reserve(c["mission"], c["hgx"]["get"], c["hgx"].get("event_id"))

    base = ROOT / "dataset"
    for name in ("validation", "test"):
        for line in (base / f"{name}.jsonl").read_bytes().splitlines():
            r = json.loads(line)
            held_out_frames[r["source_sha256"]].append((r["start_frame"], r["end_frame"]))
            reserve(str(r["mission"]), r["get_seconds"], r["event_id"])
    for times in reserved.values():
        times.sort()

    def eligible(mission, get, seconds, event):
        if not in_flight(mission, get, seconds) or split_for(get) != "train" or (mission, event) in events:
            return False
        # Reserve the flight-director evaluation across every Apollo 13 feed, including its boundaries.
        if mission == "13" and 55*3600+46*60+46-180 <= get <= 62*3600+6*60+54+180:
            return False
        times = reserved[mission]
        i = bisect_left(times, get-45)
        return i == len(times) or times[i] > get+45

    accepted, seen_events, intervals = [], set(), defaultdict(list)

    def add(record):
        m, event, get = str(record["mission"]), record["event_id"], record["get_seconds"]
        start, end = record["start_frame"], record["end_frame"]
        if any(a < end and start < b for a,b in held_out_frames[record["source_sha256"]]):
            return
        if not eligible(m, get, (end-start)/record["sample_rate"], event) or (m,event) in seen_events:
            return
        spans = intervals[record["source_sha256"]]
        i = bisect_left(spans, (start, end))
        if (i and spans[i-1][1] > start) or (i < len(spans) and spans[i][0] < end):
            return
        spans.insert(i, (start, end))
        accepted.append(record)
        seen_events.add((m,event))

    for line in (base / "train.jsonl").read_bytes().splitlines():
        record = json.loads(line)
        record["audio_file"] = str(wav_root() / record["audio_file"])
        add(record)
    unsupported_keeps = Counter()
    for m, candidates in sorted(grouped.items()):
        alternate_readings = {}
        if (ROOT / "inputs" / m / "scraped_data/utterance_events.tsv").is_file():
            alternate_readings = {r["event_id"]: r["readings"] for r in event_references(m)[1].values()}
        for c in sorted(candidates, key=lambda c: (c["collection"] != "NARA", c["id"])):
            if c["id"] in reviewed_ids:
                continue
            s, ref = sources[c["source_identity"]], c["hgx"]
            event = ref.get("event_id") or f"sg{m}-line-{ref['line']}"
            label = ref.get("reference_text", c["text"]).strip()
            reference = ref.get("reference", "mission_master")
            if c["status"] == "hgx_keep":
                # As in the Apollo 15 export, retaining ASR requires an edition that supports it.
                words = tokens(label)
                for name, reading in alternate_readings.get(event, {}).items():
                    excerpt = matching_excerpt(words, reading)
                    if tokens(excerpt) == words:
                        label, reference = excerpt, name
                        break
                else:
                    unsupported_keeps[m] += 1
                    continue
            add(dict(id=c["id"], mission=int(m), event_id=event, get_seconds=ref["get"], speaker=ref["speaker"],
                     split="train", reel=c["reel"], audio_file=s["path"], container=s["container"],
                     source_frames=s["frames"], source_sha256=c["source_sha256"], source_size=s["size"],
                     sample_rate=s["sample_rate"], channels=s["source_channels"], mix=s["mix"],
                     start_frame=c["start_frame"], end_frame=c["end_frame"], segment=c["segment_id"],
                     asr_identity=c["source_identity"], collection=c["collection"], asr_text=c["original"],
                     text=label, label_method=c["status"], reference=reference, decision=ref.get("decision"),
                     source_url=ref.get("source_url")))
    accepted.sort(key=lambda r: (int(r["mission"]), r["get_seconds"], r["id"]))
    data = jsonl(accepted)
    count, seconds = Counter(), Counter()
    for r in accepted:
        m = str(r["mission"])
        count[m] += 1
        seconds[m] += (r["end_frame"]-r["start_frame"])/r["sample_rate"]
    catalog_rows = rows(CATALOG)
    catalog = {r["key"] for r in catalog_rows}
    missions = sorted({r["mission"] for r in catalog_rows}, key=int)
    planned = Counter(r["mission"] for r in catalog_rows)
    planned.update(entry[4] for entry in reports if entry[2] not in catalog)
    published = Counter(entry[4] for entry in reports)
    ready = {entry[2] for entry in reports}
    report = {"published_recordings": len(reports), "remaining_recordings": len(catalog-ready),
              "recordings_by_mission": {m: {"published": published[m], "planned": planned[m]} for m in missions},
              "clips": len(accepted), "hours": sum(seconds.values())/3600,
              "clips_by_mission": {m: count[m] for m in missions},
              "hours_by_mission": {m: seconds[m]/3600 for m in missions}, "reserved_sample_target": target,
              "keeps_without_matching_edition": dict(unsupported_keeps),
              "train_sha256": hashlib.sha256(data).hexdigest()}
    atomic_write(out / "train.jsonl", data)
    atomic_write(out / "report.json", json.dumps(report, indent=2).encode())
    if not report["remaining_recordings"]:
        check_clips(out, sample_audio=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dataset/flight")
    parser.add_argument("--database", type=Path, default=RUN / "listening_reviews.sqlite3")
    parser.add_argument("--target", type=int, default=100)
    args = parser.parse_args()
    build(args.output, args.database, args.target)
