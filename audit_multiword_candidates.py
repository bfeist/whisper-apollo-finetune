"""Estimate extra candidates from saved HGX receipts, not accepted labels.

Run from the project root with frozen inputs/ and runs/ trees. Does not
write files, call HGX, or alter the current one-word policy.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

from build_dataset import SENSITIVE, tokens
from flight_corpus import in_flight
from sg_hgx import anchor_points, load_references, predict, word_slot
from tape_clock import clock_get


def blocked(word):
    return word in SENSITIVE or word.endswith("n't") or any(c.isdigit() for c in word)


def find_candidate(seg, events):
    words = tokens(seg["text"])
    n = len(words)
    if n < 7:
        return None
    hits = []
    for _, line, _, _, reference, _ in events:
        for j in range(len(reference) - n + 1):
            section = reference[j:j+n]
            if section[:2] != words[:2] and section[-2:] != words[-2:]:
                continue
            diff = [i for i, (a, b) in enumerate(zip(words, section)) if a != b]
            if len(diff) <= 3:
                hits.append((len(diff), line, diff, section))
    if not hits:
        return None
    hits.sort(key=lambda hit: hit[0])
    k, line, diff, section = hits[0]
    if len(hits) > 1 and hits[1][0] == k:
        return None
    if k not in (2, 3) or n - k < 5 or k / n > 0.30:
        return None
    if any(blocked(z) for i in diff for z in (words[i], section[i])):
        return None
    if any(word_slot(seg, i) is None for i in diff):
        return None
    return k, line


def published_recording(root, mission, key, expected):
    for rp in (root / mission / key.split("/")[-1]).glob("*/report.json"):
        try:
            meta = json.loads(rp.read_bytes())
            if meta["counts"] != expected or meta["source"] != key:
                continue
            body = rp.with_name("segments.jsonl.gz").read_bytes()
            if hashlib.sha256(body).hexdigest() != meta["sha256"]:
                continue
            segments = [json.loads(line) for line in gzip.decompress(body).splitlines()]
            clock = json.loads(rp.with_name("clock.json").read_bytes())
            return segments, clock
        except (OSError, ValueError):
            continue
    return None


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root = Path("runs/sg/hgx-drift")
    snapshot = json.loads((root / "summary.json").read_bytes())
    with Path("inputs/sg_runs/sources.tsv").open(encoding="utf-8-sig") as f:
        catalog = {r["key"]: r for r in csv.DictReader(f, delimiter="\t")}

    def raw_seconds(row):
        return int(row["header_frames"]) / int(row["sample_rate"])

    counts, seconds, unique, references = Counter(), Counter(), {}, {}

    def add(key, duration):
        counts[key] += 1
        seconds[key] += duration

    print("snapshot", snapshot["complete"], snapshot["expected"],
          "raw catalog hours", round(sum(map(raw_seconds, catalog.values())) / 3600, 2), flush=True)
    for key, expected in snapshot["sources"].items():
        if key not in catalog:
            continue
        rec = catalog[key]
        mission = str(int(rec["mission"]))
        data = published_recording(root, mission, key, expected)
        if data is None:
            continue
        segments, clock = data
        if mission not in references:
            references[mission] = load_references(mission)[0]
        events, event_times, grams, _ = references[mission]
        rate = int(rec["sample_rate"])
        anchors = anchor_points(segments, rate, grams)
        times = [a[0] for a in anchors]
        add("audited recordings", raw_seconds(rec))
        for seg in segments:
            duration = (seg["ef"] - seg["sf"]) / rate
            state = seg["review"]["status"]
            add("all Whisper segments", duration)
            add(state, duration)
            if state not in ("timing_flag", "unconfirmed_clock"):
                add("aligned and clock-confirmed", duration)
            if state != "unmatched" or len(tokens(seg["text"])) < 7:
                continue
            t = seg["sf"] / rate
            get = predict(t, anchors, times)
            if get is None:
                get = clock_get(t, clock["pieces"])
            if not in_flight(mission, get, duration):
                continue
            nearby = events[bisect_left(event_times, get - 25):bisect_right(event_times, get + 15)]
            result = find_candidate(seg, nearby)
            if result is not None:
                k, line = result
                add(f"proxy +{k} substitutions", duration)
                unique[mission, line] = max(duration, unique.get((mission, line), 0))
    for key, n in sorted(counts.items()):
        print(key, n, round(seconds[key] / 3600, 4))
    print("proxy unique reference lines", len(unique), round(sum(unique.values()) / 3600, 4))


if __name__ == "__main__":
    main()
