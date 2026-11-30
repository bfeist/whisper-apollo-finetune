"""Replay a revised multiword HGX policy on the clean, transcribed Listen cohort."""
import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hgx_multiword_pilot import (BASE, BATCH, SYSTEM, checked, encode, pilot_rows, read,
                                 receipt, save, settings, sha, slot_conflict)
from review_transcripts import scoring_tokens
from snapshot_sources import ROOT

FROZEN = BASE / "hgx-multiword-v1"
ADDENDUM = ROOT / "docs/listen-hgx-addendum.txt"


def timestamp(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError("Review timestamps must include a UTC offset")
    return parsed


def reviewed(database, after, through):
    start, end = timestamp(after) if after else None, timestamp(through) if through else None
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        latest = {}
        for body, in db.execute("SELECT body FROM reviews"):
            row = json.loads(body)
            stamp = timestamp(row["feedback"]["saved_at"])
            if end and stamp > end:
                continue
            prior = latest.get(row["id"])
            if prior is None or stamp > timestamp(prior["feedback"]["saved_at"]):
                latest[row["id"]] = row
    return {r["segment_id"]: r for r in latest.values() if (not start or timestamp(r["feedback"]["saved_at"]) > start)
            and r["status"] == "word_decisions"
            and r["feedback"].get("audio_issue") == "" and r["feedback"]["outcome"] == "verified"}


def compare(database, output, after, through):
    index = read(FROZEN / "queue-index.json")
    queue = json.loads(checked(FROZEN / "queue.json", index["queue"]))
    manifest = checked(FROZEN / "pilot-manifest.jsonl", read(FROZEN / "progress.json")["manifest_sha256"])
    baseline = {r["id"]: r for r in map(json.loads, manifest.splitlines())}
    reviews = reviewed(database, after, through)
    cohort = [r for r in queue if r["id"] in reviews]
    if {r["id"] for r in cohort} != reviews.keys():
        raise ValueError("A reviewed multiword segment is missing from the frozen queue")
    model = settings()[2]
    if model != read(FROZEN / "policy.json")["model"]:
        raise ValueError("The configured model differs from the published baseline")
    system = SYSTEM + "\n\n" + ADDENDUM.read_text(encoding="utf-8-sig").strip()
    rows = []
    for start in range(0, len(cohort), BATCH):
        batch = cohort[start:start + BATCH]
        for r in batch:
            b, v = baseline[r["id"]], reviews[r["id"]]
            if (b["source_sha256"], b["original"], b["pilot_text"]) != (v["source_sha256"], v["original"], v["text"]):
                raise ValueError("The baseline differs from the label reviewed on " + r["id"])
        rec = receipt(batch, model, out=output, system=system)
        for request, revised in zip(batch, pilot_rows(batch, rec)):
            ident = request["id"]
            original, review = baseline[ident], reviews[ident]
            human = scoring_tokens(review["feedback"]["text"])
            abstained = any(e["choice"] == "abstain" for e in revised["edits"])
            withheld = "model_abstention" if abstained else slot_conflict(request["reference"], revised["edits"])
            rows.append(dict(segment=ident, reviewed_at=review["feedback"]["saved_at"], evidence=review["evidence"],
                             receipt=rec["key"], baseline_exact=scoring_tokens(original["pilot_text"]) == human,
                             revised_text=revised["pilot_text"], revised_exact=scoring_tokens(revised["pilot_text"]) == human,
                             withheld=withheld, baseline_slot_conflict=slot_conflict(request["reference"], original["edits"])))
    def score(exact, exclusions=None):
        accepted = [r for r in rows if not exclusions or not r[exclusions]]
        return dict(accepted=len(accepted), exact=sum(r[exact] for r in accepted), withheld=len(rows)-len(accepted))
    summary = dict(clean_reviews=len(rows), after=after, through=through, model=model, prompt_sha256=sha(system.encode()),
                   cohort_sha256=sha(encode(sorted((r["segment"], r["evidence"], r["reviewed_at"]) for r in rows))),
                   baseline=score("baseline_exact"), guard_only=score("baseline_exact", "baseline_slot_conflict"),
                   revised=score("revised_exact", "withheld"), withheld_reasons=Counter(r["withheld"] for r in rows if r["withheld"]))
    save(output / summary["cohort_sha256"] / "comparison.json", dict(summary=summary, rows=rows))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=BASE / "listening_reviews.sqlite3")
    parser.add_argument("--after", help="Include saves later than this timezone-aware ISO timestamp")
    parser.add_argument("--through", help="Include saves through this UTC ISO timestamp (inclusive)")
    args = parser.parse_args()
    compare(args.database, BASE / "hgx-pilots/listen-slot-check/multiword", args.after, args.through)
