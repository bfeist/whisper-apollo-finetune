"""Copy reviews saved on the candidate spot-check page into the answer key database.

Each candidate review is matched to the answer-key clip with the same recording and frame range.
Existing answer-key reviews are never overwritten, so the script can be rerun safely. The
candidate database is left unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_transcripts import (NARA_RESULTS, RUN, ROOT, apply_multiword, multiword_rows, prepare_db,
                                published_inputs, read_clips, word_tokens)

AUDIO = {"clean": "", "unassessed": None, "cut_start": "cut_start", "cut_end": "cut_end",
         "extra_speech_start": "extra_start", "extra_speech_end": "extra_end", "extra_audio": "other",
         "overlap": "overlap", "unintelligible": "unclear_audio", "wrong_clip": "wrong_clip"}


def candidate_rows(folder):
    report = json.loads((folder / "report.json").read_bytes())
    data = (folder / report["manifest_sha256"] / "candidates.jsonl").read_bytes().decode()
    return {hashlib.sha256(line.encode()).hexdigest(): json.loads(line) for line in data.splitlines()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-database", type=Path, default=RUN / "candidate_reviews.sqlite3")
    parser.add_argument("--database", type=Path, default=RUN / "listening_reviews.sqlite3")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT.parent / "Apollo_15" / "scripts" / "00_common"))

    with sqlite3.connect(args.candidate_database) as db:
        saved = db.execute("SELECT id, human_text, audio_quality, decision, saved_at FROM assisted_reviews").fetchall()
    items = candidate_rows(ROOT / "dataset/candidates")
    wanted = {items[row[0]]["source_identity"] for row in saved}
    inputs = [i for i in published_inputs(RUN / "hgx-drift", NARA_RESULTS) if i[3]["identity_id"] in wanted]
    _, clips = read_clips(inputs)
    apply_multiword(clips, multiword_rows())
    by_range = {(c["source_identity"], c["start_frame"], c["end_frame"]): c for c in clips.values()}

    prepare_db(args.database)
    if not args.dry_run:
        backup = args.database.with_suffix(".before-candidate-import.sqlite3")
        if not backup.exists():
            shutil.copy2(args.database, backup)
            print(f"Backup: {backup}")
    added = skipped = 0
    with sqlite3.connect(args.database) as db:
        for uid, text, quality, decision, saved_at in saved:
            item = items[uid]
            clip = by_range.get((item["source_identity"], item["sf"], item["ef"]))
            if clip is None:
                raise SystemExit(f"No answer-key clip for {item['segment_id']}")
            key = (clip["id"], clip["evidence"])
            current = db.execute("SELECT evidence, body FROM reviews WHERE clip_id=? AND "
                                 "(evidence=? OR body LIKE '%candidate_reviews%')", key).fetchone()
            if current:
                body = json.loads(current[1])
                feedback = dict(body["feedback"], get_seconds=item["get_seconds"], event_id=item["event_id"])
                if current[0] != clip["evidence"] or feedback != body["feedback"]:
                    # Keep the imported review attached to the clip's current label.
                    print(f"Updated {clip['segment_id']}")
                    if not args.dry_run:
                        db.execute("UPDATE reviews SET evidence=?, body=? WHERE clip_id=? AND evidence=?",
                                   (clip["evidence"], json.dumps({**clip, "feedback": feedback}, ensure_ascii=False),
                                    clip["id"], current[0]))
                skipped += 1
                continue
            issue = AUDIO[quality]
            if decision == "audio_only":
                feedback = {"outcome": "unusable", "text": "", "issue": issue or "other", "audio_issue": issue or "other", "edited": False}
            else:
                text = " ".join(text.split())
                feedback = {"outcome": "verified", "text": text, "issue": "", "audio_issue": issue,
                            "edited": word_tokens(text) != word_tokens(clip["text"])}
            feedback.update(note="", sampled=False, revision=1, saved_at=saved_at,
                            imported_from="candidate_reviews", candidate_origin=item["origin"],
                            get_seconds=item["get_seconds"], event_id=item["event_id"])
            print(f"{'Would add' if args.dry_run else 'Added'} {clip['segment_id']}: {feedback['outcome']} {text!r}")
            if not args.dry_run:
                db.execute("INSERT INTO reviews VALUES (?,?,?,?)",
                           (*key, 1, json.dumps({**clip, "feedback": feedback}, ensure_ascii=False)))
            added += 1
    print(f"{added} imported, {skipped} already present")


if __name__ == "__main__":
    main()
