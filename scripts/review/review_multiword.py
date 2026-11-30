"""Assisted listening and historical blind reviews for the frozen multiword experiment."""
from contextlib import closing
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # shared modules in scripts/
from hgx_multiword_pilot import SYSTEM, VERSION, checked, encode, pilot_rows, read, sha


def verified_items(folder):
    index = read(folder / "queue-index.json")
    snap = json.loads(checked(folder / "snapshot.json", index["snapshot"]))
    policy = read(folder / "policy.json")
    progress = read(folder / "progress.json")
    if (policy["version"] != VERSION or policy["queue_sha256"] != index["queue"]
            or sha(SYSTEM.encode()) != policy["prompt_sha256"]
            or progress["completed_batches"] != progress["total_batches"]):
        raise ValueError("Pilot is incomplete or policy differs")
    manifest = checked(folder / "pilot-manifest.jsonl", progress["manifest_sha256"])
    rows = list(map(json.loads, manifest.splitlines()))
    queue = json.loads(checked(folder / "queue.json", index["queue"]))
    if len(rows) != len(queue) or len(queue) != index["count"]:
        raise ValueError("Pilot row count differs")
    sources = {s["key"]: Path(s["timing"]).name for s in snap["sources"]}
    size = policy["batch_size"]
    items = {}
    for start in range(0, len(queue), size):
        batch = queue[start:start + size]
        key = sha(encode([VERSION, SYSTEM, policy["model"], batch]))
        rec = read(folder / "receipts" / (key + ".json"))
        if (rec["key"] != key or rec["model"] != policy["model"] or rec["version"] != VERSION
                or rec["segment_ids"] != [r["id"] for r in batch]):
            raise ValueError("Pilot receipt differs")
        for i, rebuilt in enumerate(pilot_rows(batch, rec)):
            row = rows[start + i]
            if rebuilt != row or row["training_accepted"] is not False:
                raise ValueError("Pilot replay differs")
            source_key = row["id"].rsplit("/", 2)[0]
            mission, reel = source_key.split("/")
            uid = sha(encode([progress["manifest_sha256"], row["id"]]))
            items[uid] = dict(row, source_identity=sources[source_key], mission=mission[2:],
                                   reel=reel, segment_id=row["id"], start_frame=row["sf"],
                                   end_frame=row["ef"])
    if len(items) != len(rows):
        raise ValueError("Duplicate pilot items")
    return items


class MultiwordReview:
    def __init__(self, folder, database):
        self.database = database
        self.items = verified_items(folder)
        self.prepare()

    def prepare(self):
        database = self.database
        self.order = sorted(self.items)
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS blind_reviews
                (id TEXT PRIMARY KEY, human_text TEXT NOT NULL, audio_quality TEXT NOT NULL,
                 saved_at TEXT NOT NULL)""")

            db.execute("""CREATE TABLE IF NOT EXISTS assisted_reviews
                (id TEXT PRIMARY KEY, human_text TEXT, audio_quality TEXT NOT NULL,
                 decision TEXT NOT NULL, saved_at TEXT NOT NULL)""")

    edit_counts = ("2","3","all")

    def select(self, query, sources, missions):
        size = query.get("edits", ["all"])[0]
        mode = query.get("state", ["pending"])[0]
        if size not in self.edit_counts or mode not in ("pending","saved"):
            raise ValueError("Invalid review filter")
        with closing(sqlite3.connect(self.database)) as db:
            db.row_factory = sqlite3.Row
            saved = {row["id"]: row for row in db.execute(
                """SELECT id, audio_quality, 'first_pass' AS decision, saved_at, human_text, 'blind' AS mode
                   FROM blind_reviews UNION ALL
                   SELECT id, audio_quality, decision, saved_at, human_text, 'assisted' FROM assisted_reviews""")}
        eligible = [uid for uid in self.order if self.items[uid]["source_identity"] in sources
                    and self.items[uid]["mission"] in missions]
        selected = eligible if size == "all" else [uid for uid in eligible
                   if self.items[uid].get("applied_count", len(self.items[uid]["edits"])) == int(size)]
        available = [uid for uid in selected if (uid in saved) == (mode == "saved")]
        pos = int(query.get("position", ["0"])[0]) % max(1,len(available))
        if mode == "saved" and "clip" in query and query["clip"][0] in available:
            pos = available.index(query["clip"][0])
        result = dict(total=len(selected), saved=sum(uid in saved for uid in selected),
                      available=len(available), position=pos, item=None)
        if query.get("progress") == ["1"]:
            totals = Counter(self.items[uid]["mission"] for uid in eligible)
            reviewed = sorted((uid for uid in eligible if uid in saved),
                              key=lambda uid: saved[uid]["saved_at"], reverse=True)
            done = Counter(self.items[uid]["mission"] for uid in reviewed)
            result["progress"] = dict(total=len(eligible), saved=len(reviewed),
                missions=[dict(mission=m, total=totals[m], saved=done[m]) for m in sorted(totals, key=int)],
                flagged=sum(saved[uid]["audio_quality"] not in ("clean", "unassessed") for uid in reviewed),
                corrected=sum(saved[uid]["decision"] == "corrected" for uid in reviewed),
                recent=[dict(id=uid, mission=self.items[uid]["mission"],
                             text=saved[uid]["human_text"] or self.items[uid]["reel"],
                             decision=saved[uid]["decision"]) for uid in reviewed[:5]])
        if available:
            uid = available[pos]
            row = self.items[uid]
            result["item"] = dict(id=uid,mission=row["mission"],reel=row["reel"],edits=len(row["edits"]),
                                  seconds=(row["ef"]-row["sf"])/row["rate"], start_frame=row["sf"], rate=row["rate"],
                                  original=row["original"], pilot_text=row["pilot_text"], edits_detail=row["edits"],
                                  applied=row.get("applied_count"), method=row.get("method"))
            if uid in saved:
                result["item"]["review"] = {key: saved[uid][key] for key in
                                            ("mode", "human_text", "audio_quality", "decision")}
        return result

    def save(self, uid, body):
        if not isinstance(body, dict) or body.get("mode") != "assisted":
            raise ValueError("Refresh the page to use assisted review")
        quality = body.get("audio_quality")
        issues = ("cut_start", "cut_end", "extra_speech_start", "extra_speech_end",
                  "extra_audio", "overlap", "unintelligible", "wrong_clip")
        if quality not in ("unassessed", "clean", *issues):
            raise ValueError("Choose a valid audio assessment")
        text = body.get("human_text")
        if body.get("action") == "audio_only":
            if quality not in issues or text is not None:
                raise ValueError("Select an audio problem to flag this clip without a transcript judgment")
            decision = "audio_only"
        elif body.get("action") == "transcript":
            if not isinstance(text, str) or not text.strip() or len(text) > 4000:
                raise ValueError("Enter a transcript or flag the audio only")
            text = text.strip()
            decision = "accepted" if text == self.items[uid]["pilot_text"].strip() else "corrected"
        else:
            raise ValueError("Choose a review action")
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM blind_reviews WHERE id=?", (uid,)).fetchone():
                raise ValueError("A historical review is already saved for this clip")
            try:
                db.execute("INSERT INTO assisted_reviews (id,human_text,audio_quality,decision,saved_at) VALUES (?,?,?,?,?)",
                           (uid, text, quality, decision, datetime.now(timezone.utc).isoformat()))
            except sqlite3.IntegrityError:
                raise ValueError("This assisted review has already been saved") from None
        return {"mode": "assisted", "decision": decision}

class CandidateReview(MultiwordReview):
    edit_counts = ("0", "1", "2", "3", "all")

    def __init__(self, folder, database):
        self.database = database
        report = read(folder / "report.json")
        digest = report["manifest_sha256"]
        data = checked(folder / digest / "candidates.jsonl", digest)
        self.items = {}
        for line in data.splitlines():
            row = json.loads(line)
            if row["training_approved"] is not False or row["review_status"] != "pending":
                raise ValueError("Unexpected candidate approval state")
            uid = sha(line)
            self.items[uid] = dict(row, pilot_text=row["proposed_text"], start_frame=row["sf"], end_frame=row["ef"])
        if len(self.items) != report["clips"]:
            raise ValueError("Candidate inventory differs")
        self.prepare()
