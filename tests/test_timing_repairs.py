from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sqlite3
import sys
import tempfile
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts/review"),
                str(Path(__file__).resolve().parents[1] / "scripts")]
from review_transcripts import Conflict, ReviewServer, audio_bounds, fingerprint, prepare_db, save_review, wav_bytes
from build_flight_training import human_reviews, overlaps_rejected
from timing_repairs import comparison_key, load_approvals, matches_review, publish, repaired_fields


class TimingRepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.ledger = self.folder / "receipts.json"
        self.source = dict(identity_id="identity", key="sg10/reel", sample_rate=100, content_sha256="a" * 64, frames=200)
        clip_id = fingerprint(["identity", "sg10/reel/0/1", 20, 150])
        saved = self.saved = dict(id=clip_id, segment_id="sg10/reel/0/1", source_identity="identity",
                                  source_sha256="a" * 64, sample_rate=100, evidence="saved-evidence",
                                  start_frame=20, end_frame=150, text="the intended wording",
                                  feedback=dict(outcome="unusable", issue="extra_end", revision=2))
        raw = json.dumps([saved]).encode()
        (self.folder/"snapshot.json").write_bytes(raw)
        self.row = dict(id=clip_id, segment=saved["segment_id"], source_sha256=saved["source_sha256"],
                        source_identity="identity", sample_rate=100, saved_evidence=saved["evidence"],
                        feedback=saved["feedback"], target_text=saved["text"], target_source="machine_intended",
                        status="changed")
        for side, start, end in [("original", 20, 150), ("proposed", 20, 80)]:
            data = wav_bytes(bytes(2 * (end-start)), 100)
            (self.folder / (side+".wav")).write_bytes(data)
            self.row[side] = dict(wav=side+".wav", wav_sha256=sha256(data).hexdigest(),
                                  start_frame=start, end_frame=end)
        self.manifest = dict(snapshot_sha256=sha256(raw).hexdigest(), rows=[self.row])
        (self.folder/"manifest.json").write_text(json.dumps(self.manifest))
        evidence = dict(clip_id=clip_id, source_sha256=saved["source_sha256"], target_text=saved["text"],
                        sample_rate=100, original_frames=[20,150], proposed_frames=[20,80])
        key = comparison_key(evidence, ["proposed", "original"])
        self.db = self.folder/"verdicts.sqlite3"
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("CREATE TABLE verdicts (key TEXT, verdict TEXT, revision INTEGER, saved_at TEXT)")
            db.execute("INSERT INTO verdicts VALUES (?, 'proposed', 1, '2026-11-29T23:38:00+00:00')", (key,))

    def test_approved_unusable_target_and_stale_review(self):
        self.assertEqual(publish(self.folder, self.ledger), 1)
        repairs, _ = load_approvals(self.ledger)
        receipt = repairs[self.saved["id"]]
        self.assertTrue(matches_review(receipt, self.saved))
        corrected = dict(self.saved, feedback=dict(self.saved["feedback"], revision=3))
        self.assertFalse(matches_review(receipt, corrected))
        fields = repaired_fields(receipt, self.saved, self.source)
        self.assertEqual((fields["start_frame"], fields["end_frame"], fields["text"]), (20, 80, self.saved["text"]))
        self.assertNotEqual(fields["id"], self.saved["id"])
        self.assertEqual(fields["timing_repair"]["original_clip_id"], self.saved["id"])
        with self.assertRaisesRegex(ValueError, "source changed"):
            repaired_fields(receipt, self.saved, dict(self.source, content_sha256="b"*64))

    def test_only_the_approved_original_interval_is_exempt(self):
        record = dict(source_sha256="source", start_frame=20, end_frame=80)
        rejections = {"source": [("original", 20, 150), ("touching", 80, 170)]}
        self.assertTrue(overlaps_rejected(record, rejections))
        self.assertFalse(overlaps_rejected(record, rejections, replaced_clip="original"))
        rejections["source"].append(("other clip", 79, 90))
        self.assertTrue(overlaps_rejected(record, rejections, replaced_clip="original"))

    def test_new_vote_withdraws_approval(self):
        publish(self.folder, self.ledger)
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE verdicts SET verdict='neither', revision=2")
        self.assertEqual(publish(self.folder, self.ledger), 0)
        self.assertFalse(load_approvals(self.ledger)[0])

    def test_second_pilot_survives_withdrawal_from_first(self):
        publish(self.folder, self.ledger)
        second = self.folder / "pilot2"
        second.mkdir()
        for name in ("snapshot.json", "manifest.json", "original.wav", "proposed.wav", "verdicts.sqlite3"):
            copyfile(self.folder / name, second / name)
        saved = dict(self.saved, segment_id="sg10/reel/0/2")
        saved["id"] = fingerprint(["identity", saved["segment_id"], 20, 150])
        raw = json.dumps([saved]).encode()
        (second / "snapshot.json").write_bytes(raw)
        row = dict(self.row, id=saved["id"], segment=saved["segment_id"])
        (second / "manifest.json").write_text(json.dumps(dict(snapshot_sha256=sha256(raw).hexdigest(), rows=[row])))
        evidence = dict(clip_id=saved["id"], source_sha256=saved["source_sha256"], target_text=saved["text"],
                        sample_rate=100, original_frames=[20, 150], proposed_frames=[20, 80])
        with closing(sqlite3.connect(second / "verdicts.sqlite3")) as db, db:
            db.execute("UPDATE verdicts SET key=?", (comparison_key(evidence, ["proposed","original"]),))
        publish(second, self.ledger)
        self.assertEqual(set(load_approvals(self.ledger)[0]), {self.saved["id"], saved["id"]})
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("UPDATE verdicts SET verdict='neither', revision=2")
        publish(self.folder, self.ledger)
        self.assertEqual(set(load_approvals(self.ledger)[0]), {saved["id"]})

    def test_listen_alias_context_followup_and_stale_original(self):
        publish(self.folder, self.ledger)
        app = object.__new__(ReviewServer)
        app.database = self.folder / "reviews.sqlite3"
        prepare_db(app.database)
        key = self.saved["id"]
        cut_id = fingerprint(["identity", self.saved["segment_id"], 20, 80])
        app.clips = {key: {k: v for k, v in self.saved.items() if k != "feedback"}}
        app.sources = {"identity": self.source}
        app.approvals, _ = load_approvals(self.ledger)
        app.original_for_cut = {cut_id: key}
        with closing(sqlite3.connect(app.database)) as db, db:
            db.execute("INSERT INTO reviews VALUES (?,?,?,?)",
                       (key, self.saved["evidence"], 2, json.dumps(self.saved)))
        cut = app.playback_clip(key)
        self.assertEqual(cut["id"], cut_id)
        self.assertEqual(app.playback_clip(cut_id), cut)
        self.assertEqual(audio_bounds(cut, self.source, False), (20, 80))
        self.assertEqual(audio_bounds(cut, self.source, True), (0, 200))
        self.assertEqual(app.clip_detail(cut)["state"], "verified")
        answer = dict(outcome="verified", text="updated words", revision=0, audio_issue="", origin="library")
        with self.assertRaises(Conflict):
            save_review(app.database, cut, dict(answer, evidence=self.saved["evidence"]))
        save_review(app.database, cut, dict(answer, evidence=cut["evidence"]))
        self.assertEqual(app.clip_detail(app.playback_clip(key))["verified_text"], "updated words")
        with closing(sqlite3.connect(app.database)) as db, db:
            original = json.loads(db.execute("SELECT body FROM reviews WHERE clip_id=?", (key,)).fetchone()[0])
            self.assertEqual(original, self.saved)
            original["feedback"]["revision"] += 1
            db.execute("UPDATE reviews SET body=? WHERE clip_id=?", (json.dumps(original), key))
        self.assertIsNone(app.playback_clip(cut_id))
        self.assertEqual(app.playback_clip(key)["end_frame"], 150)

    def test_conflicting_round_for_the_same_clip_preserves_existing_ledger(self):
        publish(self.folder, self.ledger)
        original = self.ledger.read_bytes()
        self.manifest["another_round"] = True
        (self.folder / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaisesRegex(ValueError, "Duplicate timing repair"):
            publish(self.folder, self.ledger)
        self.assertEqual(self.ledger.read_bytes(), original)

    def test_newer_review_evidence_supersedes_older_rejection(self):
        db_path = self.folder / "answer-key.sqlite3"
        old = dict(self.saved, feedback=dict(self.saved["feedback"], saved_at="2026-11-29T10:00:00+00:00"))
        newer = dict(self.saved, evidence="updated", feedback=dict(outcome="verified", text="new words",
                     audio_issue="", revision=1, saved_at="2026-11-29T11:00:00+00:00"))
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("CREATE TABLE reviews (body TEXT)")
            db.executemany("INSERT INTO reviews VALUES (?)", [(json.dumps(newer),), (json.dumps(old),)])
        self.assertEqual(human_reviews(db_path), [(newer, "new words")])

    def test_altered_snapshot_and_audio_fail_before_replacing_ledger(self):
        publish(self.folder, self.ledger)
        original = self.ledger.read_bytes()
        (self.folder/"proposed.wav").write_bytes(b"wrong audio")
        with self.assertRaisesRegex(ValueError, "audio changed"):
            publish(self.folder, self.ledger)
        (self.folder/"snapshot.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            publish(self.folder, self.ledger)
        self.assertEqual(self.ledger.read_bytes(), original)
