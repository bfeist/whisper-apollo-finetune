import unittest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from historical_sources import HistoricalReadings, PassageUsage
from training_data import validate_historical_label


def passage(edition, text, get=100, event="turn"):
    return dict(edition=edition, text=text, get_seconds=get, event_id=event, speaker="CDR",
                url="https://example.org/transcript#page=4", chapter_sha256="a"*64)


class HistoricalSourceTests(unittest.TestCase):
    def test_either_edition_can_support_the_complete_segment(self):
        text = "we have the landing gear down"
        for edition in ("afj", "alsj", "printed"):
            source = HistoricalReadings([passage(edition, "Houston " + text + " now")])
            self.assertEqual(source.support("turn", 100, text)["text"], text)
            self.assertIsNone(source.support("turn", 100, text + " and locked"))
            self.assertIsNone(source.support("turn", 250, text))

    def test_unsupported_keep_and_ambiguous_call(self):
        text = "we have the landing gear down"
        source = HistoricalReadings([passage("printed", text)])
        self.assertIsNone(source.support("turn", 100, text.replace("gear", "light")))
        self.assertIsNone(HistoricalReadings([]).support("turn", 100, text))
        repeated = HistoricalReadings([passage("afj", text, 99, "a"), passage("afj", text, 101, "b")])
        self.assertIsNone(repeated.support("master-line-1", 100, text))

    def test_same_call_in_two_documents_and_adjacent_unrelated_turn(self):
        text = "we have the landing gear down"
        journal = passage("afj", text)
        pdf = dict(passage("printed", text, event="pdf"), chapter_sha256="b"*64, speaker="Scott")
        sources = HistoricalReadings([journal, pdf])
        self.assertIsNotNone(sources.support("old-master-id", 100, text))
        disputed = passage("afj", "we have the landing light down")
        next_turn = passage("afj", text, 101, "different-turn")
        self.assertIsNone(HistoricalReadings([disputed, next_turn]).support("turn", 100, text))

    def test_loader_requires_source_evidence_and_resolved_edits(self):
        raw = "we have the landing light down"
        label = raw.replace("light", "gear")
        row = dict(id="clip", asr_text=raw, text=label, label_method="hgx_replace", training_approved=True)
        with self.assertRaises(ValueError):
            validate_historical_label(row)
        row["historical_reference"] = HistoricalReadings([passage("printed", label)]).support("turn", 100, label)
        with self.assertRaises(ValueError):
            validate_historical_label(row)
        row.update(decision="receipt", training_approved=False)
        validate_historical_label(row)
        row.update(label_method="word_decisions", edits=[dict(token=4, old="light", new="gear", choice="abstain")])
        with self.assertRaises(ValueError):
            validate_historical_label(row)
        row["edits"][0]["choice"] = "replace"
        validate_historical_label(row)

    def test_one_whisper_clip_can_start_and_end_inside_different_rows(self):
        a = passage("afj", "Houston we can see", event="a")
        b = dict(passage("afj", "the landing gear now", 103, "b"), previous_event="a")
        c = dict(passage("afj", "roger copy that", 105, "c"), previous_event="b")
        d = dict(passage("afj", "standing by", 108, "d"), previous_event="c")
        sources = HistoricalReadings([a, b, c, d])
        ref = sources.locate("landing gear now roger copy".split(), 99, 110)
        self.assertEqual([(p["event_id"], p["start_token"], p["end_token"]) for p in ref["parts"]],
                         [("b", 1, 4), ("c", 0, 2)])
        self.assertEqual(sources.context(ref)["previous"], a["text"])
        self.assertEqual(sources.context(ref)["following"], d["text"])
        self.assertTrue(sources.verify(ref))
        disputed = sources.locate("landing light now roger copy".split(), 99, 110, substitutions=True)
        self.assertEqual(disputed, ref)
        del c["previous_event"]
        self.assertIsNone(HistoricalReadings([a,b,c,d]).locate("landing gear now roger copy".split(), 99, 110))

    def test_disjoint_whisper_clips_can_share_a_typed_row(self):
        sources = HistoricalReadings([passage("printed", "we see the moon through the left window")])
        first = sources.support("turn", 100, "we see the moon")
        last = sources.support("turn", 100, "through the left window")
        usage = PassageUsage()
        self.assertTrue(usage.claim("15", "turn", "train", first))
        self.assertTrue(usage.claim("15", "turn", "train", last))
        self.assertFalse(usage.claim("15", "another-copy", "train", last))

    def test_existing_keep_needs_coverage_but_can_disagree_with_transcript(self):
        raw = "we have the landing light down"
        sources = HistoricalReadings([passage("printed", "we have the landing gear down")])
        ref = sources.support("turn", 100, raw, linked=True)
        row = dict(id="clip", asr_text=raw, text=raw, label_method="hgx_keep", decision="receipt",
                   historical_reference=ref)
        self.assertNotEqual(ref["text"], row["text"])
        validate_historical_label(row)
        self.assertIsNone(sources.support("missing", 500, raw, linked=True))
