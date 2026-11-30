from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/review"))
from review_hgx_diagnostics import classify


class ListenAttributionTests(unittest.TestCase):
    def test_single_word_offer_cannot_restore_a_false_start(self):
        row = dict(id="x", mission="11", status="hgx_keep", original="I can hear you.",
                   text="I can hear you.", hgx=dict(old="hear", proposed="see", slot=2),
                   feedback=dict(outcome="verified", audio_issue="", text="I can, I can hear you."))
        self.assertEqual(classify(row)["route"], "outside_offered_word_choices")
        row["feedback"]["text"] = "I can see you."
        self.assertEqual(classify(row)["route"], "hgx_choice_candidate")
        row["feedback"]["audio_issue"] = "extra_start"
        self.assertEqual(classify(row)["route"], "cut_boundaries")

    def test_mixed_multiword_decisions_use_frozen_token_positions(self):
        row = dict(id="x", mission="15", status="word_decisions",
                   original="P30: prepare for limb activation", text="P30: prepared for LM activation",
                   hgx=dict(edits=[dict(token=1, old="prepare", new="prepared"),
                                   dict(token=3, old="limb", new="LM")]),
                   feedback=dict(outcome="verified", audio_issue="", text="P30, prepare for LM activation."))
        self.assertEqual(classify(row)["route"], "hgx_choice_candidate")
        row["hgx"]["edits"][1]["token"] = 4
        self.assertEqual(classify(row)["route"], "hgx_or_candidate_rules")

    def test_uncertain_legacy_edge_still_needs_listening(self):
        row = dict(id="x", mission="15", status="hgx_keep", original="We copy over",
                   text="We copy over", hgx=dict(old="over", proposed="that", slot=2),
                   feedback=dict(outcome="verified", text="We copy"))
        self.assertEqual(classify(row)["route"], "edge_diff_needs_listening")
