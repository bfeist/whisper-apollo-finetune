from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hgx_multiword_pilot import applied_slot_conflict, slot_conflict


def edit(token, old, new, choice="replace"):
    return dict(token=token, old=old, new=new, choice=choice)


class AppliedSlotTests(unittest.TestCase):
    def test_shifted_words_within_applied_run(self):
        edits = [edit(1, "mapping", "the"), edit(2, "camera", "Mapping"), edit(3, "on", "Camera")]
        self.assertEqual(applied_slot_conflict("on; the Mapping Camera", edits), "reference_word_shift")
        # The source word moves by two slots here.
        edits = [edit(0, "seeing", "of"), edit(1, "suggestions", "them"), edit(2, "of", "in")]
        self.assertEqual(applied_slot_conflict("of them in", edits), "reference_word_shift")
        edits[1]["choice"] = "keep"
        self.assertIsNone(applied_slot_conflict("of them in", edits))

    def test_printed_initials_require_two_applied_slots(self):
        edits = [edit(2, "SPS", "G"), edit(3, "GNN", "N")]
        self.assertEqual(applied_slot_conflict("now use G&N", edits), "joined_reference_initials")
        self.assertIsNone(applied_slot_conflict("now use G, N", edits))
        edits[0]["choice"] = "keep"
        self.assertIsNone(applied_slot_conflict("now use G&N", edits))

    def test_keep_replace_and_all_keeps_remain_eligible(self):
        edits = [edit(0, "and", "minutes", "keep"), edit(1, "then", "and")]
        self.assertEqual(slot_conflict("minutes and", edits), "reference_word_shift")
        self.assertIsNone(applied_slot_conflict("minutes and", edits))
        edits[1]["choice"] = "keep"
        self.assertIsNone(applied_slot_conflict("minutes and", edits))

    def test_ordinary_substitutions_and_nonconsecutive_slots(self):
        self.assertIsNone(applied_slot_conflict("ascent weight", [edit(0, "assent", "ascent"),
                                                                  edit(1, "Wade", "weight")]))
        self.assertIsNone(applied_slot_conflict("of that in", [edit(0, "seeing", "of"), edit(2, "of", "in")]))
