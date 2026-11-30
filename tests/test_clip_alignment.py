import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from clip_alignment import alignment_hold
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/review"))
from realign_clip import review_trim


def segment(spans, whisper, probability):
    return {"sf": spans[0][0], "ef": spans[-1][1], "wsf": whisper[0], "wef": whisper[1],
            "flags": ["aligned"], "words": [
                {"sf": a, "ef": b, "ap": probability, "flags": []} for a, b in spans]}


class ClipAlignmentTests(unittest.TestCase):
    def test_listening_recommendations_skip_extensions_duplicates_and_tiny_changes(self):
        window = {"proposed_clip_frames": [100, 300], "median_word_probability": .04}
        result = {"sample_rate": 100, "text": "Ready to go?", "previous_text": "Stand by.",
                  "following_text": "Yeah.", "windows": [window]}
        self.assertEqual(review_trim(result, [110, 800]), [100, 300])
        self.assertIsNone(review_trim(result, [101, 304]))
        self.assertIsNone(review_trim(result, [100, 200]))
        self.assertIsNone(review_trim(result, [180, 900]))
        result["previous_text"] = "Ready to go."
        self.assertIsNone(review_trim(result, [100, 800]))

    def test_training_hold_requires_an_actual_omitted_interval_between_words(self):
        turn = segment([(10, 40), (70, 90), (515, 525)], (20, 510), 0.5)
        self.assertEqual(alignment_hold(turn, 100, speech_windows=[(0, 140), (480, 550)]),
                         "ctc_gap_across_speech_windows")
        for windows in ([(0, 550)], [(0, 140), (140, 550)], [(0, 140), (180, 550)],
                        [(0, 550), (980, 1100)]):
            self.assertIsNone(alignment_hold(turn, 100, speech_windows=windows))
        self.assertIsNone(alignment_hold(segment([(500, 510), (520, 540), (560, 580)], (0, 0), .01),
                                         100, speech_windows=[(410, 620)]))

    def test_gap_that_dominates_a_clip(self):
        spans = [(20, 42), (48, 56), (814, 818)]
        self.assertEqual(alignment_hold(segment(spans, (0, 120), 0.1), 100), "ctc_gap_dominates_clip")
        self.assertIsNone(alignment_hold(segment([(0, 150), (510, 690), (720, 900)], (0, 900), 0.1), 100))

    def test_disjoint_weak_alignment(self):
        spans = [(500, 510), (520, 540), (560, 580)]
        self.assertEqual(alignment_hold(segment(spans, (250, 250), 0.01), 100), "ctc_weak_and_displaced")
        self.assertIsNone(alignment_hold(segment(spans, (250, 250), 0.5), 100))
        self.assertIsNone(alignment_hold(segment(spans, (490, 575), 0.01), 100))
        self.assertIsNone(alignment_hold(segment(spans, (None, None), 0.01), 100))
