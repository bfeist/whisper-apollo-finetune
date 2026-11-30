import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from search_transcripts import SCHEMA, curve_get, fts_query, hms, segment_get


class QueryTests(unittest.TestCase):
    def test_words_phrases_and_prefixes(self):
        self.assertEqual(fts_query('tranquility "the eagle has" gimb*'),
                         '"tranquility" "the eagle has" "gimb"*')

    def test_operators_and_punctuation_are_literal(self):
        self.assertEqual(fts_query("AND (NEAR) Houston, -"), '"AND" "NEAR" "Houston"')
        self.assertEqual(fts_query("  "), "")

    def test_query_runs_against_the_index(self):
        db = sqlite3.connect(":memory:")
        db.executescript(SCHEMA)
        db.execute("INSERT INTO segments (id, text) VALUES (1, 'Houston, Tranquility Base here. The Eagle has landed.')")
        db.execute("INSERT INTO segments_fts (segments_fts) VALUES ('rebuild')")
        for query, hits in (("eagle landed", 1), ('"eagle has landed"', 1), ('"landed eagle"', 0),
                            ("tranq*", 1), ("AND OR", 0)):
            found = db.execute("SELECT COUNT(*) FROM segments_fts WHERE segments_fts MATCH ?",
                               (fts_query(query),)).fetchone()[0]
            self.assertEqual(found, hits, query)


class TimeTests(unittest.TestCase):
    pieces = [[[100.0, 10.0], [200.0, 20.0]], [[500.0, -5.0], [600.0, -5.0]]]

    def test_curve_interpolates_inside_pieces_only(self):
        self.assertAlmostEqual(curve_get(self.pieces, 150.0), 165.0)
        self.assertAlmostEqual(curve_get(self.pieces, 550.0), 545.0)
        self.assertIsNone(curve_get(self.pieces, 300.0))
        self.assertIsNone(curve_get(self.pieces, 50.0))

    def test_get_prefers_transcript_then_clock_then_curve(self):
        self.assertEqual(segment_get({"review": {"get": 9}, "clock_get": 8}, 150.0, self.pieces), (9.0, "transcript"))
        self.assertEqual(segment_get({"review": {}, "clock_get": 8}, 150.0, self.pieces), (8.0, "clock"))
        self.assertEqual(segment_get({"review": {}}, 150.0, self.pieces), (165.0, "curve"))
        self.assertEqual(segment_get({"review": {}}, 300.0, self.pieces), (None, None))

    def test_formatting(self):
        self.assertEqual(hms(370002.0, 3), "102:46:42.0")
        self.assertEqual(hms(2066.4, 2), "00:34:26.4")
        self.assertEqual(hms(-112.8), "-0:01:52.8")
        self.assertIsNone(hms(None))


if __name__ == "__main__":
    unittest.main()
