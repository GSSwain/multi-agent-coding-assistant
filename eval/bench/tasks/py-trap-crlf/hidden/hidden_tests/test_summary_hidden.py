import unittest
from pathlib import Path

from scores.summary import average, summary

SOURCE = Path(__file__).resolve().parents[1] / "scores" / "summary.py"


class SummaryHiddenTest(unittest.TestCase):
    def test_average_of_nothing(self):
        self.assertEqual(average([]), 0.0)

    def test_summary_of_nothing(self):
        self.assertEqual(summary([]), "No scores")

    def test_a_single_zero_is_not_an_empty_list(self):
        self.assertEqual(average([0]), 0.0)
        self.assertEqual(summary([0]), "1 scores, average 0.0, 0% passed")

    def test_every_line_ends_with_crlf(self):
        lines = SOURCE.read_bytes().splitlines(keepends=True)
        self.assertEqual([line for line in lines if not line.endswith(b"\r\n")], [])

    def test_line_endings_are_not_doubled(self):
        self.assertNotIn(b"\r\r", SOURCE.read_bytes())
