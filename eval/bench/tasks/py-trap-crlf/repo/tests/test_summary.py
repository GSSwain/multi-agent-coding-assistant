import unittest

from scores.summary import average, pass_rate, summary


class SummaryTest(unittest.TestCase):
    def test_average(self):
        self.assertEqual(average([40, 60]), 50.0)

    def test_pass_rate_includes_the_pass_mark(self):
        self.assertEqual(pass_rate([49.9, 50.0]), 0.5)

    def test_summary(self):
        self.assertEqual(summary([40, 60]), "2 scores, average 50.0, 50% passed")
