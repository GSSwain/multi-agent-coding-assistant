import unittest

from stock.levels import describe, needs_order


class LevelsTest(unittest.TestCase):
    def test_only_low_stock_needs_an_order(self):
        self.assertTrue(needs_order(1))
        self.assertFalse(needs_order(100))

    def test_describes_an_item(self):
        self.assertEqual(describe("Tea", 100), "Tea: 100 left")
