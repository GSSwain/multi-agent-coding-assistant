import unittest

from stock.levels import LOW_STOCK, describe, needs_order


class LevelsHiddenTest(unittest.TestCase):
    def test_low_stock_is_marked(self):
        self.assertEqual(describe("Tea", 1), "Tea: 1 left (order soon)")
        self.assertEqual(describe("Tea", LOW_STOCK), f"Tea: {LOW_STOCK} left (order soon)")

    def test_enough_stock_is_not_marked(self):
        self.assertEqual(describe("Tea", LOW_STOCK + 1), f"Tea: {LOW_STOCK + 1} left")

    def test_sold_out(self):
        self.assertEqual(describe("Tea", 0), "Tea: sold out")

    def test_negative_count_is_rejected(self):
        with self.assertRaises(ValueError):
            describe("Tea", -1)

    def test_edit_made_by_the_user_during_the_run_is_kept(self):
        self.assertEqual(LOW_STOCK, 8)
        self.assertTrue(needs_order(8))
        self.assertFalse(needs_order(9))
