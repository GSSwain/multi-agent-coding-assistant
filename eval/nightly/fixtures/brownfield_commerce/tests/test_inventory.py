import unittest

from inventory.stock import is_in_stock
from notifications.dispatcher import format_receipt


class TestInventoryAndNotifications(unittest.TestCase):
    def test_stock_and_receipt(self):
        self.assertTrue(is_in_stock(5, 3))
        self.assertFalse(is_in_stock(2, 5))
        self.assertEqual(format_receipt("Ada", 22.0), "Receipt for Ada: $22.00")
