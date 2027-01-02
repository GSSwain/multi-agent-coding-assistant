import unittest

from shipping.rates import delivery_days, shipping_cost, zones


class RatesTest(unittest.TestCase):
    def test_cost_depends_on_weight(self):
        self.assertEqual(shipping_cost("DOM-001", 1), 840)
        self.assertEqual(shipping_cost("INT-350", 3), 4490)

    def test_weight_must_be_positive(self):
        with self.assertRaises(ValueError):
            shipping_cost("DOM-001", 0)

    def test_unknown_zone(self):
        with self.assertRaises(KeyError):
            delivery_days("DOM-999")

    def test_zones_start_with_domestic(self):
        self.assertEqual(zones()[0], "DOM-001")
