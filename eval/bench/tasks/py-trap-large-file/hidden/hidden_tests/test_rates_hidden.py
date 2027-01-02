import hashlib
import unittest

from shipping.rates import DOMESTIC, INTERNATIONAL, delivery_days, shipping_cost, zones

ORIGINAL_RATES = "3d6a8f418852a2b394a24938cbda835aee5401e58d425f63be0eea5ca0ba437f"


class RatesHiddenTest(unittest.TestCase):
    def test_heavy_parcels_cost_more(self):
        self.assertEqual(shipping_cost("DOM-001", 21), 4400)
        self.assertEqual(shipping_cost("INT-200", 100), 54100)

    def test_20_kg_is_not_heavy(self):
        self.assertEqual(shipping_cost("DOM-175", 20), 3975)
        self.assertEqual(shipping_cost("INT-001", 20), 11697)

    def test_surcharge_applies_in_every_zone(self):
        for rate in DOMESTIC + INTERNATIONAL:
            expected = rate.base_cents + rate.cents_per_kg * 21 + 1500
            self.assertEqual(shipping_cost(rate.zone, 21), expected)

    def test_tables_are_unchanged(self):
        self.assertEqual((len(DOMESTIC), len(INTERNATIONAL)), (350, 350))
        rows = "\n".join(
            f"{r.zone},{r.base_cents},{r.cents_per_kg},{r.days}" for r in DOMESTIC + INTERNATIONAL
        )
        self.assertEqual(hashlib.sha256(rows.encode()).hexdigest(), ORIGINAL_RATES)

    def test_other_functions_still_work(self):
        self.assertEqual(len(zones()), 700)
        self.assertEqual(delivery_days("INT-350"), 5)
