import unittest

from billing.calculator import calculate_invoice_total
from billing.models import LineItem


class TestBilling(unittest.TestCase):
    def test_standard_invoice_total(self):
        items = [LineItem("SKU-1", 2, 10.0)]
        self.assertEqual(calculate_invoice_total(items, tax_rate=0.10), 22.0)
