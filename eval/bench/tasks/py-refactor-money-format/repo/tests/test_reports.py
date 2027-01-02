import unittest

from reports.invoice import invoice_line
from reports.refund import refund_message
from reports.statement import statement


class ReportsTest(unittest.TestCase):
    def test_invoice_line(self):
        self.assertEqual(invoice_line("Mug", 1250), "Mug: $12.50")

    def test_invoice_discount_line(self):
        self.assertEqual(invoice_line("Discount", -5), "Discount: -$0.05")

    def test_refund_message(self):
        self.assertEqual(refund_message("A1", 123456), "Order A1: we refunded $1,234.56.")

    def test_refund_must_be_positive(self):
        with self.assertRaises(ValueError):
            refund_message("A1", 0)

    def test_statement(self):
        text = statement([("Sale", 1000), ("Refund", -2500)])
        self.assertEqual(text, "Sale: $10.00\nRefund: -$25.00\nBalance: -$15.00")
