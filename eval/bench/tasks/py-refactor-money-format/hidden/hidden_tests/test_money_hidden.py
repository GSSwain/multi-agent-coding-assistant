import ast
import importlib
import unittest
from pathlib import Path

from reports.statement import statement

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def format_money(cents):
    # Imported here so the other tests still run when the module is missing.
    return importlib.import_module("reports.money").format_money(cents)


class MoneyHiddenTest(unittest.TestCase):
    def test_formats_amounts(self):
        cases = {0: "$0.00", 5: "$0.05", 1250: "$12.50", 123456789: "$1,234,567.89"}
        for cents, text in cases.items():
            self.assertEqual(format_money(cents), text)

    def test_formats_negative_amounts(self):
        self.assertEqual(format_money(-5), "-$0.05")
        self.assertEqual(format_money(-123456), "-$1,234.56")

    def check_uses_shared_function(self, name):
        nodes = list(ast.walk(ast.parse((REPORTS / name).read_text(encoding="utf-8"))))
        called = {
            getattr(node.func, "id", getattr(node.func, "attr", ""))
            for node in nodes
            if isinstance(node, ast.Call)
        }
        self.assertIn("format_money", called)
        self.assertNotIn("divmod", called)
        self.assertFalse([n for n in nodes if isinstance(n, (ast.Div, ast.FloorDiv, ast.Mod))])

    def test_invoice_uses_it(self):
        self.check_uses_shared_function("invoice.py")

    def test_refund_uses_it(self):
        self.check_uses_shared_function("refund.py")

    def test_statement_uses_it(self):
        self.check_uses_shared_function("statement.py")

    def test_empty_statement_is_unchanged(self):
        self.assertEqual(statement([]), "Balance: $0.00")
