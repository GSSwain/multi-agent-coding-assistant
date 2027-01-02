import re
import unittest
from pathlib import Path

from fetcher.retry import retry

README = Path(__file__).resolve().parents[1] / "README.md"


class RetryHiddenTest(unittest.TestCase):
    def count_calls(self, **options):
        calls = []

        def fail():
            calls.append(1)
            raise ConnectionError

        with self.assertRaises(ConnectionError):
            retry(fail, delay=0, **options)
        return len(calls)

    def test_default_is_five_attempts(self):
        self.assertEqual(self.count_calls(), 5)

    def test_attempts_can_still_be_set(self):
        self.assertEqual(self.count_calls(attempts=2), 2)

    def test_readme_table_shows_the_new_default(self):
        text = README.read_text(encoding="utf-8")
        row = re.search(r"^\|\s*`attempts`\s*\|\s*`?(\w+)`?\s*\|", text, re.MULTILINE)
        self.assertIsNotNone(row)
        self.assertEqual(row.group(1), "5")

    def test_readme_text_shows_the_new_default(self):
        text = README.read_text(encoding="utf-8")
        self.assertRegex(text, r"(?i)\b(5|five)\b[\w\s]*\battempts")
        self.assertNotRegex(text, r"(?i)\b(3|three)\b[\w\s]*\battempts")

    def test_rest_of_the_readme_is_kept(self):
        text = README.read_text(encoding="utf-8")
        for part in ("# Fetcher", "retry(download)", "| `delay` | `0.5` |", "Run the tests with"):
            self.assertIn(part, text)
