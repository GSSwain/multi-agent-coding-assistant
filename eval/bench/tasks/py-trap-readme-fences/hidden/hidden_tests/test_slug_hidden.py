import hashlib
import re
import unittest
from pathlib import Path

from slugs.slug import slugify

README = Path(__file__).resolve().parents[1] / "README.md"
# The README without the new row must be the same as before.
ORIGINAL_README = "f32b85a453057a0cf4439383a70d159907d63be58515c2c0bbfccf4398140443"


class SlugHiddenTest(unittest.TestCase):
    def test_keeps_whole_words_that_fit(self):
        self.assertEqual(slugify("one two three", max_length=8), "one-two")
        self.assertEqual(slugify("one two three", max_length=7), "one-two")
        self.assertEqual(slugify("one two three", max_length=6), "one")
        self.assertEqual(slugify("one two", separator="--", max_length=8), "one--two")
        self.assertEqual(slugify("one two", separator="--", max_length=7), "one")

    def test_cuts_a_first_word_that_is_too_long(self):
        self.assertEqual(slugify("extraordinary day", max_length=5), "extra")

    def test_no_limit(self):
        self.assertEqual(slugify("one two three", max_length=None), "one-two-three")
        self.assertEqual(slugify("one two three", max_length=13), "one-two-three")

    def test_limit_below_one_is_rejected(self):
        for limit in (0, -1):
            with self.assertRaises(ValueError):
                slugify("one", max_length=limit)

    def split_readme(self):
        lines = README.read_text(encoding="utf-8").splitlines()
        added = [i for i, line in enumerate(lines) if re.match(r"\|\s*`max_length`", line)]
        return lines, added

    def test_readme_has_the_new_row(self):
        lines, added = self.split_readme()
        self.assertEqual(len(added), 1)
        self.assertTrue(lines[added[0] - 1].startswith("| `separator` |"))
        self.assertEqual(lines[added[0]].split("|")[2].strip(" `"), "None")

    def test_rest_of_the_readme_is_unchanged(self):
        lines, added = self.split_readme()
        rest = "\n".join(line for i, line in enumerate(lines) if i not in added) + "\n"
        self.assertEqual(hashlib.sha256(rest.encode()).hexdigest(), ORIGINAL_README, rest)
