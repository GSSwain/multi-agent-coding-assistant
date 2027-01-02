import unittest

from slugs.slug import slugify


class SlugTest(unittest.TestCase):
    def test_joins_lower_case_words(self):
        self.assertEqual(slugify("Hello, World!"), "hello-world")

    def test_separator_can_be_changed(self):
        self.assertEqual(slugify("Hello, World!", separator="_"), "hello_world")

    def test_text_without_words_is_empty(self):
        self.assertEqual(slugify("?!"), "")
