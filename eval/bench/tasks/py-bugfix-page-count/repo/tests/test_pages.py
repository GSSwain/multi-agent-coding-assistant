import unittest

from pager.pages import page_count, page_items


class PagesTest(unittest.TestCase):
    def test_last_page_partly_filled(self):
        self.assertEqual(page_count(11, 5), 3)

    def test_page_size_must_be_positive(self):
        with self.assertRaises(ValueError):
            page_count(10, 0)

    def test_items_on_a_page(self):
        self.assertEqual(page_items(["a", "b", "c"], 2, 2), ["c"])
