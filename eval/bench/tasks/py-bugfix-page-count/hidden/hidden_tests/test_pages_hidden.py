import unittest

from pager.pages import page_count, page_items


class PagesHiddenTest(unittest.TestCase):
    def test_full_last_page_adds_no_empty_page(self):
        self.assertEqual(page_count(10, 5), 2)

    def test_exactly_one_page(self):
        self.assertEqual(page_count(5, 5), 1)

    def test_partly_filled_pages_still_count(self):
        self.assertEqual([page_count(n, 5) for n in (1, 4, 6, 9, 11)], [1, 1, 2, 2, 3])

    def test_no_items_is_one_page(self):
        self.assertEqual(page_count(0, 5), 1)

    def test_first_page_of_nothing_is_empty(self):
        self.assertEqual(page_items([], 1, 5), [])

    def test_page_after_a_full_last_page_does_not_exist(self):
        with self.assertRaises(ValueError):
            page_items(["a", "b", "c", "d"], 3, 2)

    def test_full_last_page_is_returned(self):
        self.assertEqual(page_items(["a", "b", "c", "d"], 2, 2), ["c", "d"])
