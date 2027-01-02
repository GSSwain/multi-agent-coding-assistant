import unittest

from notify.registry import notify


class NotifyTest(unittest.TestCase):
    def test_email(self):
        self.assertEqual(
            notify("email", "ann@example.com", "Hello"), "Email to ann@example.com: Hello"
        )

    def test_unknown_channel(self):
        with self.assertRaises(ValueError):
            notify("pigeon", "ann", "Hello")
