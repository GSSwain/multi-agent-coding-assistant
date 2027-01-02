import unittest

from notify.registry import notify

NUMBER = "+61400000000"


class SmsHiddenTest(unittest.TestCase):
    def test_sends_a_text_message(self):
        self.assertEqual(notify("sms", NUMBER, "Hello"), f"SMS to {NUMBER}: Hello")

    def test_long_text_is_cut(self):
        self.assertEqual(notify("sms", NUMBER, "a" * 160), f"SMS to {NUMBER}: " + "a" * 160)
        self.assertEqual(notify("sms", NUMBER, "a" * 161), f"SMS to {NUMBER}: " + "a" * 157 + "...")

    def test_number_must_start_with_plus(self):
        # Checks the channel itself first, so this fails before the channel exists.
        notify("sms", NUMBER, "Hello")
        with self.assertRaises(ValueError):
            notify("sms", "0400000000", "Hello")

    def test_email_still_works(self):
        self.assertEqual(notify("email", "a@b.example", "Hi"), "Email to a@b.example: Hi")
