import unittest

from fetcher.retry import retry


class RetryTest(unittest.TestCase):
    def test_returns_the_result(self):
        self.assertEqual(retry(lambda: "ok"), "ok")

    def test_other_errors_are_not_retried(self):
        calls = []

        def fail():
            calls.append(1)
            raise KeyError("x")

        with self.assertRaises(KeyError):
            retry(fail, delay=0)
        self.assertEqual(len(calls), 1)

    def test_attempts_must_be_positive(self):
        with self.assertRaises(ValueError):
            retry(lambda: "ok", attempts=0)
