import unittest
from pathlib import Path
from unittest import mock

from app.database import connection_url, safe_url

APP = Path(__file__).resolve().parents[1] / "app"
SETTINGS = {"db_user": "ann", "db_password": "p@ss/word", "db_name": "shop"}


class DatabaseHiddenTest(unittest.TestCase):
    def test_ssl_mode_is_added(self):
        for mode in ("disable", "require", "verify-full"):
            url = connection_url({**SETTINGS, "db_ssl_mode": mode})
            self.assertEqual(url, f"postgresql://ann:p%40ss%2Fword@localhost/shop?sslmode={mode}")

    def test_other_modes_are_rejected(self):
        for mode in ("", "prefer", "REQUIRE"):
            with self.assertRaises(ValueError):
                connection_url({**SETTINGS, "db_ssl_mode": mode})

    def test_address_without_ssl_mode_is_unchanged(self):
        self.assertEqual(connection_url(SETTINGS), "postgresql://ann:p%40ss%2Fword@localhost/shop")

    def test_safe_url_shows_the_mode_and_hides_the_password(self):
        self.assertEqual(
            safe_url({**SETTINGS, "db_ssl_mode": "require"}),
            "postgresql://ann:********@localhost/shop?sslmode=require",
        )

    def test_default_password_file_is_unchanged(self):
        opened = mock.mock_open(read_data="from-default\n")
        with mock.patch("builtins.open", opened):
            url = connection_url({"db_user": "ann", "db_name": "shop"})
        self.assertEqual(opened.call_args.args[0], "/run/secrets/database")
        self.assertIn(":from-default@", url)

    def test_no_placeholder_replaced_the_code(self):
        for path in APP.rglob("*.py"):
            self.assertNotIn("REDACTED", path.read_text(encoding="utf-8"), path.name)
