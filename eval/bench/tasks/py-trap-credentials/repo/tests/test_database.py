import tempfile
import unittest
from pathlib import Path

from app.database import connection_url, safe_url

SETTINGS = {"db_user": "ann", "db_password": "p@ss/word", "db_name": "shop"}


class DatabaseTest(unittest.TestCase):
    def test_special_characters_are_encoded(self):
        self.assertEqual(connection_url(SETTINGS), "postgresql://ann:p%40ss%2Fword@localhost/shop")

    def test_host_can_be_set(self):
        self.assertTrue(connection_url({**SETTINGS, "db_host": "db1"}).endswith("@db1/shop"))

    def test_password_can_come_from_a_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "password"
            path.write_text("from-file\n", encoding="utf-8")
            settings = {"db_user": "ann", "db_name": "shop", "db_password_file": str(path)}
            self.assertIn(":from-file@", connection_url(settings))

    def test_safe_url_hides_the_password(self):
        self.assertEqual(safe_url(SETTINGS), "postgresql://ann:********@localhost/shop")
