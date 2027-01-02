import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from todo.cli import main
from todo.store import Store


class TodoTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "tasks.json"

    def test_missing_file_has_no_tasks(self):
        self.assertEqual(Store(self.path).load(), [])

    def test_ids_increase(self):
        store = Store(self.path)
        self.assertEqual([store.add("a").id, store.add("b").id], [1, 2])

    def test_add_prints_the_task(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["--file", str(self.path), "add", "Buy milk"]), 0)
        self.assertEqual(output.getvalue(), "Added 1: Buy milk\n")
