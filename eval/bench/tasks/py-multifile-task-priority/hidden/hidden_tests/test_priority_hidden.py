import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from todo.cli import main
from todo.store import Store


class PriorityHiddenTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "tasks.json"

    def run_cli(self, *args):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["--file", str(self.path), *args]), 0)
        return output.getvalue()

    def test_default_priority_is_normal(self):
        self.assertEqual(Store(self.path).add("a").priority, "normal")

    def test_priority_is_saved_and_loaded(self):
        Store(self.path).add("a", priority="high")
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))[0]["priority"], "high")
        self.assertEqual(Store(self.path).load()[0].priority, "high")

    def test_old_files_still_load(self):
        self.path.write_text('[{"id": 1, "title": "old"}]', encoding="utf-8")
        self.assertEqual(Store(self.path).load()[0].priority, "normal")

    def test_unknown_priority_is_rejected_and_not_saved(self):
        with self.assertRaises(ValueError):
            Store(self.path).add("a", priority="urgent")
        self.assertEqual(Store(self.path).load(), [])

    def test_list_shows_high_first_and_keeps_order_within_a_priority(self):
        self.run_cli("add", "one", "--priority", "low")
        self.run_cli("add", "two")
        self.run_cli("add", "three", "--priority", "high")
        self.run_cli("add", "four")
        expected = "3: [high] three\n2: [normal] two\n4: [normal] four\n1: [low] one\n"
        self.assertEqual(self.run_cli("list"), expected)

    def test_load_keeps_the_order_tasks_were_added(self):
        store = Store(self.path)
        store.add("one", priority="low")
        store.add("two", priority="high")
        self.assertEqual([task.title for task in store.load()], ["one", "two"])

    def test_command_line_rejects_unknown_priority(self):
        # Checks the option itself first, so this fails before the option exists.
        self.run_cli("add", "a", "--priority", "low")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            main(["--file", str(self.path), "add", "b", "--priority", "urgent"])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual([task.title for task in Store(self.path).load()], ["a"])
