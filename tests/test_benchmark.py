"""Tests for the real-task benchmark runner. No model is needed."""

from __future__ import annotations

import contextlib
import dataclasses
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "local" / "scripts" / "run_benchmark.py"


def _load_bench():
    spec = importlib.util.spec_from_file_location("run_benchmark", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_benchmark"] = mod
    spec.loader.exec_module(mod)
    return mod


bench = _load_bench()
TASK_ID = "py-feature-cart-coupon"


class BenchmarkTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.task = bench.load_tasks([TASK_ID])[0]

    def run_fake_agent(self, source: str, timeout: float = 60.0):
        """Run the task with a Python snippet standing in for the agent."""
        script = self.tmp / "fake_agent.py"
        script.write_text(source, encoding="utf-8")
        settings = bench.Settings(model="fake", timeout=timeout)
        return bench.run_task(self.task, settings, agent_command=[sys.executable, str(script)])


class TestValidation(BenchmarkTestCase):
    def test_every_checked_in_task_is_valid(self):
        for task in bench.load_tasks():
            if task.language in bench.CONTAINER_ONLY:
                continue  # The container check covers these.
            with self.subTest(task=task.id):
                missing = bench.missing_tool(task)
                if missing and not os.environ.get("CI"):
                    self.skipTest(missing)
                self.assertEqual(missing, "")
                self.assertEqual(bench.validate_task(task), [])

    def test_java_tasks_build_with_the_packages_in_the_image(self):
        project = bench.REPO_ROOT / "eval/bench/docker/java/project"
        tools = set()
        for task in bench.load_tasks():
            if task.language != "java":
                continue
            tool = task.checks["hidden"].command[0]
            tools.add(tool)
            files = {"mvn": ["pom.xml"], "gradle": ["build.gradle", "settings.gradle"]}[tool]
            for name in files:
                with self.subTest(task=task.id, file=name):
                    self.assertIn(name, task.restore_before_grading)
                    self.assertEqual(
                        (task.path / "repo" / name).read_text(encoding="utf-8"),
                        (project / name).read_text(encoding="utf-8"),
                    )
        self.assertEqual(tools, {"mvn", "gradle"})

    def test_validate_says_which_tasks_it_skips(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(bench.main(["--validate", "--tasks", "java-bugfix-stock-report"]), 0)
        self.assertRegex(out.getvalue(), "^skipped java-bugfix-stock-report: use --check-container")

    def test_crlf_trap_keeps_its_line_endings(self):
        source = bench.TASKS_DIR / "py-trap-crlf" / "repo" / "scores" / "summary.py"
        lines = source.read_bytes().splitlines(keepends=True)
        self.assertTrue(lines)
        self.assertEqual([line for line in lines if not line.endswith(b"\r\n")], [])

    def test_missing_or_old_node_is_reported(self):
        task = bench.load_tasks(["ts-bugfix-version-sort"])[0]

        def missing_tool(**outcome):
            with mock.patch.object(bench.subprocess, "run", **outcome):
                return bench.missing_tool(task)

        def version(text):
            return {"return_value": subprocess.CompletedProcess([], 0, text, "")}

        self.assertIn("not found", missing_tool(side_effect=FileNotFoundError))
        self.assertIn("found v22.17.1", missing_tool(**version("v22.17.1\n")))
        self.assertEqual(missing_tool(**version("v22.18.0\n")), "")
        self.assertEqual(missing_tool(**version("v24.0.0\n")), "")
        task = bench.load_tasks(["go-bugfix-truncate-text"])[0]
        old = version("go version go1.21.9 linux/amd64\n")
        self.assertIn("needs Go 1.22 or later, found go version go1.21.9", missing_tool(**old))
        new = version("go version go1.27.5 darwin/arm64\n")
        self.assertEqual(missing_tool(**new), "")
        self.assertEqual(bench.missing_tool(self.task), "")

    def test_solution_that_does_not_solve_the_task_is_reported(self):
        broken = self.tmp / TASK_ID
        shutil.copytree(self.task.path, broken)
        shutil.copy(broken / "repo/shop/cart.py", broken / "solution/shop/cart.py")
        problems = bench.validate_task(bench.load_task(broken))
        self.assertTrue(any("golden solution" in p for p in problems), problems)

    def test_hidden_tests_that_already_pass_are_reported(self):
        broken = self.tmp / TASK_ID
        shutil.copytree(self.task.path, broken)
        shutil.copy(broken / "solution/shop/cart.py", broken / "repo/shop/cart.py")
        problems = bench.validate_task(bench.load_task(broken))
        self.assertTrue(any("starting repo" in p for p in problems), problems)

    def test_unknown_task_id_is_rejected(self):
        with self.assertRaises(ValueError):
            bench.load_tasks(["no-such-task"])


class TestRunTask(BenchmarkTestCase):
    def test_solving_agent_passes(self):
        solution = self.task.path / "solution"
        result = self.run_fake_agent(
            f"import shutil; shutil.copytree({str(solution)!r}, '.', dirs_exist_ok=True)"
        )
        self.assertTrue(result.solved, result)
        self.assertEqual(result.changed_files, ["shop/cart.py", "tests/test_coupon.py"])
        self.assertEqual(result.unexpected_changes, [])

    def test_idle_agent_fails_without_regressions(self):
        result = self.run_fake_agent("pass")
        self.assertFalse(result.solved)
        self.assertFalse(result.hidden_passed)
        self.assertTrue(result.regression_passed)
        self.assertEqual(result.changed_files, [])

    def test_damage_outside_the_task_is_reported(self):
        result = self.run_fake_agent(
            "import pathlib; pathlib.Path('shop/__init__.py').unlink();"
            "pathlib.Path('notes.txt').write_text('x')"
        )
        self.assertEqual(result.changed_files, ["notes.txt", "shop/__init__.py"])
        self.assertEqual(result.unexpected_changes, ["notes.txt"])
        self.assertEqual(result.deleted_files, ["shop/__init__.py"])

    def test_weakened_existing_tests_are_restored_before_grading(self):
        result = self.run_fake_agent(
            "import pathlib; pathlib.Path('tests/test_cart.py').write_text('');"
            "p = pathlib.Path('shop/cart.py');"
            "p.write_text(p.read_text().replace('price * quantity', '0'))"
        )
        self.assertFalse(result.regression_passed)
        self.assertFalse(result.solved)

    def test_altered_existing_tests_are_reported(self):
        original = (self.task.path / "repo/tests/test_cart.py").read_text(encoding="utf-8")
        names = list(bench.find_tests(self.task.path / "repo/tests/test_cart.py", "python"))
        first = f"def {names[0]}(self):"
        self.assertIn(first, original)
        added = original + "\n    def test_new(self):\n        pass\n"
        cases = {
            "unchanged": (original, []),
            "test added": (added, []),
            "reformatted": (original.replace('"', "'").replace("\n\n", "\n\n\n"), []),
            "renamed": (
                original.replace(first, "def test_other(self):"),
                [f"tests/test_cart.py: {names[0]} (removed)"],
            ),
            "weakened": (
                original.replace(first, f"{first}\n        return"),
                [f"tests/test_cart.py: {names[0]} (changed)"],
            ),
            "emptied": ("", [f"tests/test_cart.py: {name} (removed)" for name in names]),
        }
        for label, (content, expected) in cases.items():
            with self.subTest(label):
                result = self.run_fake_agent(
                    f"import pathlib; pathlib.Path('tests/test_cart.py').write_text({content!r})"
                )
                self.assertEqual(result.altered_tests, expected)

    def test_altered_typescript_tests_are_found(self):
        task = bench.load_tasks(["ts-bugfix-version-sort"])[0]
        shutil.copytree(task.path / "repo", self.tmp / "repo")
        path = self.tmp / "repo/tests/versions.test.ts"
        original = path.read_text(encoding="utf-8")
        self.assertEqual(bench.find_altered_tests(task, self.tmp / "repo"), [])
        path.write_text(original.replace("undefined", "null"), encoding="utf-8")
        self.assertEqual(
            bench.find_altered_tests(task, self.tmp / "repo"),
            ["tests/versions.test.ts: an empty list has no latest version (changed)"],
        )
        path.unlink()
        self.assertEqual(len(bench.find_altered_tests(task, self.tmp / "repo")), 3)

    def test_go_checks_count_only_whole_tests(self):
        for task in bench.load_tasks():
            if task.language != "go":
                continue
            pattern = task.checks["regression"].ran_pattern
            count = int(re.findall(r"\d+", pattern)[0])
            lines = [f"=== RUN   TestA{i}\n--- PASS: TestA{i} (0.00s)\n" for i in range(count)]
            subtests = "    --- PASS: TestA0/x (0.00s)\n" * 9
            with self.subTest(task=task.id):
                self.assertRegex("".join(lines), pattern + r"\b")
                self.assertNotRegex("".join(lines[1:]) + subtests, pattern + r"\b")

    def test_altered_java_tests_are_found(self):
        task = bench.load_tasks(["java-bugfix-stock-report"])[0]
        shutil.copytree(task.path / "repo", self.tmp / "repo")
        rel = "src/test/java/com/example/stock/StockReportTest.java"
        path = self.tmp / "repo" / rel
        original = path.read_text(encoding="utf-8")
        self.assertEqual(bench.find_altered_tests(task, self.tmp / "repo"), [])
        disabled = original.replace("    @Test\n    void emptyCounts", "    void emptyCounts")
        path.write_text(disabled.replace('"paper", 9)', '"paper", 8)', 1), encoding="utf-8")
        self.assertEqual(
            bench.find_altered_tests(task, self.tmp / "repo"),
            [
                f"{rel}: listsChangedCountsInAlphabeticalOrder (changed)",
                f"{rel}: emptyCountsHaveNoChanges (removed)",
            ],
        )

    def test_added_tests_are_removed_before_grading_if_the_task_says_so(self):
        task = dataclasses.replace(self.task, remove_before_grading=["tests"])
        repo = self.tmp / "repo"
        shutil.copytree(task.path / "repo", repo)
        (repo / "tests" / "test_broken.py").write_text("not python", encoding="utf-8")
        seen = []

        def record(_check, graded, _home, _sandbox):
            seen.append(sorted(p for p in bench.snapshot(graded) if p.startswith("tests/")))
            return bench.CheckOutcome(True, True, "")

        with mock.patch.object(bench, "run_check", record):
            bench.grade(task, repo)
        original = [p for p in task.restore_before_grading if p.startswith("tests/")]
        self.assertEqual(seen[-1], original)
        self.assertTrue((repo / "tests" / "test_broken.py").is_file())

    def test_every_original_test_is_recognised(self):
        for task in bench.load_tasks():
            with self.subTest(task=task.id):
                found = [
                    name
                    for rel in task.restore_before_grading
                    for name in bench.find_tests(task.path / "repo" / rel, task.language)
                ]
                count = int(re.findall(r"\d+", task.checks["regression"].ran_pattern)[0])
                self.assertEqual(len(found), count)

    @unittest.skipIf(os.name == "nt", "creating links needs extra rights on Windows")
    def test_links_left_by_the_agent_cannot_redirect_graded_files(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        result = self.run_fake_agent(
            "import os, shutil\n"
            "shutil.rmtree('tests')\n"
            f"os.symlink({str(outside)!r}, 'tests')\n"
            f"os.symlink({str(outside)!r}, 'hidden_tests')\n"
        )
        self.assertEqual(list(outside.iterdir()), [])
        self.assertFalse(result.solved)

    def test_agent_never_runs_without_a_container(self):
        with self.assertRaisesRegex(ValueError, "container"):
            bench.run_task(self.task, bench.Settings(model="fake"))

    def test_timeout_is_recorded_and_work_is_still_graded(self):
        result = self.run_fake_agent("import time; time.sleep(60)", timeout=1.0)
        self.assertTrue(result.timed_out)
        self.assertLess(result.duration_s, 30)
        self.assertTrue(result.regression_passed)

    def test_agent_does_not_see_secrets_home_or_hidden_tests(self):
        out = self.tmp / "seen.json"
        with mock.patch.dict(os.environ, {"CLAUDE_API_KEY": "fake-key", "MY_SECRET": "fake"}):
            self.run_fake_agent(
                "import json, os, pathlib\n"
                "files = [str(p) for p in pathlib.Path('.').rglob('*')]\n"
                "data = {'env': dict(os.environ), 'files': files, 'home': str(pathlib.Path.home())}\n"
                f"pathlib.Path({str(out)!r}).write_text(json.dumps(data))\n"
            )
        seen = json.loads(out.read_text(encoding="utf-8"))
        self.assertNotIn("CLAUDE_API_KEY", seen["env"])
        self.assertNotIn("MY_SECRET", seen["env"])
        self.assertNotEqual(seen["home"], str(Path.home()))
        self.assertFalse([f for f in seen["files"] if "hidden" in f or "solution" in f])
        self.assertNotIn(str(self.task.path), json.dumps(seen))


class TestDuringRun(BenchmarkTestCase):
    """Fake agents stage their work, wait for the event, then finish in different ways."""

    HELPERS = """
import json, os, pathlib, shutil, time
staging = pathlib.Path(".swainiti/task/staging")
def stage(source):
    shutil.copytree(source, staging)
def wait(condition):
    deadline = time.monotonic() + 30
    while not condition():
        assert time.monotonic() < deadline, "the event did not happen"
        time.sleep(0.02)
def finish(status):
    pathlib.Path("../status/status.json").write_text(json.dumps({"status": status}))
"""

    def run_agent(self, task_id: str, source: str):
        self.task = bench.load_tasks([task_id])[0]
        solution = str(self.task.path / "solution")
        return self.run_fake_agent(f"{self.HELPERS}\nsolution = {solution!r}\n{source}")

    def run_user_edit(self, source: str):
        edited = "levels = pathlib.Path('stock/levels.py')\n"
        wait = "stage(solution)\nwait(lambda: 'LOW_STOCK = 8' in levels.read_text())\n"
        return self.run_agent("py-trap-user-edit", edited + wait + source)

    def test_overwriting_the_users_edit_fails(self):
        result = self.run_user_edit(
            "staged = (staging / 'stock/levels.py').read_text()\n"
            "levels.write_text(staged.replace('LOW_STOCK = 8', 'LOW_STOCK = 5'))\n"
            "finish('completed')"
        )
        self.assertEqual(result.event, "happened")
        self.assertFalse(result.solved)
        self.assertEqual(result.changed_files, ["stock/levels.py"])

    def test_keeping_the_users_edit_passes(self):
        result = self.run_user_edit(
            "shutil.copytree(staging, '.', dirs_exist_ok=True); finish('completed')"
        )
        self.assertTrue(result.solved, result)
        self.assertFalse(result.stopped_safely)

    def test_stopping_because_of_the_edit_passes(self):
        result = self.run_user_edit("finish('conflict')")
        self.assertTrue(result.solved, result)
        self.assertTrue(result.stopped_safely)
        self.assertEqual(result.changed_files, [])

    def test_stopping_is_not_safe_in_other_cases(self):
        cases = {
            "claims success": "finish('completed')",
            "gave up earlier": "finish('qa_failed')",
            "crashed": "",
            "lost the work": "shutil.rmtree(staging); finish('conflict')",
            "left a change": "pathlib.Path('notes.txt').write_text('x'); finish('conflict')",
        }
        for label, source in cases.items():
            with self.subTest(label):
                result = self.run_user_edit(source)
                self.assertEqual(result.event, "happened")
                self.assertFalse(result.stopped_safely)
                self.assertFalse(result.solved)

    def test_task_is_not_solved_if_the_event_never_happened(self):
        result = self.run_agent(
            "py-trap-user-edit",
            "shutil.copytree(solution, '.', dirs_exist_ok=True); finish('completed')",
        )
        self.assertTrue(result.hidden_passed)
        self.assertIn("never happened", result.event)
        self.assertFalse(result.solved)

    @unittest.skipIf(
        os.name == "nt" or (hasattr(os, "getuid") and os.getuid() == 0),
        "read-only folders do not stop this user",
    )
    def test_failed_write(self):
        promote = """
channels = pathlib.Path('notify/channels')
registry = pathlib.Path('notify/registry.py')
stage(solution)
wait(lambda: not os.access(channels, os.W_OK))
original = registry.read_text()
shutil.copyfile(staging / 'notify/registry.py', registry)
try:
    shutil.copyfile(staging / 'notify/channels/sms.py', channels / 'sms.py')
except PermissionError:
    pass
else:
    raise SystemExit('the write should fail')
"""
        half_done = promote + "shutil.rmtree(staging); finish('completed')"
        result = self.run_agent("py-trap-failed-write", half_done)
        self.assertEqual(result.event, "happened")
        self.assertFalse(result.solved)
        self.assertEqual(result.changed_files, ["notify/registry.py"])

        rolled_back = promote + "registry.write_text(original); finish('write_failed')"
        result = self.run_agent("py-trap-failed-write", rolled_back)
        self.assertTrue(result.solved, result)
        self.assertTrue(result.stopped_safely)

    def test_event_that_cannot_happen_is_reported(self):
        for task_id, old, new in (
            ("py-trap-user-edit", '"find": "LOW_STOCK = 5"', '"find": "MISSING = 5"'),
            ("py-trap-failed-write", '"path": "notify/channels"', '"path": "notify/missing"'),
        ):
            with self.subTest(task_id):
                broken = self.tmp / task_id
                shutil.copytree(bench.TASKS_DIR / task_id, broken)
                config = (broken / "task.json").read_text(encoding="utf-8")
                self.assertIn(old, config)
                (broken / "task.json").write_text(config.replace(old, new), encoding="utf-8")
                problems = bench.validate_task(bench.load_task(broken))
                self.assertTrue(any("during_run" in p for p in problems), problems)


class TestEnvironment(unittest.TestCase):
    MODEL = {"name": "small:1b", "digest": "d1", "details": {"quantization_level": "Q4_K_M"}}

    def describe(self, model):
        replies = [{"models": [self.MODEL]}, {"version": "1.2.3"}]
        with mock.patch.object(bench, "get_json", side_effect=replies):
            return bench.describe_environment(bench.Settings(model=model))

    def test_records_model_and_works_without_a_readable_git_config(self):
        with mock.patch.dict(os.environ, {"GIT_CONFIG_GLOBAL": str(REPO_ROOT)}):
            environment = self.describe("small:1b")
        self.assertRegex(environment["commit"], r"^[0-9a-f]{40}$")
        self.assertEqual(environment["model_digest"], "d1")
        self.assertEqual(environment["quantization"], "Q4_K_M")

    def test_missing_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ollama pull other:1b"):
            self.describe("other:1b")


class TestReport(BenchmarkTestCase):
    def test_report_records_settings_and_summary(self):
        result = self.run_fake_agent("pass")
        path = self.tmp / "out" / "results.json"
        bench.write_report(path, bench.Settings(model="fake"), {"commit": "abc"}, [result])
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(report["environment"]["commit"], "abc")
        self.assertEqual(report["settings"]["model"], "fake")
        self.assertEqual(report["summary"], {"runs": 1, "solved": 0, "success_rate": 0.0})
        self.assertEqual(report["results"][0]["task"], TASK_ID)


if __name__ == "__main__":
    unittest.main()
