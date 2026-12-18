"""Unit tests for Python QA pyproject.toml stdlib validation and isolated uv dependency provisioning."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maca import maca_config as config
from maca.tech_skills import render_skill_instructions
from maca.test_runner import (
    _execute_test_command_with_retries,
    _extract_pyproject_dependencies,
    _find_stdlib_deps_in_pyproject,
    _find_uv_executable,
    _retry_zero_discovered_python_tests,
    _run_language_build_gate,
    _TestExecutionOutcome,
    resolve_test_command,
)
from maca.workspace import WorkspaceManager


class TestPythonUvQaProvisioning(unittest.TestCase):
    def setUp(self):
        self.old_mock = config.MOCK_GEMMA_FALLBACK
        config.MOCK_GEMMA_FALLBACK = False

    def tearDown(self):
        config.MOCK_GEMMA_FALLBACK = self.old_mock

    def test_extracts_dependencies_across_pyproject_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                """
[project]
name = "demo"
version = "0.1.0"
dependencies = ["fastapi>=0.100.0", "sqlalchemy>=2.0.0"]

[project.optional-dependencies]
dev = ["pytest>=7.0.0", "httpx>=0.24.0"]

[dependency-groups]
test = ["alembic>=1.11.0"]

[tool.uv]
dev-dependencies = ["pytest>=7.0.0"]
""",
                encoding="utf-8",
            )
            deps = _extract_pyproject_dependencies(root)
        self.assertIn("fastapi>=0.100.0", deps)
        self.assertIn("sqlalchemy>=2.0.0", deps)
        self.assertIn("pytest>=7.0.0", deps)
        self.assertIn("httpx>=0.24.0", deps)
        self.assertIn("alembic>=1.11.0", deps)

    def test_build_gate_rejects_stdlib_modules_in_pyproject_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                """
[project]
name = "demo"
version = "0.1.0"
dependencies = ["fastapi>=0.100.0", "sqlite3", "asyncio>=1.0"]
""",
                encoding="utf-8",
            )
            stdlib_hits = _find_stdlib_deps_in_pyproject(["fastapi>=0.100.0", "sqlite3", "asyncio"])
            self.assertEqual(stdlib_hits, ["sqlite3", "asyncio"])

            _, failure = _run_language_build_gate(root, "py_compile", 30.0, 0.0)
            self.assertIsNotNone(failure)
            assert failure is not None
            self.assertFalse(failure.built)
            self.assertIn("sqlite3", failure.summary)

    def test_resolve_test_command_wraps_with_uv_only_when_third_party_deps_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text("x = 1\n", encoding="utf-8")
            (root / "pyproject.toml").write_text(
                """
[project]
name = "demo"
version = "0.1.0"
dependencies = ["nonexistent_maca_pkg_xyz>=1.0.0"]

[project.optional-dependencies]
dev = ["pytest>=7.0.0"]
""",
                encoding="utf-8",
            )
            with mock.patch("maca.test_runner.shutil.which", return_value="/usr/local/bin/uv"):
                cmd = resolve_test_command(root)
            self.assertIsNotNone(cmd)
            assert cmd is not None
            self.assertEqual(cmd[:3], ["uv", "run", "--no-project"])
            self.assertIn("--with", cmd)
            self.assertIn("nonexistent_maca_pkg_xyz>=1.0.0", cmd)
            self.assertIn("pytest", cmd)

            # In mock mode, stays on sys.executable without invoking uv network resolution
            config.MOCK_GEMMA_FALLBACK = True
            with mock.patch("maca.test_runner.shutil.which", return_value="/usr/local/bin/uv"):
                cmd_mock = resolve_test_command(root)
            assert cmd_mock is not None
            self.assertNotEqual(cmd_mock[0], "uv")

    def test_python_skill_warns_against_stdlib_packages_in_pyproject(self):
        inst = render_skill_instructions("coder", tech_context={"language": "Python"})
        self.assertIn("sqlite3", inst)
        self.assertIn("pyproject.toml", inst)

    def test_resolve_test_command_selects_uv_pytest_when_pytest_not_on_path(self):
        """Even if `pytest` is absent from PATH, a pytest project with `uv` must choose uv-wrapped pytest."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "app").mkdir(parents=True)
            (root / "tests").mkdir(parents=True)
            (root / "src" / "app" / "main.py").write_text("x = 1\n", encoding="utf-8")
            (root / "tests" / "conftest.py").write_text("", encoding="utf-8")
            (root / "pyproject.toml").write_text(
                """
[project]
name = "demo"
version = "0.1.0"
dependencies = ["nonexistent_maca_pkg_xyz>=1.0.0"]

[project.optional-dependencies]
dev = ["pytest>=7.0.0"]
""",
                encoding="utf-8",
            )

            def fake_which(name: str):
                return "/Users/test/.local/bin/uv" if name == "uv" else None

            with mock.patch("maca.test_runner.shutil.which", side_effect=fake_which):
                cmd = resolve_test_command(root)
            self.assertIsNotNone(cmd)
            assert cmd is not None
            self.assertEqual(cmd[:3], ["uv", "run", "--no-project"])
            self.assertIn("pytest", cmd)
            self.assertNotIn("unittest", cmd)

    def test_find_uv_executable_falls_back_to_user_local_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            uv_name = "uv.exe" if os.name == "nt" else "uv"
            local_uv = fake_home / ".local" / "bin" / uv_name
            local_uv.parent.mkdir(parents=True)
            local_uv.write_text("#!/bin/sh\n", encoding="utf-8")
            local_uv.chmod(0o755)
            with (
                mock.patch("maca.test_runner.shutil.which", return_value=None),
                mock.patch("maca.test_runner.Path.home", return_value=fake_home),
            ):
                resolved = _find_uv_executable()
            self.assertEqual(resolved, str(local_uv))

    def test_retry_zero_discovered_python_tests_prefers_uv_wrapped_pytest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir(parents=True)
            (root / "tests" / "conftest.py").write_text("", encoding="utf-8")
            (root / "tests" / "test_api.py").write_text(
                "def test_ok(): assert True\n", encoding="utf-8"
            )
            (root / "pyproject.toml").write_text(
                """
[project]
name = "demo"
version = "0.1.0"
dependencies = ["nonexistent_maca_pkg_xyz>=1.0.0"]
""",
                encoding="utf-8",
            )
            initial = _TestExecutionOutcome(
                test_cmd_str="uv run --no-project python -m unittest discover -s tests -v",
                rc=0,
                stdout="",
                stderr="Ran 0 tests in 0.000s",
                timed_out=False,
                tests_run=0,
                failures=0,
                errors=0,
                skipped=0,
            )
            seen_cmds: list[list[str]] = []

            def fake_run(cmd, *, cwd, timeout_seconds):
                seen_cmds.append(list(cmd))
                return 0, "1 passed in 0.10s", "", False

            with (
                mock.patch("maca.test_runner.shutil.which", return_value="/usr/local/bin/uv"),
                mock.patch("maca.test_runner._run_isolated_command", side_effect=fake_run),
            ):
                res = _retry_zero_discovered_python_tests(
                    root, ["tests/conftest.py", "tests/test_api.py"], 30.0, initial
                )
            self.assertEqual(res.tests_run, 1)
            self.assertEqual(len(seen_cmds), 1)
            self.assertEqual(seen_cmds[0][:3], ["uv", "run", "--no-project"])
            self.assertIn("pytest", seen_cmds[0])
            self.assertIn("nonexistent_maca_pkg_xyz>=1.0.0", seen_cmds[0])

    def test_exit4_pytest_fallback_wraps_with_uv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                """
[project]
name = "demo"
version = "0.1.0"
dependencies = ["nonexistent_maca_pkg_xyz>=1.0.0"]
""",
                encoding="utf-8",
            )
            seen_cmds: list[list[str]] = []

            def fake_run(cmd, *, cwd, timeout_seconds):
                seen_cmds.append(list(cmd))
                if len(seen_cmds) == 1:
                    return 4, "", "ERROR: unrecognized arguments: --bogus", False
                return 0, "2 passed in 0.05s", "", False

            with (
                mock.patch("maca.test_runner.shutil.which", return_value="/usr/local/bin/uv"),
                mock.patch("maca.test_runner._run_isolated_command", side_effect=fake_run),
            ):
                outcome, _ = _execute_test_command_with_retries(
                    root,
                    [
                        "uv",
                        "run",
                        "--no-project",
                        "--with",
                        "pytest",
                        "python",
                        "-m",
                        "pytest",
                        "--bogus",
                    ],
                    ["test_a.py"],
                    30.0,
                )
            self.assertEqual(outcome.tests_run, 2)
            self.assertEqual(len(seen_cmds), 2)
            self.assertEqual(seen_cmds[1][:3], ["uv", "run", "--no-project"])
            self.assertIn("nonexistent_maca_pkg_xyz>=1.0.0", seen_cmds[1])

    def test_python_skill_includes_sqlalchemy_staticpool_test_isolation_guidance(self):
        qa_gen = render_skill_instructions("qa_test_gen", tech_context={"language": "Python"})
        qa_diag = render_skill_instructions("qa_diagnose", tech_context={"language": "Python"})
        self.assertIn("StaticPool", qa_gen)
        self.assertIn("scope=", qa_gen)
        self.assertIn("StaticPool", qa_diag)

    def test_workspace_list_staging_files_skips_transient_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = WorkspaceManager(tmp)
            ws.flush_to_staging("demo-task", {"src/app.py": "x = 1\n", "tests/test_app.py": ""})
            staging_dir = Path(ws.get_staging_dir("demo-task"))
            (staging_dir / ".pytest_cache" / "v").mkdir(parents=True)
            (staging_dir / ".pytest_cache" / "v" / "nodeids").write_text("[]", encoding="utf-8")
            (staging_dir / "src" / "__pycache__").mkdir(parents=True)
            (staging_dir / "src" / "__pycache__" / "app.cpython-314.pyc").write_bytes(b"\x00\x01")
            (staging_dir / ".DS_Store").write_bytes(b"\x00")

            listed = ws.list_staging_files("demo-task")
            self.assertEqual(listed, ["src/app.py", "tests/test_app.py"])


if __name__ == "__main__":
    unittest.main()
