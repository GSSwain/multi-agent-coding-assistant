"""Unit tests for Python QA pyproject.toml stdlib validation and isolated uv dependency provisioning."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maca import maca_config as config
from maca.tech_skills import render_skill_instructions
from maca.test_runner import (
    _extract_pyproject_dependencies,
    _find_stdlib_deps_in_pyproject,
    _run_language_build_gate,
    resolve_test_command,
)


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


if __name__ == "__main__":
    unittest.main()
