"""Unit tests for package metadata, maca --version, and wheel verification helpers."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import tomllib
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest import mock

import maca
from maca import main as maca_main
from maca import version as maca_version

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFY_SCRIPT_PATH = REPO_ROOT / "local" / "scripts" / "verify_wheel_install.py"


def _load_verify_wheel_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_wheel_install", VERIFY_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_wheel_install = _load_verify_wheel_module()


class TestPyprojectMetadata(unittest.TestCase):
    def test_pyproject_metadata_fields(self) -> None:
        pyproject_path = REPO_ROOT / "pyproject.toml"
        with pyproject_path.open("rb") as fh:
            data = tomllib.load(fh)

        project = data["project"]
        self.assertEqual(project["name"], "maca-ai")
        self.assertEqual(project["version"], "1.0.0a0")

        desc = project["description"]
        for expected_token in ("Gemma", "Qwen", "Phi-4", "Ollama", "Gemini", "Claude"):
            self.assertIn(expected_token, desc)

        self.assertTrue(project.get("authors"))
        self.assertTrue(project.get("keywords"))
        self.assertTrue(project.get("classifiers"))
        self.assertIn("Programming Language :: Python :: 3.11", project["classifiers"])
        self.assertIn("License :: OSI Approved :: MIT License", project["classifiers"])

        urls = project.get("urls", {})
        repo_url = "https://github.com/GSSwain/multi-agent-coding-assistant"
        self.assertEqual(urls.get("Homepage"), repo_url)
        self.assertEqual(urls.get("Repository"), repo_url)
        self.assertEqual(urls.get("Issues"), f"{repo_url}/issues")
        self.assertIn("CHANGELOG.md", urls.get("Changelog", ""))

        tasks = data["tool"]["poe"]["tasks"]
        self.assertIn("wheel-test", tasks)
        self.assertIn("verify_wheel_install.py", tasks["wheel-test"]["cmd"])


class TestVersionHelperAndCli(unittest.TestCase):
    def test_get_maca_version_uses_importlib_metadata(self) -> None:
        with mock.patch("importlib.metadata.version", return_value="9.8.7a1") as mock_ver:
            self.assertEqual(maca_version.get_maca_version(), "9.8.7a1")
            mock_ver.assert_called_once_with("maca-ai")

    def test_get_maca_version_falls_back_to_pyproject_when_not_installed(self) -> None:
        with (
            mock.patch(
                "importlib.metadata.version",
                side_effect=importlib.metadata.PackageNotFoundError("maca-ai"),
            ),
            mock.patch.object(
                maca_version,
                "_read_version_from_pyproject",
                return_value="1.2.3a4",
            ),
        ):
            self.assertEqual(maca_version.get_maca_version(), "1.2.3a4")

    def test_get_maca_version_falls_back_to_constant_when_pyproject_unavailable(self) -> None:
        with (
            mock.patch(
                "importlib.metadata.version",
                side_effect=importlib.metadata.PackageNotFoundError("maca-ai"),
            ),
            mock.patch.object(maca_version, "_read_version_from_pyproject", return_value=None),
        ):
            self.assertEqual(maca_version.get_maca_version(), maca_version.FALLBACK_VERSION)

    def test_read_version_from_pyproject_real_file(self) -> None:
        parsed = maca_version._read_version_from_pyproject(REPO_ROOT / "pyproject.toml")
        self.assertEqual(parsed, "1.0.0a0")

    def test_package_exports_version(self) -> None:
        self.assertEqual(maca.PACKAGE_NAME, "maca-ai")
        self.assertEqual(maca.__version__, maca_version.get_maca_version())
        self.assertEqual(
            maca.format_version_string(),
            f"maca-ai {maca_version.get_maca_version()}",
        )

    def test_cli_version_flags_exit_zero_immediately(self) -> None:
        for flag in ("--version", "-V"):
            with self.subTest(flag=flag):
                buf = io.StringIO()
                with (
                    mock.patch.object(sys, "argv", ["maca", flag]),
                    mock.patch.object(
                        maca_main,
                        "_ensure_workspace_permission",
                        side_effect=AssertionError("Should not prompt for workspace permission"),
                    ),
                    redirect_stdout(buf),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        maca_main.main()
                self.assertEqual(ctx.exception.code, 0)
                output = buf.getvalue().strip()
                self.assertEqual(output, maca_version.format_version_string())

    def test_cli_version_subprocess_exits_zero_without_ollama(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.run(
            [sys.executable, "-m", "maca.main", "--version"],
            cwd=tempfile.gettempdir(),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("maca-ai", proc.stdout)
        self.assertIn("1.0.0a0", proc.stdout)


class TestWheelValidationHelpers(unittest.TestCase):
    def test_validate_wheel_entries_accepts_clean_wheel(self) -> None:
        entries = [
            "maca/__init__.py",
            "maca/main.py",
            "maca/version.py",
            "maca/security/__init__.py",
            "maca/agents/coder.py",
            "maca_ai-1.0.0a0.dist-info/METADATA",
            "maca_ai-1.0.0a0.dist-info/WHEEL",
            "maca_ai-1.0.0a0.dist-info/entry_points.txt",
            "maca_ai-1.0.0a0.dist-info/RECORD",
        ]
        self.assertEqual(verify_wheel_install.validate_wheel_entries(entries), [])

    def test_validate_wheel_entries_detects_missing_modules(self) -> None:
        entries = [
            "maca/__init__.py",
            "maca_ai-1.0.0a0.dist-info/METADATA",
            "maca_ai-1.0.0a0.dist-info/entry_points.txt",
        ]
        errors = verify_wheel_install.validate_wheel_entries(entries)
        self.assertTrue(any("maca/main.py" in e for e in errors))
        self.assertTrue(any("maca/version.py" in e for e in errors))
        self.assertTrue(any("maca/security/__init__.py" in e for e in errors))

    def test_validate_wheel_entries_rejects_leaked_files(self) -> None:
        entries = [
            "maca/__init__.py",
            "maca/main.py",
            "maca/version.py",
            "maca/security/__init__.py",
            "maca_ai-1.0.0a0.dist-info/METADATA",
            "maca_ai-1.0.0a0.dist-info/entry_points.txt",
            ".maca/tasks.json",
            "maca/.maca/secret.db",
            ".env",
            "maca/.env.local",
            "tests/test_agents.py",
            "skills/custom/SKILL.md",
        ]
        errors = verify_wheel_install.validate_wheel_entries(entries)
        joined = "\n".join(errors)
        self.assertIn(".maca/tasks.json", joined)
        self.assertIn("maca/.maca/secret.db", joined)
        self.assertIn(".env", joined)
        self.assertIn("maca/.env.local", joined)
        self.assertIn("tests/test_agents.py", joined)
        self.assertIn("skills/custom/SKILL.md", joined)

    def test_validate_wheel_archive_reads_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            whl = Path(tmp) / "maca_ai-1.0.0a0-py3-none-any.whl"
            with zipfile.ZipFile(whl, "w") as zf:
                zf.writestr("maca/__init__.py", "")
                zf.writestr("maca/main.py", "")
                zf.writestr("maca/version.py", "")
                zf.writestr("maca/security/__init__.py", "")
                zf.writestr("maca_ai-1.0.0a0.dist-info/METADATA", "Name: maca-ai\n")
                zf.writestr("maca_ai-1.0.0a0.dist-info/entry_points.txt", "[console_scripts]\n")
            self.assertEqual(verify_wheel_install.validate_wheel_archive(whl), [])

    def test_find_built_artifacts_requires_exact_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dist_dir = Path(tmp)
            with self.assertRaises(ValueError):
                verify_wheel_install.find_built_artifacts(dist_dir)

            whl = dist_dir / "maca_ai-1.0.0a0-py3-none-any.whl"
            sdist = dist_dir / "maca_ai-1.0.0a0.tar.gz"
            whl.write_bytes(b"")
            sdist.write_bytes(b"")
            found_whl, found_sdist = verify_wheel_install.find_built_artifacts(dist_dir)
            self.assertEqual(found_whl, whl)
            self.assertEqual(found_sdist, sdist)

            (dist_dir / "maca_ai-1.0.0a1-py3-none-any.whl").write_bytes(b"")
            with self.assertRaises(ValueError):
                verify_wheel_install.find_built_artifacts(dist_dir)

    def test_get_venv_executables_cross_os(self) -> None:
        venv = Path("/tmp/fake-venv")
        py_posix, maca_posix = verify_wheel_install.get_venv_executables(venv, is_windows=False)
        self.assertEqual(py_posix, venv / "bin" / "python")
        self.assertEqual(maca_posix, venv / "bin" / "maca")

        py_win, maca_win = verify_wheel_install.get_venv_executables(venv, is_windows=True)
        self.assertEqual(py_win, venv / "Scripts" / "python.exe")
        self.assertEqual(maca_win, venv / "Scripts" / "maca.exe")

    def test_build_clean_subprocess_env_strips_pythonpath_and_venv(self) -> None:
        cleaned = verify_wheel_install.build_clean_subprocess_env(
            {
                "PATH": "/usr/bin",
                "PYTHONPATH": "src",
                "VIRTUAL_ENV": "/some/venv",
                "UV_PROJECT_ENVIRONMENT": "/some/uv-venv",
                "PYTHONHOME": "/some/home",
            }
        )
        self.assertEqual(cleaned["PATH"], "/usr/bin")
        self.assertNotIn("PYTHONPATH", cleaned)
        self.assertNotIn("VIRTUAL_ENV", cleaned)
        self.assertNotIn("UV_PROJECT_ENVIRONMENT", cleaned)
        self.assertNotIn("PYTHONHOME", cleaned)
        self.assertEqual(cleaned["PYTHONUTF8"], "1")

    def test_verify_imported_module_location_enforces_isolated_site_packages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            repo_src = root / "repo" / "src"
            venv_dir = root / "venv"
            site_pkg_file = (
                venv_dir / "lib" / "python3.11" / "site-packages" / "maca" / "__init__.py"
            )
            repo_file = repo_src / "maca" / "__init__.py"
            site_pkg_file.parent.mkdir(parents=True)
            repo_file.parent.mkdir(parents=True)
            site_pkg_file.write_text("", encoding="utf-8")
            repo_file.write_text("", encoding="utf-8")

            resolved = verify_wheel_install.verify_imported_module_location(
                str(site_pkg_file),
                venv_dir=venv_dir,
                repo_src_dir=repo_src,
            )
            self.assertEqual(resolved, site_pkg_file.resolve())

            with self.assertRaises(RuntimeError):
                verify_wheel_install.verify_imported_module_location(
                    str(repo_file),
                    venv_dir=venv_dir,
                    repo_src_dir=repo_src,
                )


if __name__ == "__main__":
    unittest.main()
