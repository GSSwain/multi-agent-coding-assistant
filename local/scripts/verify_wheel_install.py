#!/usr/bin/env python3
"""100% local wheel/sdist build & isolated clean-venv installation smoke test.

Builds both wheel (``.whl``) and sdist (``.tar.gz``) into a temporary directory outside
the repository checkout via ``uv build``, inspects the wheel archive to ensure expected
``swainiti/`` modules are packaged without leaking local/repo-only artifacts (``.swainiti/``,
``.env``, ``tests/``, ``skills/``), installs ONLY the built wheel into a fresh isolated
virtual environment outside the repository, and smoke-tests ``swainiti --version``,
``swainiti -V``, ``swainiti --help``, and ``import swainiti, swainiti.security`` from a clean working
directory outside the repository.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

REQUIRED_WHEEL_MODULES: Tuple[str, ...] = (
    "swainiti/__init__.py",
    "swainiti/main.py",
    "swainiti/version.py",
    "swainiti/security/__init__.py",
)

FORBIDDEN_WHEEL_PREFIXES: Tuple[str, ...] = (
    ".swainiti/",
    "tests/",
    "skills/",
    ".github/",
    "local/",
    "eval/",
)


def get_repo_root() -> Path:
    """Return the repository root directory containing ``pyproject.toml``."""
    return Path(__file__).resolve().parents[2]


def read_expected_project_metadata(repo_root: Path) -> Tuple[str, str]:
    """Read ``(name, version)`` from ``repo_root/pyproject.toml``."""
    pyproject_path = repo_root / "pyproject.toml"
    with pyproject_path.open("rb") as fh:
        data = tomllib.load(fh)
    project = data.get("project", {})
    name = str(project.get("name", "")).strip()
    version = str(project.get("version", "")).strip()
    if not name or not version:
        raise ValueError(f"Missing [project].name or [project].version in {pyproject_path}")
    return name, version


def find_built_artifacts(dist_dir: Path) -> Tuple[Path, Path]:
    """Verify exactly one ``.whl`` and one ``.tar.gz`` exist in ``dist_dir``."""
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))

    if len(wheels) != 1:
        raise ValueError(
            f"Expected exactly 1 wheel (.whl) in {dist_dir}, found {len(wheels)}: "
            f"{[w.name for w in wheels]}"
        )
    if len(sdists) != 1:
        raise ValueError(
            f"Expected exactly 1 sdist (.tar.gz) in {dist_dir}, found {len(sdists)}: "
            f"{[s.name for s in sdists]}"
        )
    return wheels[0], sdists[0]


def validate_wheel_entries(entries: Sequence[str]) -> List[str]:
    """Validate wheel archive member paths and return a list of violation messages."""
    normalized = [entry.replace("\\", "/").lstrip("/") for entry in entries]
    entry_set = set(normalized)
    errors: List[str] = []

    for required in REQUIRED_WHEEL_MODULES:
        if required not in entry_set:
            errors.append(f"Missing required packaged module in wheel: {required}")

    has_metadata = any(
        e.endswith(".dist-info/METADATA") and e.startswith("swainiti-") for e in normalized
    )
    if not has_metadata:
        errors.append("Missing swainiti-*.dist-info/METADATA in wheel")

    has_entry_points = any(
        e.endswith(".dist-info/entry_points.txt") and e.startswith("swainiti-") for e in normalized
    )
    if not has_entry_points:
        errors.append("Missing swainiti-*.dist-info/entry_points.txt in wheel")

    for entry in normalized:
        lower = entry.lower()
        parts = [p for p in lower.split("/") if p]
        basename = parts[-1] if parts else ""

        for forbidden_prefix in FORBIDDEN_WHEEL_PREFIXES:
            if lower.startswith(forbidden_prefix):
                errors.append(f"Forbidden path leaked into wheel ({forbidden_prefix}): {entry}")
                break

        if ".swainiti" in parts and not lower.startswith(".swainiti/"):
            errors.append(f"Forbidden .swainiti directory leaked into wheel: {entry}")

        if basename == ".env" or basename.startswith(".env."):
            errors.append(f"Forbidden environment file leaked into wheel: {entry}")

    return errors


def validate_wheel_archive(wheel_path: Path) -> List[str]:
    """Inspect a built ``.whl`` zip archive and return any validation errors."""
    with zipfile.ZipFile(wheel_path, "r") as zf:
        return validate_wheel_entries(zf.namelist())


def validate_sdist_archive(sdist_path: Path) -> List[str]:
    """Verify the built ``.tar.gz`` sdist archive is readable and contains ``pyproject.toml``."""
    errors: List[str] = []
    with tarfile.open(sdist_path, "r:gz") as tf:
        names = [m.name.replace("\\", "/") for m in tf.getmembers()]
    if not any(name.endswith("/pyproject.toml") or name == "pyproject.toml" for name in names):
        errors.append(f"sdist archive {sdist_path.name} is missing pyproject.toml")
    return errors


def get_venv_executables(
    venv_dir: Path,
    *,
    is_windows: Optional[bool] = None,
) -> Tuple[Path, Path]:
    """Return ``(python_exe, swainiti_exe)`` paths for a virtual environment across OSes."""
    win = (os.name == "nt") if is_windows is None else is_windows
    if win:
        scripts_dir = venv_dir / "Scripts"
        return scripts_dir / "python.exe", scripts_dir / "swainiti.exe"
    bin_dir = venv_dir / "bin"
    return bin_dir / "python", bin_dir / "swainiti"


def build_clean_subprocess_env(base_env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Return a clean environment stripped of repo/project Python path overrides."""
    env = dict(os.environ if base_env is None else base_env)
    for key in (
        "PYTHONPATH",
        "VIRTUAL_ENV",
        "UV_PROJECT_ENVIRONMENT",
        "PYTHONHOME",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _is_subpath(path: Path, parent: Path) -> bool:
    """Return True if ``path`` is located inside ``parent`` (case-safe on Windows)."""
    norm_path = Path(os.path.normcase(str(path.resolve())))
    norm_parent = Path(os.path.normcase(str(parent.resolve())))
    return norm_path == norm_parent or norm_path.is_relative_to(norm_parent)


def verify_imported_module_location(
    imported_file: str,
    venv_dir: Path,
    repo_src_dir: Path,
) -> Path:
    """Assert that ``swainiti.__file__`` resolves inside the isolated venv site-packages."""
    cleaned = imported_file.strip()
    if not cleaned:
        raise RuntimeError("Isolated import check produced an empty swainiti.__file__ path.")

    imported_path = Path(cleaned).resolve()
    if _is_subpath(imported_path, repo_src_dir):
        raise RuntimeError(
            f"swainiti imported from repository source ({imported_path}) instead of installed wheel!"
        )
    if not _is_subpath(imported_path, venv_dir):
        raise RuntimeError(
            f"swainiti imported from outside isolated venv ({imported_path}); expected inside {venv_dir}"
        )
    if "site-packages" not in [part.lower() for part in imported_path.parts]:
        raise RuntimeError(f"Expected swainiti.__file__ inside site-packages, got: {imported_path}")
    return imported_path


def _run_checked(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: Optional[Mapping[str, str]] = None,
    step_name: str,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=dict(env) if env is not None else None,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{step_name} failed with exit code {proc.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    return proc


def verify_wheel_install(repo_root: Optional[Path] = None, keep_temp: bool = False) -> None:
    """Execute the full local wheel/sdist build and clean-venv install smoke test."""
    root = (repo_root or get_repo_root()).resolve()
    repo_src_dir = (root / "src").resolve()
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError(
            "`uv` executable not found on PATH. Install uv before running wheel-test."
        )

    pkg_name, expected_version = read_expected_project_metadata(root)
    expected_banner = f"{pkg_name} {expected_version}"

    temp_root = Path(tempfile.mkdtemp(prefix="swainiti-wheel-test-")).resolve()
    try:
        if _is_subpath(temp_root, root):
            raise RuntimeError(
                f"Temporary test directory {temp_root} must be outside repository root {root}"
            )

        dist_dir = temp_root / "dist"
        venv_dir = temp_root / "venv"
        work_dir = temp_root / "workdir"
        dist_dir.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        print(f"[1/6] Building wheel and sdist into temp dir: {dist_dir}")
        _run_checked(
            [uv_bin, "build", "--out-dir", str(dist_dir)],
            cwd=root,
            step_name="uv build",
        )

        wheel_path, sdist_path = find_built_artifacts(dist_dir)
        print(f"      Built wheel: {wheel_path.name}")
        print(f"      Built sdist: {sdist_path.name}")

        print("[2/6] Inspecting wheel and sdist archive contents...")
        wheel_errors = validate_wheel_archive(wheel_path)
        sdist_errors = validate_sdist_archive(sdist_path)
        all_errors = wheel_errors + sdist_errors
        if all_errors:
            formatted = "\n  - ".join(all_errors)
            raise RuntimeError(f"Package content validation failed:\n  - {formatted}")
        print(
            "      Archive inspection passed (required swainiti/ modules present, no forbidden leaks)."
        )

        print(f"[3/6] Creating isolated virtual environment outside repo: {venv_dir}")
        _run_checked(
            [uv_bin, "venv", "--python", sys.executable, str(venv_dir)],
            cwd=work_dir,
            env=build_clean_subprocess_env(),
            step_name="uv venv",
        )
        venv_python, swainiti_bin = get_venv_executables(venv_dir)
        if not venv_python.exists():
            raise RuntimeError(f"Expected venv Python executable not found: {venv_python}")

        print(f"[4/6] Installing ONLY built wheel into isolated venv: {wheel_path.name}")
        _run_checked(
            [uv_bin, "pip", "install", "--python", str(venv_python), str(wheel_path)],
            cwd=work_dir,
            env=build_clean_subprocess_env(),
            step_name="uv pip install wheel",
        )
        if not swainiti_bin.exists():
            raise RuntimeError(f"Expected installed CLI entry point not found: {swainiti_bin}")

        clean_env = build_clean_subprocess_env()

        print("[5/6] Smoke-testing installed CLI from clean external working directory...")
        ver_proc = _run_checked(
            [str(swainiti_bin), "--version"],
            cwd=work_dir,
            env=clean_env,
            step_name="swainiti --version",
        )
        ver_out = ver_proc.stdout.strip()
        if expected_banner not in ver_out:
            raise RuntimeError(
                f"Unexpected `swainiti --version` output: expected '{expected_banner}', got '{ver_out}'"
            )
        print(f"      swainiti --version -> {ver_out}")

        short_ver_proc = _run_checked(
            [str(swainiti_bin), "-V"],
            cwd=work_dir,
            env=clean_env,
            step_name="swainiti -V",
        )
        if short_ver_proc.stdout.strip() != ver_out:
            raise RuntimeError(
                f"`swainiti -V` output '{short_ver_proc.stdout.strip()}' did not match "
                f"`swainiti --version` output '{ver_out}'"
            )

        help_proc = _run_checked(
            [str(swainiti_bin), "--help"],
            cwd=work_dir,
            env=clean_env,
            step_name="swainiti --help",
        )
        help_out = help_proc.stdout
        for required_flag in ("--version", "--model", "--resume"):
            if required_flag not in help_out:
                raise RuntimeError(
                    f"`swainiti --help` output missing expected flag '{required_flag}'.\n{help_out}"
                )
        print("      swainiti --help    -> OK (--version, --model, --resume present)")

        print("[6/6] Verifying installed package import path is inside isolated site-packages...")
        imp_proc = _run_checked(
            [
                str(venv_python),
                "-c",
                "import swainiti, swainiti.security; print(swainiti.__file__)",
            ],
            cwd=work_dir,
            env=clean_env,
            step_name="isolated python import swainiti",
        )
        imported_path = verify_imported_module_location(
            imp_proc.stdout,
            venv_dir=venv_dir,
            repo_src_dir=repo_src_dir,
        )
        print(f"      swainiti.__file__  -> {imported_path}")
        print(f"SUCCESS: Local wheel build & isolated venv smoke test passed ({expected_banner}).")
    finally:
        if keep_temp:
            print(f"Keeping temporary directory as requested: {temp_root}")
        else:
            shutil.rmtree(temp_root, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Swainiti wheel/sdist locally and smoke-test install in an isolated venv."
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep the temporary build/venv directory after completion for debugging.",
    )
    args = parser.parse_args(argv)
    verify_wheel_install(keep_temp=args.keep_temp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
