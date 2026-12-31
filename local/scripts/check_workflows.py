#!/usr/bin/env python3
"""Cross-platform shift-left validator for GitHub Actions workflows and repo scripts.

Checks:
1. All `.github/workflows/*.yml` and `*.yaml` files parse as valid YAML mappings.
2. Every workflow declares explicit least-privilege `permissions:` (at top-level or on
   every job) and forbids `permissions: write-all`.
3. No `pull_request_target` workflow checks out untrusted PR head code
   (`github.event.pull_request.head`).
4. Only official/first-party GitHub Actions (owners in `ALLOWED_OFFICIAL_ACTION_OWNERS`)
   or local `./` reusable workflows are referenced via `uses:`; unofficial third-party
   and `docker://` actions are forbidden.
5. `.github/ollama-version` exists and matches `^\\d+\\.\\d+\\.\\d+$`.
6. On POSIX (Linux/macOS), all `local/scripts/*.sh` scripts pass `bash -n`.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

OLLAMA_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
UNTRUSTED_PR_HEAD_RE = re.compile(r"github\.event\.pull_request\.head\b")
CHECKOUT_ACTION_RE = re.compile(r"^actions/checkout(?:@|$)", re.IGNORECASE)
RUN_CHECKOUT_RE = re.compile(r"\bgit\s+(?:checkout|fetch|switch|pull)\b", re.IGNORECASE)
VALID_PERMISSION_LEVELS = frozenset({"read", "write", "none"})
ALLOWED_OFFICIAL_ACTION_OWNERS = frozenset(
    {
        "actions",
        "docker",
        "github",
        "astral-sh",
        "pypa",
    }
)


def _validate_uses_value(uses: Any, location: str) -> list[str]:
    """Ensure `uses:` only references official/first-party actions or local `./` workflows."""
    if not isinstance(uses, str) or not uses.strip():
        return [f"{location}: invalid 'uses:' value {uses!r}"]

    ref = uses.strip()
    if ref.startswith("./"):
        return []
    if ref.lower().startswith("docker://"):
        return [
            f"{location}: forbidden third-party Docker action {ref!r}; "
            "use an official action or a repository script under local/scripts/"
        ]

    owner = ref.split("/", 1)[0].strip().lower()
    if "/" not in ref or owner not in ALLOWED_OFFICIAL_ACTION_OWNERS:
        allowed = ", ".join(sorted(ALLOWED_OFFICIAL_ACTION_OWNERS))
        return [
            f"{location}: unofficial third-party action {ref!r} is not allowed "
            f"(allowed owners: {allowed}, or local './' workflows); "
            "replace with an official action or a script under local/scripts/"
        ]
    return []


def _validate_permissions_value(value: Any, location: str) -> list[str]:
    """Validate a single workflow-level or job-level `permissions:` value."""
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "write-all":
            return [
                f"{location}: forbidden overly broad 'permissions: write-all'; "
                "declare explicit least-privilege scopes instead"
            ]
        if normalized == "read-all":
            return []
        return [
            f"{location}: invalid permissions value {value!r}; "
            "expected a scope mapping (e.g. {contents: read}) or 'read-all'"
        ]

    if isinstance(value, dict):
        errors: list[str] = []
        for scope, level in value.items():
            if not isinstance(scope, str) or not scope.strip():
                errors.append(f"{location}: invalid permissions scope key {scope!r}")
                continue
            if not isinstance(level, str) or level.strip().lower() not in VALID_PERMISSION_LEVELS:
                errors.append(
                    f"{location}: invalid permission level {level!r} for scope '{scope}'; "
                    "expected 'read', 'write', or 'none'"
                )
        return errors

    return [
        f"{location}: invalid permissions value {value!r}; "
        "expected a scope mapping (e.g. {contents: read}) or 'read-all'"
    ]


def _extract_triggers(data: dict[Any, Any]) -> Any:
    """Return the workflow `on:` trigger value, handling PyYAML's YAML 1.1 `True` key."""
    for key, value in data.items():
        if key == "on" or key is True:
            return value
    return None


def _has_pull_request_target_trigger(triggers: Any) -> bool:
    """Return True if the workflow triggers on `pull_request_target`."""
    if isinstance(triggers, str):
        return triggers.strip() == "pull_request_target"
    if isinstance(triggers, list):
        return any(
            isinstance(item, str) and item.strip() == "pull_request_target" for item in triggers
        )
    if isinstance(triggers, dict):
        return "pull_request_target" in triggers
    return False


def _iter_strings(obj: Any) -> list[str]:
    """Recursively collect string values from nested YAML structures."""
    found: list[str] = []
    if isinstance(obj, str):
        found.append(obj)
    elif isinstance(obj, dict):
        for val in obj.values():
            found.extend(_iter_strings(val))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_iter_strings(item))
    return found


def check_workflow_file(path: Path) -> list[str]:
    """Validate a single GitHub Actions workflow YAML file."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return [f"{path}: unable to read file: {exc}"]

    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        return [f"{path}: invalid YAML: {exc}"]

    if not isinstance(data, dict):
        return [f"{path}: workflow root must be a YAML mapping"]

    errors: list[str] = []
    jobs = data.get("jobs")

    # 1. Explicit least-privilege permissions check.
    if "permissions" in data:
        errors.extend(_validate_permissions_value(data["permissions"], str(path)))
        if isinstance(jobs, dict):
            for job_id, job_cfg in jobs.items():
                if isinstance(job_cfg, dict) and "permissions" in job_cfg:
                    errors.extend(
                        _validate_permissions_value(
                            job_cfg["permissions"], f"{path} (job '{job_id}')"
                        )
                    )
    else:
        if not isinstance(jobs, dict) or not jobs:
            errors.append(
                f"{path}: missing explicit 'permissions:' block (set at workflow or job level)"
            )
        else:
            for job_id, job_cfg in jobs.items():
                if not isinstance(job_cfg, dict) or "permissions" not in job_cfg:
                    errors.append(
                        f"{path} (job '{job_id}'): missing explicit 'permissions:' block "
                        "(set at workflow or job level)"
                    )
                else:
                    errors.extend(
                        _validate_permissions_value(
                            job_cfg["permissions"], f"{path} (job '{job_id}')"
                        )
                    )

    # 2. Official-only actions check (job-level and step-level `uses:`).
    if isinstance(jobs, dict):
        for job_id, job_cfg in jobs.items():
            if not isinstance(job_cfg, dict):
                continue
            if "uses" in job_cfg:
                errors.extend(_validate_uses_value(job_cfg["uses"], f"{path} (job '{job_id}')"))
            steps = job_cfg.get("steps")
            if not isinstance(steps, list):
                continue
            for idx, step in enumerate(steps, start=1):
                if not isinstance(step, dict) or "uses" not in step:
                    continue
                step_label = str(step.get("name") or f"step #{idx}")
                errors.extend(
                    _validate_uses_value(step["uses"], f"{path} (job '{job_id}', {step_label})")
                )

    # 3. Unsafe pull_request_target checkout check.
    triggers = _extract_triggers(data)
    if _has_pull_request_target_trigger(triggers) and isinstance(jobs, dict):
        for job_id, job_cfg in jobs.items():
            if not isinstance(job_cfg, dict):
                continue
            steps = job_cfg.get("steps")
            if not isinstance(steps, list):
                continue
            for idx, step in enumerate(steps, start=1):
                if not isinstance(step, dict):
                    continue
                step_label = str(step.get("name") or f"step #{idx}")
                uses = step.get("uses")
                if isinstance(uses, str) and CHECKOUT_ACTION_RE.match(uses.strip()):
                    with_cfg = step.get("with")
                    if any(UNTRUSTED_PR_HEAD_RE.search(s) for s in _iter_strings(with_cfg)):
                        errors.append(
                            f"{path} (job '{job_id}', {step_label}): unsafe pull_request_target "
                            "checkout referencing untrusted 'github.event.pull_request.head'"
                        )
                run_cmd = step.get("run")
                if (
                    isinstance(run_cmd, str)
                    and UNTRUSTED_PR_HEAD_RE.search(run_cmd)
                    and RUN_CHECKOUT_RE.search(run_cmd)
                ):
                    errors.append(
                        f"{path} (job '{job_id}', {step_label}): unsafe pull_request_target "
                        "git checkout/fetch referencing untrusted 'github.event.pull_request.head'"
                    )

    return errors


def check_workflows_dir(workflows_dir: Path) -> list[str]:
    """Validate all `.yml` and `.yaml` workflow files in `workflows_dir`."""
    if not workflows_dir.is_dir():
        return [f"{workflows_dir}: workflows directory not found"]

    workflow_files = sorted(
        p for p in workflows_dir.iterdir() if p.is_file() and p.suffix.lower() in {".yml", ".yaml"}
    )
    if not workflow_files:
        return [f"{workflows_dir}: no workflow files (*.yml, *.yaml) found"]

    errors: list[str] = []
    for wf_path in workflow_files:
        errors.extend(check_workflow_file(wf_path))
    return errors


def check_ollama_version(ollama_version_file: Path) -> list[str]:
    """Validate `.github/ollama-version` matches `^\\d+\\.\\d+\\.\\d+$`."""
    if not ollama_version_file.is_file():
        return [f"{ollama_version_file}: file not found"]

    try:
        version = ollama_version_file.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return [f"{ollama_version_file}: unable to read file: {exc}"]

    if not OLLAMA_VERSION_RE.match(version):
        return [
            f"{ollama_version_file}: invalid Ollama version {version!r}; "
            r"expected semantic version matching ^\d+\.\d+\.\d+$"
        ]
    return []


def check_shell_scripts(scripts_dir: Path) -> list[str]:
    """On POSIX, run `bash -n` on every `*.sh` script in `scripts_dir`."""
    if os.name == "nt" or sys.platform == "win32":
        return []
    if not scripts_dir.is_dir():
        return []

    scripts = sorted(p for p in scripts_dir.glob("*.sh") if p.is_file())
    if not scripts:
        return []

    bash_bin = shutil.which("bash")
    if bash_bin is None:
        return [f"{scripts_dir}: 'bash' not found in PATH to validate shell scripts"]

    errors: list[str] = []
    for script in scripts:
        proc = subprocess.run(
            [bash_bin, "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            errors.append(f"{script}: bash syntax check failed: {detail}")
    return errors


def run_checks(repo_root: Path) -> list[str]:
    """Run all shift-left workflow, Ollama version pin, and shell script checks."""
    errors: list[str] = []
    errors.extend(check_workflows_dir(repo_root / ".github" / "workflows"))
    errors.extend(check_ollama_version(repo_root / ".github" / "ollama-version"))
    errors.extend(check_shell_scripts(repo_root / "local" / "scripts"))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate GitHub Actions workflows, Ollama version pin, and shell scripts."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Repository root directory (defaults to repo containing this script).",
    )
    args = parser.parse_args(argv)

    errors = run_checks(args.repo_root.resolve())
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(
            f"Workflow hygiene check failed with {len(errors)} error(s).",
            file=sys.stderr,
        )
        return 1

    print("Workflow hygiene checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
