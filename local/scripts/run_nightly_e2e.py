#!/usr/bin/env python3
"""Nightly regression test suite harness for Swainiti on live Ollama models.

Exercises four real-world lifecycle scenarios across local open-weight model families
(Google Gemma, Alibaba Qwen, Microsoft Phi, OpenAI gpt-oss, IBM Granite 4, Meta Llama,
DeepSeek, and Mistral / Devstral):
1. ``new_project``: Greenfield multi-file project creation, isolated build/test, and promotion.
2. ``modify_brownfield``: Brownfield modification in an existing multi-module repo without
   prior ``.swainiti/`` or ``spec.md``, verifying tech discovery, HITL confirmation, scoped diff,
   and passing existing + new tests.
3. ``continue_resume``: Clean mid-task interrupt with WIP preservation, paginated task listing,
   and resumption via task ID reusing completed stages/staged files.
4. ``interrupt_refine_resume``: Mid-task interrupt, user edit to ``plan.md``/``spec.md`` +
   refinement instructions, ``TaskRefinerAgent`` delta analysis, and completion reflecting edits.

Publishes a Markdown pass/fail matrix table to ``$GITHUB_STEP_SUMMARY`` (or ``--summary-file``)
and exports structured ``nightly_report.json`` + ``.swainiti/`` diagnostic artifacts.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
DEFAULT_SCENARIOS_FILE = REPO_ROOT / "eval" / "nightly" / "scenarios.json"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import validate_ollama_e2e as e2e_gate  # noqa: E402

from swainiti import swainiti_config as config  # noqa: E402
from swainiti.local_model_selector import detect_total_memory_gb  # noqa: E402
from swainiti.main import resume_task_by_id  # noqa: E402
from swainiti.orchestrator import Orchestrator  # noqa: E402
from swainiti.permissions import PERMISSIONS_FILE_ENV  # noqa: E402
from swainiti.task_refiner import InterruptDecision  # noqa: E402
from swainiti.test_runner import run_build_and_tests  # noqa: E402

SCENARIO_IDS: Tuple[str, ...] = (
    "new_project",
    "modify_brownfield",
    "continue_resume",
    "interrupt_refine_resume",
)

MODEL_FAMILIES: Tuple[str, ...] = (
    "gemma",
    "qwen",
    "phi",
    "gpt-oss",
    "granite",
    "llama",
    "deepseek",
    "mistral",
)

# Explicit Q4_K_M / MXFP4 model tags per family ordered from largest to smallest runner RAM tier.
NIGHTLY_MODEL_TIERS: Dict[str, Tuple[Tuple[float, str], ...]] = {
    "gemma": (
        (36.0, "gemma4:31b-it-q4_K_M"),
        (24.0, "gemma4:26b-a4b-it-q4_K_M"),
        (12.0, "gemma4:12b-it-q4_K_M"),
        (8.0, "gemma4:e4b-it-q4_K_M"),
        (0.0, "gemma4:e2b-it-q4_K_M"),
    ),
    "qwen": (
        (36.0, "qwen4:35b-a3b-q4_K_M"),
        (24.0, "qwen3-coder:30b"),
        (12.0, "qwen3:8b-q4_K_M"),
        (8.0, "qwen2.5-coder:7b-instruct-q4_K_M"),
        (0.0, "qwen2.5-coder:3b-instruct-q4_K_M"),
    ),
    "phi": (
        (36.0, "phi4-reasoning:14b-plus-q4_K_M"),
        (24.0, "phi4-reasoning:14b-q4_K_M"),
        (14.0, "phi4:14b-q4_K_M"),
        (10.0, "phi4-mini-reasoning:3.8b-q4_K_M"),
        (0.0, "phi4-mini:3.8b-q4_K_M"),
    ),
    "gpt-oss": (
        (80.0, "gpt-oss:120b"),
        (0.0, "gpt-oss:20b"),
    ),
    "granite": (
        (24.0, "granite4:small-h"),
        (10.0, "granite4:tiny-h"),
        (0.0, "granite4:micro-h"),
    ),
    "llama": (
        (80.0, "llama4:scout"),
        (52.0, "llama3.3:70b"),
        (10.0, "llama3.1:8b"),
        (0.0, "llama3.2:3b-instruct-q4_K_M"),
    ),
    "deepseek": (
        (52.0, "deepseek-r1:70b"),
        (24.0, "deepseek-r1:32b"),
        (12.0, "deepseek-r1:14b"),
        (8.0, "deepseek-r1:8b"),
        (0.0, "deepseek-r1:1.5b"),
    ),
    "mistral": (
        (96.0, "devstral-2:123b"),
        (24.0, "devstral-small-2:24b"),
        (12.0, "ministral-3:14b"),
        (8.0, "ministral-3:8b"),
        (0.0, "ministral-3:3b-instruct-2512-q4_K_M"),
    ),
}

# Ubuntu ARM64 CI defaults (16 GB RAM, 4 vCPU, parallel matrix <= 30 min wall-clock).
CI_DEFAULT_MODELS: Dict[str, str] = {
    "gemma": "gemma4:e4b-it-q4_K_M",
    "qwen": "qwen2.5-coder:7b-instruct-q4_K_M",
    "phi": "phi4-mini:3.8b-q4_K_M",
    "gpt-oss": "gpt-oss:20b",
    "granite": "granite4:tiny-h",
    "llama": "llama3.2:3b-instruct-q4_K_M",
    "deepseek": "deepseek-r1:1.5b",
    "mistral": "ministral-3:3b-instruct-2512-q4_K_M",
}


def load_nightly_scenarios(
    scenarios_file: Path = DEFAULT_SCENARIOS_FILE,
) -> Dict[str, Dict[str, Any]]:
    """Load checked-in nightly scenario prompts and fixture metadata from JSON."""
    data = json.loads(scenarios_file.read_text(encoding="utf-8"))
    scenarios = data.get("scenarios")
    if not isinstance(scenarios, dict):
        raise ValueError(f"Expected top-level 'scenarios' object in {scenarios_file}")
    base_dir = scenarios_file.parent
    resolved: Dict[str, Dict[str, Any]] = {}
    for sid, raw_cfg in scenarios.items():
        if not isinstance(raw_cfg, dict):
            continue
        cfg = dict(raw_cfg)
        rel_fixture = cfg.get("fixture_dir")
        if rel_fixture:
            cfg["fixture_path"] = str((base_dir / str(rel_fixture)).resolve())
        else:
            cfg["fixture_path"] = None
        resolved[str(sid)] = cfg
    return resolved


@dataclass
class ScenarioResult:
    """Structured outcome for a single nightly E2E scenario execution."""

    scenario: str
    family: str
    model: str
    passed: bool
    duration_s: float
    tests_run: int = 0
    tests_passed: bool = False
    total_tokens: int = 0
    reviewer_verdict: str = "N/A"
    workspace_dir: str = ""
    artifacts_dir: str = ""
    error: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_nightly_model_for_family(
    family: str,
    memory_gb: Optional[float] = None,
    explicit_model: Optional[str] = None,
) -> str:
    """Select an explicit Q4_K_M Ollama model tag for ``family`` sized to runner memory."""
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()

    fam = (family or "gemma").strip().lower()
    tiers = NIGHTLY_MODEL_TIERS.get(fam, NIGHTLY_MODEL_TIERS["gemma"])
    detected = detect_total_memory_gb() if memory_gb is None else memory_gb
    if detected is None:
        return CI_DEFAULT_MODELS.get(fam, tiers[-1][1])

    for min_gb, tag in tiers:
        if detected > min_gb or min_gb == 0.0:
            return tag
    return tiers[-1][1]


def parse_scenario_selection(raw: str) -> List[str]:
    """Parse ``--scenarios`` value ('all' or comma-separated IDs) with validation."""
    cleaned = (raw or "all").strip().lower()
    if not cleaned or cleaned == "all":
        return list(SCENARIO_IDS)
    selected: List[str] = []
    for part in cleaned.split(","):
        item = part.strip().lower()
        if not item:
            continue
        if item not in SCENARIO_IDS:
            raise ValueError(
                f"Unknown scenario '{item}'. Valid options: all, {', '.join(SCENARIO_IDS)}"
            )
        if item not in selected:
            selected.append(item)
    if not selected:
        raise ValueError("No valid scenarios specified.")
    return selected


def _run_cmd(
    cmd: Sequence[str],
    cwd: Path,
    timeout: float = 60.0,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


def _init_git_repo(repo_dir: Path) -> None:
    """Initialize a clean local git repo and commit any existing baseline files."""
    _run_cmd(["git", "init", "-q"], cwd=repo_dir)
    _run_cmd(["git", "config", "user.email", "nightly-e2e@swainiti.local"], cwd=repo_dir)
    _run_cmd(["git", "config", "user.name", "Swainiti Nightly E2E"], cwd=repo_dir)
    if any(p.name != ".git" for p in repo_dir.iterdir()):
        _run_cmd(["git", "add", "."], cwd=repo_dir)
        _run_cmd(["git", "commit", "-q", "-m", "chore: initial baseline"], cwd=repo_dir)


def _git_changed_files(repo_dir: Path) -> Tuple[List[str], str]:
    """Return modified/untracked non-.swainiti files and ``git diff --stat`` summary."""
    status = _run_cmd(["git", "status", "--porcelain"], cwd=repo_dir)
    changed: List[str] = []
    for line in status.stdout.splitlines():
        if len(line) < 4:
            continue
        rel = line[3:].strip().strip('"')
        if not rel or rel.startswith(".swainiti/") or rel == ".swainiti":
            continue
        changed.append(rel)
    diff_stat = _run_cmd(["git", "diff", "--stat"], cwd=repo_dir).stdout.strip()
    return changed, diff_stat


def _compile_and_run_python_tests(workspace: Path) -> Tuple[int, bool, str]:
    """Compile promoted workspace Python files and run automated tests (unittest or pytest).

    Delegates to Swainiti's :func:`run_build_and_tests` with ``generated_files={}`` so the
    post-promotion verification matches QA parity (supporting ``pytest``, ``unittest``,
    ``*_test.py`` / ``test_*.py``, missing ``tests/__init__.py``, and nested project roots)
    while validating ONLY files actually promoted to the workspace root.
    """
    py_files = [
        p
        for p in sorted(workspace.rglob("*.py"))
        if ".swainiti" not in p.relative_to(workspace).parts
        and ".git" not in p.relative_to(workspace).parts
        and "__pycache__" not in p.relative_to(workspace).parts
    ]
    if not py_files:
        return 0, False, "No promoted Python files found in workspace."

    result = run_build_and_tests(
        str(workspace),
        {},
        timeout_seconds=60.0,
        require_tests_run=True,
    )
    output_parts = [p for p in (result.summary, result.stdout.strip(), result.stderr.strip()) if p]
    return result.tests_run, result.passed, "\n\n".join(output_parts)


def _extract_metrics_from_task_dir(workspace: Path) -> Tuple[Optional[Path], int, str]:
    """Locate the latest ``.swainiti/<task>/`` dir and extract total tokens & reviewer verdict."""
    swainiti_dir = workspace / ".swainiti"
    if not swainiti_dir.is_dir():
        return None, 0, "N/A"
    task_dirs = sorted(
        (p for p in swainiti_dir.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not task_dirs:
        return None, 0, "N/A"

    task_dir = task_dirs[0]
    total_tokens = 0
    verdict = "N/A"
    task_json = task_dir / "task.json"
    if task_json.is_file():
        try:
            data = json.loads(task_json.read_text(encoding="utf-8"))
            stats = data.get("execution_stats") or {}
            grand = stats.get("grand_total") or {}
            if isinstance(grand.get("total_tokens"), int):
                total_tokens = int(grand["total_tokens"])
            elif isinstance(data.get("model_calls"), list):
                total_tokens = sum(
                    int(c.get("total_tokens", 0) or 0)
                    for c in data["model_calls"]
                    if isinstance(c, dict)
                )
            stages = data.get("stages") or {}
            if total_tokens == 0 and isinstance(stages, dict):
                for stage_entry in reversed(list(stages.values())):
                    if not isinstance(stage_entry, dict):
                        continue
                    ctx_obj = stage_entry.get("context") or {}
                    if isinstance(ctx_obj, dict):
                        ctx_stats = ctx_obj.get("execution_stats") or {}
                        ctx_grand = ctx_stats.get("grand_total") or {}
                        if isinstance(ctx_grand.get("total_tokens"), int):
                            total_tokens = int(ctx_grand["total_tokens"])
                            break
            rev_stage = stages.get("review") or stages.get("reviewer") or {}
            if isinstance(rev_stage, dict):
                if (
                    rev_stage.get("status") == "APPROVED"
                    or rev_stage.get("approved") is True
                    or (
                        isinstance(rev_stage.get("details"), dict)
                        and rev_stage["details"].get("approved") is True
                    )
                ):
                    verdict = "APPROVED"
                elif rev_stage.get("status"):
                    verdict = str(rev_stage["status"])
        except Exception:
            pass
    return task_dir, total_tokens, verdict


def _verify_core_swainiti_artifacts(
    workspace: Path, *, require_test_report: bool = True
) -> Tuple[Path, int, str]:
    """Assert core ``.swainiti/`` artifacts exist and are non-empty."""
    tasks_json = workspace / ".swainiti" / "tasks.json"
    if not tasks_json.is_file():
        raise AssertionError(f"Missing {tasks_json}")
    tasks = json.loads(tasks_json.read_text(encoding="utf-8"))
    if not isinstance(tasks, list) or not tasks:
        raise AssertionError(f"Expected non-empty task list in {tasks_json}")

    task_dir, total_tokens, verdict = _extract_metrics_from_task_dir(workspace)
    if task_dir is None:
        raise AssertionError(f"No .swainiti/<task>/ directory found in {workspace}")

    required = ["plan.md", "progress.md", "task.json"]
    if require_test_report:
        required.append("test_report.md")
    for fname in required:
        fpath = task_dir / fname
        if not fpath.is_file() or not fpath.read_text(encoding="utf-8").strip():
            raise AssertionError(f"Missing or empty Swainiti artifact: {fpath}")

    if not list(task_dir.glob("*.todo")):
        raise AssertionError(f"No agent .todo files found under {task_dir}")

    return task_dir, total_tokens, verdict


def _export_scenario_artifacts(
    workspace: Path,
    artifacts_root: Optional[Path],
    scenario: str,
    diff_stat: str = "",
) -> str:
    """Copy diagnostic ``.swainiti/`` artifacts and diff stats for CI upload."""
    if artifacts_root is None:
        return ""
    dest = artifacts_root / scenario
    dest.mkdir(parents=True, exist_ok=True)
    swainiti_src = workspace / ".swainiti"
    if swainiti_src.is_dir():
        for name in ("tasks.json", "repo-tech.md"):
            src_file = swainiti_src / name
            if src_file.is_file():
                shutil.copy2(src_file, dest / name)
        for child in swainiti_src.iterdir():
            if not child.is_dir():
                continue
            task_dest = dest / child.name
            task_dest.mkdir(parents=True, exist_ok=True)
            for art in (
                "plan.md",
                "spec.md",
                "progress.md",
                "test_report.md",
                "task.json",
                "research_trace.json",
            ):
                src_art = child / art
                if src_art.is_file():
                    shutil.copy2(src_art, task_dest / art)
            for todo in child.glob("*.todo"):
                shutil.copy2(todo, task_dest / todo.name)
    if diff_stat:
        (dest / "diff_stat.txt").write_text(diff_stat + "\n", encoding="utf-8")
    return str(dest)


def _configure_isolated_runtime(
    workspace: Path,
    ollama_url: str,
    model: str,
    num_ctx: int,
    ollama_timeout: float,
) -> Dict[str, Any]:
    """Configure in-process Swainiti config & isolated env vars for a scenario run."""
    saved_env: Dict[str, Optional[str]] = {}
    updates = {
        "OLLAMA_API_URL": ollama_url,
        "OLLAMA_MODEL": model,
        "OLLAMA_NUM_CTX": str(num_ctx),
        "OLLAMA_TIMEOUT_SECONDS": str(ollama_timeout),
        "GEMINI_API_KEY": "",
        "CLAUDE_API_KEY": "",
        PERMISSIONS_FILE_ENV: str(workspace / ".swainiti" / "nightly_permissions.json"),
        "SWAINITI_KNOWLEDGE_DIR": str(workspace / ".swainiti" / "nightly_knowledge"),
        "SWAINITI_TRACE_DB": str(workspace / ".swainiti" / "traces.db"),
    }
    for key, val in updates.items():
        saved_env[key] = os.environ.get(key)
        os.environ[key] = val

    saved_cfg = {
        "OLLAMA_API_URL": config.OLLAMA_API_URL,
        "OLLAMA_MODEL": config.OLLAMA_MODEL,
        "OLLAMA_NUM_CTX": config.OLLAMA_NUM_CTX,
        "OLLAMA_TIMEOUT_SECONDS": config.OLLAMA_TIMEOUT_SECONDS,
        "OLLAMA_TIMEOUT": config.OLLAMA_TIMEOUT,
        "RESEARCHER_MODE": config.RESEARCHER_MODE,
    }
    config.OLLAMA_API_URL = ollama_url
    config.OLLAMA_MODEL = model
    config.OLLAMA_NUM_CTX = num_ctx
    config.OLLAMA_TIMEOUT_SECONDS = ollama_timeout
    config.OLLAMA_TIMEOUT = ollama_timeout
    return {"env": saved_env, "cfg": saved_cfg}


def _restore_isolated_runtime(snapshot: Dict[str, Any]) -> None:
    for key, old_val in snapshot["env"].items():
        if old_val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old_val
    for attr, old_val in snapshot["cfg"].items():
        setattr(config, attr, old_val)


def _materialize_fixture_repo(fixture_path: Path, repo_dir: Path) -> None:
    """Copy a checked-in fixture repo into ``repo_dir`` (no .swainiti/ or .git) and commit baseline."""
    if not fixture_path.is_dir():
        raise FileNotFoundError(f"Nightly scenario fixture directory not found: {fixture_path}")
    shutil.copytree(
        fixture_path,
        repo_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".swainiti", ".git"),
    )
    _init_git_repo(repo_dir)


def run_scenario_new_project(
    workspace: Path,
    family: str,
    model: str,
    scenario_cfg: Dict[str, Any],
) -> ScenarioResult:
    """Scenario 1: Simple greenfield Python project creation, QA build/test, and promotion."""
    started = time.monotonic()
    _init_git_repo(workspace)
    orch = Orchestrator(repo_path=str(workspace))
    prompt = str(scenario_cfg["prompt"])
    hitl_events: List[str] = []

    def _hitl(kind: str, _msg: str, _payload: Dict[str, Any]) -> str:
        hitl_events.append(kind)
        return ""

    result = orch.run_task(
        prompt,
        model_override="local",
        skip_permission_gate=True,
        interactive=True,
        auto_approve_spec=True,
        hitl_handler=_hitl,
    )
    if result.status != "completed" or not result.is_approved:
        raise AssertionError(
            f"new_project did not complete with approval (status={result.status}, approved={result.is_approved})"
        )

    task_dir, total_tokens, verdict = _verify_core_swainiti_artifacts(
        workspace, require_test_report=True
    )
    tests_run, tests_passed, test_out = _compile_and_run_python_tests(workspace)
    if not tests_passed:
        raise AssertionError(f"Generated project tests failed:\n{test_out[-1500:]}")

    promoted_py = [
        str(p.relative_to(workspace))
        for p in sorted(workspace.rglob("*.py"))
        if ".swainiti" not in p.relative_to(workspace).parts
    ]
    if len(promoted_py) < 2:
        raise AssertionError(f"Expected multi-file greenfield output, found: {promoted_py}")

    return ScenarioResult(
        scenario="new_project",
        family=family,
        model=model,
        passed=True,
        duration_s=round(time.monotonic() - started, 2),
        tests_run=tests_run,
        tests_passed=tests_passed,
        total_tokens=total_tokens,
        reviewer_verdict=verdict if verdict != "N/A" else "APPROVED",
        workspace_dir=str(workspace),
        details={
            "task_dir": str(task_dir),
            "promoted_files": promoted_py,
            "hitl_events": hitl_events,
        },
    )


def run_scenario_modify_brownfield(
    workspace: Path,
    family: str,
    model: str,
    scenario_cfg: Dict[str, Any],
) -> ScenarioResult:
    """Scenario 2: Brownfield modification without prior .swainiti/ or spec.md."""
    started = time.monotonic()
    fixture_path_str = scenario_cfg.get("fixture_path")
    if not fixture_path_str:
        raise ValueError("modify_brownfield scenario requires 'fixture_dir' in scenarios.json")
    _materialize_fixture_repo(Path(str(fixture_path_str)), workspace)
    assert not (workspace / ".swainiti").exists()

    orch = Orchestrator(repo_path=str(workspace))
    hitl_events: List[str] = []

    def _hitl(kind: str, _msg: str, _payload: Dict[str, Any]) -> str:
        hitl_events.append(kind)
        return ""

    prompt = str(scenario_cfg["prompt"])
    result = orch.run_task(
        prompt,
        model_override="local",
        skip_permission_gate=True,
        interactive=True,
        auto_approve_spec=False,
        hitl_handler=_hitl,
    )
    if result.status != "completed" or not result.is_approved:
        raise AssertionError(
            f"modify_brownfield failed (status={result.status}, approved={result.is_approved})"
        )

    if not any(ev in ("plan_approval", "spec_approval") for ev in hitl_events):
        raise AssertionError(
            f"Expected HITL plan/spec confirmation before brownfield edits, saw: {hitl_events}"
        )

    repo_tech = workspace / ".swainiti" / "repo-tech.md"
    if not repo_tech.is_file():
        raise AssertionError(f"Expected TechDiscoveryAgent cache at {repo_tech}")

    task_dir, total_tokens, verdict = _verify_core_swainiti_artifacts(
        workspace, require_test_report=True
    )
    changed_files, diff_stat = _git_changed_files(workspace)
    if not changed_files:
        raise AssertionError("Expected git diff in brownfield workspace, but no files changed.")
    forbidden_prefixes = tuple(str(p) for p in (scenario_cfg.get("forbidden_touch_prefixes") or ()))
    unrelated_touches = [
        f for f in changed_files if any(f.startswith(pref) for pref in forbidden_prefixes)
    ]
    if unrelated_touches:
        raise AssertionError(f"Brownfield edits leaked into unrelated modules: {unrelated_touches}")

    min_tests = int(scenario_cfg.get("min_passing_tests", 2))
    tests_run, tests_passed, test_out = _compile_and_run_python_tests(workspace)
    if not tests_passed or tests_run < min_tests:
        raise AssertionError(
            f"Expected >= {min_tests} passing tests in brownfield repo (ran={tests_run}):\n{test_out[-1500:]}"
        )

    return ScenarioResult(
        scenario="modify_brownfield",
        family=family,
        model=model,
        passed=True,
        duration_s=round(time.monotonic() - started, 2),
        tests_run=tests_run,
        tests_passed=tests_passed,
        total_tokens=total_tokens,
        reviewer_verdict=verdict if verdict != "N/A" else "APPROVED",
        workspace_dir=str(workspace),
        details={
            "task_dir": str(task_dir),
            "hitl_events": hitl_events,
            "changed_files": changed_files,
            "diff_stat": diff_stat,
        },
    )


def run_scenario_continue_resume(
    workspace: Path,
    family: str,
    model: str,
    scenario_cfg: Dict[str, Any],
) -> ScenarioResult:
    """Scenario 3: Interrupt cleanly with WIP, inspect paginated history, and resume by ID."""
    started = time.monotonic()
    _init_git_repo(workspace)
    orch = Orchestrator(repo_path=str(workspace))
    prompt = str(scenario_cfg["prompt"])

    def _hitl(_kind: str, _msg: str, _payload: Dict[str, Any]) -> str:
        return ""

    # Phase 1: interrupt at QA gate and choose stop + keep_work
    with mock.patch.object(
        orch.pipeline.qa_stage, "run_qa_gate_step", side_effect=KeyboardInterrupt()
    ):
        paused_res = orch.run_task(
            prompt,
            model_override="local",
            skip_permission_gate=True,
            interactive=True,
            auto_approve_spec=True,
            hitl_handler=_hitl,
            interrupt_handler=lambda _ev, _pl: InterruptDecision(action="stop", keep_work=True),
        )

    if paused_res.status != "paused" or not paused_res.task_id:
        raise AssertionError(
            f"Expected paused status with task_id after stop/keep_work, got status={paused_res.status}"
        )

    page_items, total_tasks, total_pages = orch.task_store.list_tasks_page(page=1, page_size=10)
    if total_tasks < 1 or not any(t.get("task_id") == paused_res.task_id for t in page_items):
        raise AssertionError(
            f"Paused task {paused_res.task_id} missing from paginated tasks.json listing "
            f"(total={total_tasks}, pages={total_pages})"
        )

    # Phase 2: resume by task ID and confirm planning is NOT re-executed
    resumed_orch = Orchestrator(repo_path=str(workspace))
    with mock.patch.object(
        resumed_orch.pipeline.planning_stage,
        "plan_task",
        wraps=resumed_orch.pipeline.planning_stage.plan_task,
    ) as plan_spy:
        resumed_ok = resume_task_by_id(resumed_orch, paused_res.task_id, model_override="local")
        plan_calls_on_resume = plan_spy.call_count

    if not resumed_ok:
        raise AssertionError(f"resume_task_by_id failed for task {paused_res.task_id}")
    if plan_calls_on_resume != 0:
        raise AssertionError(
            f"Expected resumed task to reuse saved plan without replanning, "
            f"but plan_task ran {plan_calls_on_resume} time(s)"
        )

    rec = resumed_orch.task_store.get_task_by_id(paused_res.task_id) or {}
    if rec.get("status") != "completed":
        raise AssertionError(f"Resumed task did not reach completed status: {rec.get('status')}")

    task_dir, total_tokens, verdict = _verify_core_swainiti_artifacts(
        workspace, require_test_report=True
    )
    tests_run, tests_passed, test_out = _compile_and_run_python_tests(workspace)
    if not tests_passed:
        raise AssertionError(f"Tests failed after resume:\n{test_out[-1500:]}")

    return ScenarioResult(
        scenario="continue_resume",
        family=family,
        model=model,
        passed=True,
        duration_s=round(time.monotonic() - started, 2),
        tests_run=tests_run,
        tests_passed=tests_passed,
        total_tokens=total_tokens,
        reviewer_verdict=verdict if verdict != "N/A" else "APPROVED",
        workspace_dir=str(workspace),
        details={
            "task_id": paused_res.task_id,
            "plan_calls_on_resume": plan_calls_on_resume,
            "task_dir": str(task_dir),
        },
    )


def run_scenario_interrupt_refine_resume(
    workspace: Path,
    family: str,
    model: str,
    scenario_cfg: Dict[str, Any],
) -> ScenarioResult:
    """Scenario 4: Interrupt mid-run, edit plan/spec + instructions, refine, and complete."""
    started = time.monotonic()
    _init_git_repo(workspace)
    orch = Orchestrator(repo_path=str(workspace))
    prompt = str(scenario_cfg["prompt"])
    refine_plan_append = str(scenario_cfg.get("refine_plan_append") or "")
    refine_spec_append = str(scenario_cfg.get("refine_spec_append") or "")
    refine_instructions = str(scenario_cfg.get("refine_instructions") or "")
    expected_keyword = str(scenario_cfg.get("expected_artifact_keyword") or "multiply").lower()
    orig_qa = orch.pipeline.qa_stage.run_qa_gate_step
    state = {"interrupted": False, "events": []}

    def _interrupt_once(*args: Any, **kwargs: Any):
        if not state["interrupted"]:
            state["interrupted"] = True
            raise KeyboardInterrupt()
        return orig_qa(*args, **kwargs)

    def _handle_interrupt(event: str, payload: Dict[str, Any]) -> Any:
        state["events"].append(event)
        if event == "menu":
            plan_path = payload.get("plan_path")
            spec_path = payload.get("spec_path")
            edited_plan = None
            edited_spec = None
            if plan_path and refine_plan_append:
                base_plan = orch.workspace.read_file(plan_path) or ""
                edited_plan = base_plan + refine_plan_append
            if spec_path and refine_spec_append:
                base_spec = orch.workspace.read_file(spec_path) or ""
                edited_spec = base_spec + refine_spec_append
            return InterruptDecision(
                action="refine",
                edited_plan=edited_plan,
                edited_spec=edited_spec,
                user_instructions=refine_instructions,
            )
        if event == "confirm_refinement":
            return "y"
        return "y"

    with mock.patch.object(orch.pipeline.qa_stage, "run_qa_gate_step", side_effect=_interrupt_once):
        result = orch.run_task(
            prompt,
            model_override="local",
            skip_permission_gate=True,
            interactive=True,
            auto_approve_spec=True,
            hitl_handler=lambda _k, _m, _p: "",
            interrupt_handler=_handle_interrupt,
        )

    if result.status != "completed" or not result.is_approved:
        raise AssertionError(
            f"interrupt_refine_resume failed (status={result.status}, approved={result.is_approved})"
        )
    if "menu" not in state["events"]:
        raise AssertionError(f"Expected interrupt menu event, saw: {state['events']}")

    task_dir, total_tokens, verdict = _verify_core_swainiti_artifacts(
        workspace, require_test_report=True
    )
    tests_run, tests_passed, test_out = _compile_and_run_python_tests(workspace)
    if not tests_passed:
        raise AssertionError(f"Tests failed after interrupt/refine:\n{test_out[-1500:]}")

    # Verify refined plan/spec artifact recorded the user edit
    plan_file = task_dir / "plan.md"
    spec_file = task_dir / "spec.md"
    combined_artifacts = (plan_file.read_text(encoding="utf-8") if plan_file.is_file() else "") + (
        spec_file.read_text(encoding="utf-8") if spec_file.is_file() else ""
    )
    if expected_keyword and expected_keyword not in combined_artifacts.lower():
        raise AssertionError(
            f"Refined plan/spec artifact did not retain the '{expected_keyword}' edit."
        )

    return ScenarioResult(
        scenario="interrupt_refine_resume",
        family=family,
        model=model,
        passed=True,
        duration_s=round(time.monotonic() - started, 2),
        tests_run=tests_run,
        tests_passed=tests_passed,
        total_tokens=total_tokens,
        reviewer_verdict=verdict if verdict != "N/A" else "APPROVED",
        workspace_dir=str(workspace),
        details={
            "interrupt_events": state["events"],
            "task_dir": str(task_dir),
        },
    )


SCENARIO_RUNNERS: Dict[str, Callable[[Path, str, str, Dict[str, Any]], ScenarioResult]] = {
    "new_project": run_scenario_new_project,
    "modify_brownfield": run_scenario_modify_brownfield,
    "continue_resume": run_scenario_continue_resume,
    "interrupt_refine_resume": run_scenario_interrupt_refine_resume,
}


def _headless_prompt_ask(*_args: Any, **kwargs: Any) -> str:
    """Auto-answer terminal ``Prompt.ask`` calls in headless nightly subprocesses."""
    default = kwargs.get("default")
    if default is not None and str(default).strip():
        return str(default)
    choices = kwargs.get("choices")
    if choices:
        return str(choices[0])
    return "Proceed with standard defaults and keep scope minimal."


def execute_scenario_in_process(
    scenario: str,
    *,
    family: str,
    model: str,
    ollama_url: str,
    num_ctx: int = 12288,
    ollama_timeout: float = 240.0,
    workspace: Optional[Path] = None,
    artifacts_dir: Optional[Path] = None,
    keep_workspace: bool = False,
    scenarios_file: Path = DEFAULT_SCENARIOS_FILE,
) -> ScenarioResult:
    """Execute one scenario in-process with isolated workspace & artifact export."""
    if scenario not in SCENARIO_RUNNERS:
        raise ValueError(f"Unknown scenario: {scenario}")

    all_scenarios = load_nightly_scenarios(scenarios_file)
    if scenario not in all_scenarios:
        raise ValueError(f"Scenario '{scenario}' not defined in {scenarios_file}")
    scenario_cfg = all_scenarios[scenario]

    created_temp = workspace is None
    ws = workspace or Path(tempfile.mkdtemp(prefix=f"swainiti-nightly-{scenario}-"))
    ws.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    snapshot = _configure_isolated_runtime(ws, ollama_url, model, num_ctx, ollama_timeout)
    try:
        with (
            mock.patch("swainiti.orchestrator.Prompt.ask", side_effect=_headless_prompt_ask),
            mock.patch("swainiti.rich_compat.Prompt.ask", side_effect=_headless_prompt_ask),
        ):
            res = SCENARIO_RUNNERS[scenario](ws, family, model, scenario_cfg)
        _, diff_stat = _git_changed_files(ws)
        res.artifacts_dir = _export_scenario_artifacts(ws, artifacts_dir, scenario, diff_stat)
        return res
    except Exception as exc:
        _, total_tokens, verdict = _extract_metrics_from_task_dir(ws)
        _, diff_stat = _git_changed_files(ws)
        exported = _export_scenario_artifacts(ws, artifacts_dir, scenario, diff_stat)
        return ScenarioResult(
            scenario=scenario,
            family=family,
            model=model,
            passed=False,
            duration_s=round(time.monotonic() - started, 2),
            tests_run=0,
            tests_passed=False,
            total_tokens=total_tokens,
            reviewer_verdict=verdict,
            workspace_dir=str(ws),
            artifacts_dir=exported,
            error=str(exc),
        )
    finally:
        _restore_isolated_runtime(snapshot)
        if created_temp and not keep_workspace and ws.exists():
            shutil.rmtree(ws, ignore_errors=True)


def _decode_process_output(data: Any) -> str:
    """Safely coerce subprocess stdout/stderr (``str``, ``bytes``, or ``None``) to ``str``."""
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _write_scenario_log(
    artifacts_dir: Optional[Path],
    scenario: str,
    stdout: Any,
    stderr: Any,
) -> None:
    """Persist child subprocess stdout/stderr into ``artifacts_dir/<scenario>/scenario.log``."""
    if artifacts_dir is None:
        return
    out_text = _decode_process_output(stdout).strip()
    err_text = _decode_process_output(stderr).strip()
    if not out_text and not err_text:
        return
    dest = artifacts_dir / scenario
    dest.mkdir(parents=True, exist_ok=True)
    parts: List[str] = []
    if out_text:
        parts.append("=== STDOUT ===\n" + out_text)
    if err_text:
        parts.append("=== STDERR ===\n" + err_text)
    (dest / "scenario.log").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def execute_scenario_subprocess(
    scenario: str,
    *,
    family: str,
    model: str,
    ollama_url: str,
    num_ctx: int,
    ollama_timeout: float,
    scenario_timeout: float,
    artifacts_dir: Optional[Path] = None,
    keep_workspace: bool = False,
    scenarios_file: Path = DEFAULT_SCENARIOS_FILE,
) -> ScenarioResult:
    """Run one scenario in an isolated child process with a strict wall-clock timeout."""
    started = time.monotonic()
    ws = Path(tempfile.mkdtemp(prefix=f"swainiti-nightly-{scenario}-"))
    with tempfile.NamedTemporaryFile(
        prefix=f"swainiti-nightly-{scenario}-", suffix=".json", delete=False
    ) as tmp:
        result_file = Path(tmp.name)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--internal-run-scenario",
        scenario,
        "--internal-result-file",
        str(result_file),
        "--internal-workspace",
        str(ws),
        "--scenarios-file",
        str(scenarios_file),
        "--family",
        family,
        "--model",
        model,
        "--ollama-url",
        ollama_url,
        "--num-ctx",
        str(num_ctx),
        "--ollama-timeout",
        str(ollama_timeout),
    ]
    if artifacts_dir is not None:
        cmd.extend(["--artifacts-dir", str(artifacts_dir)])
    if keep_workspace:
        cmd.append("--keep-workspace")

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=scenario_timeout,
            check=False,
        )
        _write_scenario_log(artifacts_dir, scenario, proc.stdout, proc.stderr)
        if result_file.is_file() and result_file.stat().st_size > 0:
            raw = json.loads(result_file.read_text(encoding="utf-8"))
            valid_fields = {f.name for f in dataclasses.fields(ScenarioResult)}
            return ScenarioResult(**{k: v for k, v in raw.items() if k in valid_fields})
        _, total_tokens, verdict = _extract_metrics_from_task_dir(ws)
        _, diff_stat = _git_changed_files(ws)
        exported = _export_scenario_artifacts(ws, artifacts_dir, scenario, diff_stat)
        err_tail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}")[-1000:]
        return ScenarioResult(
            scenario=scenario,
            family=family,
            model=model,
            passed=False,
            duration_s=round(time.monotonic() - started, 2),
            total_tokens=total_tokens,
            reviewer_verdict=verdict,
            workspace_dir=str(ws),
            artifacts_dir=exported,
            error=f"Scenario subprocess exited {proc.returncode}: {err_tail}",
        )
    except subprocess.TimeoutExpired as exc:
        _write_scenario_log(artifacts_dir, scenario, exc.stdout, exc.stderr)
        _, total_tokens, verdict = _extract_metrics_from_task_dir(ws)
        _, diff_stat = _git_changed_files(ws)
        exported = _export_scenario_artifacts(ws, artifacts_dir, scenario, diff_stat)
        return ScenarioResult(
            scenario=scenario,
            family=family,
            model=model,
            passed=False,
            duration_s=round(time.monotonic() - started, 2),
            total_tokens=total_tokens,
            reviewer_verdict=verdict,
            workspace_dir=str(ws),
            artifacts_dir=exported,
            error=f"Scenario timed out after {scenario_timeout:.0f}s",
        )
    finally:
        try:
            result_file.unlink(missing_ok=True)
        except OSError:
            pass
        if not keep_workspace and ws.exists():
            shutil.rmtree(ws, ignore_errors=True)


def render_markdown_summary(results: Sequence[ScenarioResult], title: str = "") -> str:
    """Format a GitHub-flavored Markdown pass/fail matrix table for ``$GITHUB_STEP_SUMMARY``."""
    heading = title or "Nightly Regression Test Matrix"
    passed_count = sum(1 for r in results if r.passed)
    total_count = len(results)
    lines = [
        f"## {heading}",
        "",
        f"**Result:** {passed_count}/{total_count} passed",
        "",
        "| Scenario | Model Family | Model Tag | Status | Duration | Tests | Tokens | Reviewer Verdict | Notes |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
    ]
    for r in results:
        status_badge = "PASS" if r.passed else "FAIL"
        tests_cell = f"{r.tests_run} ({'ok' if r.tests_passed else 'fail'})"
        tokens_cell = f"{r.total_tokens:,}" if r.total_tokens else "-"
        note = r.error.splitlines()[0][:120] if r.error else "OK"
        note = note.replace("|", "\\|")
        lines.append(
            f"| `{r.scenario}` | `{r.family}` | `{r.model}` | **{status_badge}** | "
            f"{r.duration_s:.1f}s | {tests_cell} | {tokens_cell} | `{r.reviewer_verdict}` | {note} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_summary_and_report(
    results: Sequence[ScenarioResult],
    *,
    summary_file: Optional[Path] = None,
    artifacts_dir: Optional[Path] = None,
    title: str = "",
) -> str:
    """Write Markdown summary (to ``summary_file`` / ``$GITHUB_STEP_SUMMARY``) and JSON report."""
    markdown = render_markdown_summary(results, title=title)
    target_summary = summary_file
    if target_summary is None:
        env_summary = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
        if env_summary:
            target_summary = Path(env_summary)

    if target_summary is not None:
        target_summary.parent.mkdir(parents=True, exist_ok=True)
        with open(target_summary, "a", encoding="utf-8") as handle:
            handle.write(markdown + "\n")

    if artifacts_dir is not None:
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "passed": all(r.passed for r in results) and bool(results),
            "passed_count": sum(1 for r in results if r.passed),
            "total_count": len(results),
            "results": [r.to_dict() for r in results],
        }
        (artifacts_dir / "nightly_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        (artifacts_dir / "summary.md").write_text(markdown + "\n", encoding="utf-8")

    return markdown


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Swainiti nightly full-stack E2E scenarios against live Ollama models."
    )
    parser.add_argument(
        "--scenarios",
        default="all",
        help=f"Comma-separated scenario IDs or 'all' ({', '.join(SCENARIO_IDS)}).",
    )
    parser.add_argument(
        "--scenarios-file",
        default=str(DEFAULT_SCENARIOS_FILE),
        help="Path to nightly scenarios JSON config (default: eval/nightly/scenarios.json).",
    )
    parser.add_argument(
        "--family",
        choices=list(MODEL_FAMILIES),
        default="gemma",
        help="Target local Ollama model family (default: gemma).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Explicit Ollama model tag override (e.g. gemma4:e2b-it-q4_K_M, qwen3:4b-q4_K_M, "
            "phi4-mini:3.8b-q4_K_M, gpt-oss:20b, granite4:tiny-h, llama3.2:3b-instruct-q4_K_M, "
            "deepseek-r1:1.5b, ministral-3:3b-instruct-2512-q4_K_M)."
        ),
    )
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_API_URL", "http://127.0.0.1:11434"),
        help="Ollama HTTP API base URL.",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="Pull the target Ollama model if it is not already installed.",
    )
    parser.add_argument(
        "--start-server",
        action="store_true",
        help="Start `ollama serve` automatically if not already reachable.",
    )
    parser.add_argument(
        "--server-log",
        default=None,
        help="Optional log file path for managed `ollama serve`.",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=90.0,
        help="Seconds to wait for Ollama readiness gate (default: 90).",
    )
    parser.add_argument(
        "--ollama-timeout",
        type=float,
        default=float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "240")),
        help="Per-request Ollama HTTP timeout in seconds (default: 240).",
    )
    parser.add_argument(
        "--scenario-timeout",
        type=float,
        default=float(os.environ.get("SWAINITI_NIGHTLY_SCENARIO_TIMEOUT", "1800")),
        help="Per-scenario wall-clock timeout in seconds (default: 1800).",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=int(os.environ.get("OLLAMA_NUM_CTX", "12288")),
        help="Ollama context window (num_ctx) for nightly runs (default: 12288).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Directory where nightly_report.json and .swainiti/ diagnostics are exported.",
    )
    parser.add_argument(
        "--summary-file",
        default=None,
        help="Optional Markdown summary output file (defaults to $GITHUB_STEP_SUMMARY if set).",
    )
    parser.add_argument(
        "--keep-workspace",
        action="store_true",
        help="Keep temporary scenario workspace directories after completion.",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run scenarios in-process instead of isolated child subprocesses.",
    )
    parser.add_argument(
        "--internal-run-scenario",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--internal-result-file",
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--internal-workspace",
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    scenarios_file = Path(args.scenarios_file).resolve()
    artifacts_dir = Path(args.artifacts_dir).resolve() if args.artifacts_dir else None
    summary_file = Path(args.summary_file).resolve() if args.summary_file else None

    if args.internal_run_scenario:
        model_tag = select_nightly_model_for_family(args.family, explicit_model=args.model)
        internal_ws = Path(args.internal_workspace).resolve() if args.internal_workspace else None
        res = execute_scenario_in_process(
            args.internal_run_scenario,
            family=args.family,
            model=model_tag,
            ollama_url=args.ollama_url,
            num_ctx=args.num_ctx,
            ollama_timeout=args.ollama_timeout,
            workspace=internal_ws,
            artifacts_dir=artifacts_dir,
            keep_workspace=args.keep_workspace,
            scenarios_file=scenarios_file,
        )
        if args.internal_result_file:
            Path(args.internal_result_file).write_text(
                json.dumps(res.to_dict(), indent=2), encoding="utf-8"
            )
        return 0 if res.passed else 1

    scenarios = parse_scenario_selection(args.scenarios)
    target_model = select_nightly_model_for_family(args.family, explicit_model=args.model)

    server_proc: Optional[subprocess.Popen[Any]] = None
    server_log_file: Any = None
    server_log_path = Path(args.server_log).resolve() if args.server_log else None

    if args.start_server:
        try:
            e2e_gate.fetch_ollama_models(args.ollama_url, timeout=2.0)
        except Exception:
            if server_log_path is None:
                server_log_path = (
                    (artifacts_dir / "ollama.log")
                    if artifacts_dir is not None
                    else Path(tempfile.gettempdir()) / "swainiti-nightly-ollama.log"
                )
            host = args.ollama_url.replace("http://", "").replace("https://", "").rstrip("/")
            print(f"[nightly] Starting Ollama server ({host}) -> {server_log_path}...")
            server_proc, server_log_file = e2e_gate.start_ollama_server(
                server_log_path, ollama_host=host
            )

    try:
        resolved_model = e2e_gate.ensure_ollama_model_ready(
            ollama_url=args.ollama_url,
            cli_model=target_model,
            pull_if_missing=args.pull,
            wait_timeout=args.wait_timeout,
            warmup_timeout=args.ollama_timeout,
            num_ctx=args.num_ctx,
        )

        results: List[ScenarioResult] = []
        for scenario in scenarios:
            print(
                f"\n[nightly] Running scenario '{scenario}' with {args.family} ({resolved_model})..."
            )
            if args.in_process:
                res = execute_scenario_in_process(
                    scenario,
                    family=args.family,
                    model=resolved_model,
                    ollama_url=args.ollama_url,
                    num_ctx=args.num_ctx,
                    ollama_timeout=args.ollama_timeout,
                    artifacts_dir=artifacts_dir,
                    keep_workspace=args.keep_workspace,
                    scenarios_file=scenarios_file,
                )
            else:
                res = execute_scenario_subprocess(
                    scenario,
                    family=args.family,
                    model=resolved_model,
                    ollama_url=args.ollama_url,
                    num_ctx=args.num_ctx,
                    ollama_timeout=args.ollama_timeout,
                    scenario_timeout=args.scenario_timeout,
                    artifacts_dir=artifacts_dir,
                    keep_workspace=args.keep_workspace,
                    scenarios_file=scenarios_file,
                )
            status_label = "PASS" if res.passed else "FAIL"
            print(
                f"[nightly] {status_label} '{scenario}' ({res.duration_s:.1f}s, "
                f"tests={res.tests_run}, tokens={res.total_tokens}, verdict={res.reviewer_verdict})"
            )
            if res.error:
                print(f"[nightly] Error ({scenario}): {res.error}")
            results.append(res)

        markdown = write_summary_and_report(
            results,
            summary_file=summary_file,
            artifacts_dir=artifacts_dir,
            title=f"Nightly Regression Suite ({args.family}: {resolved_model})",
        )
        print("\n" + markdown)
        return 0 if all(r.passed for r in results) else 1
    finally:
        e2e_gate.stop_ollama_server(server_proc, server_log_file)


if __name__ == "__main__":
    raise SystemExit(main())
