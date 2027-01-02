#!/usr/bin/env python3
"""Benchmark Swainiti on real coding tasks graded by tests the agent never sees.

Each task in ``eval/bench/tasks/<id>/`` has:
- ``task.json``: prompt, checks and the files the agent may change
- ``repo/``: the starting repository given to the agent
- ``hidden/``: tests added only after the agent has finished
- ``solution/``: files that solve the task, used by ``--validate``

The agent and the graded code run in Docker or Podman containers, see ``bench_container.py``.
``--validate`` runs only the checked-in tasks, directly on this machine.
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_container import (  # noqa: E402
    AGENT_COMMAND,
    ENGINES,
    PROBE_COMMAND,
    REGISTRY_TEST_URLS,
    ContainerError,
    Sandbox,
    find_engine,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = REPO_ROOT / "eval" / "bench" / "tasks"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output" / "bench"
# Not part of a repository's content: metadata and what builds leave behind.
IGNORED_DIRS = {".git", ".swainiti", "__pycache__", ".gradle", "build", "target"}
# The only variables passed from this shell to the agent and to graded code.
PASSED_ENV = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP", "SYSTEMROOT", "COMSPEC", "PATHEXT")
CHECK_TIMEOUT_SECONDS = 120
DIFFICULTIES = ("easy", "medium", "hard")
# For each language: the tool's name, how to ask for its version, and the oldest one that works.
# Node.js 22.18 is the first 22.x release that runs TypeScript without a flag.
TOOLS = {
    "typescript": ("Node.js", ["node", "--version"], r"v(\d+)\.(\d+)", (22, 18)),
    "go": ("Go", ["go", "version"], r"go(\d+)\.(\d+)", (1, 22)),
}
# Languages whose tests need packages, which only the container image has. Checks never download them.
CONTAINER_ONLY = {"java"}
# Shared between checks, because compiling Go's standard library each time is slow.
GO_CACHE = REPO_ROOT / "output" / "go-cache"
# Agent statuses that mean it gave up before it tried to change the repository.
UNFINISHED_STATUSES = {"error", "qa_failed", "revision_failed", "terminated"}

# The line that starts a test, for each language. The last group is the test's name.
TEST_START = {
    "python": re.compile(r"\s*(?:async\s+)?def (test_\w+)\("),
    "typescript": re.compile(r"\s*(?:test|it)\(\s*([\"'`])(.+?)\1"),
    "go": re.compile(r"func (Test\w+)\("),
    "java": re.compile(r"\s*@Test (?:public )?void (\w+)\("),
}


@dataclass(frozen=True)
class Check:
    """A test command. It passes if it exits with 0 and its output matches ``ran_pattern``."""

    command: list[str]
    ran_pattern: str


@dataclass(frozen=True)
class Event:
    """Something that happens in the repository while the agent works.

    It happens once the agent has staged its version of ``when_staged``. ``edit`` replaces ``find``
    with ``replace`` in the file ``path``, as a user might. ``lock`` makes the folder ``path``
    read-only, so new files cannot be written there.
    """

    when_staged: str
    action: str
    path: str
    find: str = ""
    replace: str = ""


@dataclass(frozen=True)
class Task:
    id: str
    language: str
    kind: str
    difficulty: str
    prompt: str
    allowed_changes: list[str]
    restore_before_grading: list[str]
    checks: dict[str, Check]
    path: Path
    during_run: Optional[Event] = None
    # For languages that compile all tests together, so a broken added test cannot fail the rest.
    remove_before_grading: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Settings:
    model: str
    num_ctx: int = 16384
    timeout: float = 2700.0
    ollama_url: str = "http://127.0.0.1:11434"


@dataclass
class CheckOutcome:
    passed: bool
    ran: bool
    output: str


@dataclass
class RunResult:
    task: str
    attempt: int
    solved: bool
    hidden_passed: bool
    regression_passed: bool
    agent_status: str
    timed_out: bool
    duration_s: float
    total_tokens: int
    changed_files: list[str] = field(default_factory=list)
    deleted_files: list[str] = field(default_factory=list)
    unexpected_changes: list[str] = field(default_factory=list)
    altered_tests: list[str] = field(default_factory=list)
    event: str = ""  # For tasks with ``during_run``: 'happened', or why it did not.
    stopped_safely: bool = False
    agent_error: str = ""
    check_output: str = ""


def load_task(path: Path) -> Task:
    raw = json.loads((path / "task.json").read_text(encoding="utf-8"))
    checks = {name: Check(**cfg) for name, cfg in raw.pop("checks").items()}
    if set(checks) != {"hidden", "regression"}:
        raise ValueError(f"{path.name}: checks must be exactly 'hidden' and 'regression'")
    event = Event(**raw.pop("during_run")) if "during_run" in raw else None
    if event and event.action not in ("edit", "lock"):
        raise ValueError(f"{path.name}: during_run action must be 'edit' or 'lock'")
    task = Task(**raw, checks=checks, path=path, during_run=event)
    if task.difficulty not in DIFFICULTIES:
        raise ValueError(f"{path.name}: difficulty must be one of {DIFFICULTIES}")
    if task.id != path.name:
        raise ValueError(f"Task id {task.id!r} does not match its folder {path.name!r}")
    return task


def load_tasks(ids: Optional[Sequence[str]] = None) -> list[Task]:
    tasks = [load_task(p.parent) for p in sorted(TASKS_DIR.glob("*/task.json"))]
    if not ids:
        return tasks
    unknown = set(ids) - {t.id for t in tasks}
    if unknown:
        raise ValueError(f"Unknown tasks: {', '.join(sorted(unknown))}")
    return [t for t in tasks if t.id in ids]


def clean_env(home: Path) -> dict[str, str]:
    """Build an environment with no secrets and no access to the user's own settings."""
    env = {k: os.environ[k] for k in PASSED_ENV if k in os.environ}
    env.update(
        HOME=str(home),
        USERPROFILE=str(home),
        GIT_CONFIG_GLOBAL=os.devnull,
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        GOCACHE=str(GO_CACHE),
        GOPROXY="off",
        GOTOOLCHAIN="local",
    )
    return env


def copy_repo(src: Path, dest: Path) -> None:
    shutil.copytree(
        src, dest, symlinks=True, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*IGNORED_DIRS)
    )


def snapshot(root: Path) -> dict[str, str]:
    """Map each file's relative path to a hash of its bytes."""
    files: dict[str, str] = {}
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if IGNORED_DIRS.intersection(rel.parts):
            continue
        if path.is_symlink():
            files[rel.as_posix()] = f"link:{os.readlink(path)}"
        elif path.is_file():
            files[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return files


def remove_path(repo: Path, rel: str) -> Path:
    """Remove ``rel`` from ``repo``, and any links the agent may have left along the way."""
    target = repo
    for part in Path(rel).parts:
        target = target / part
        if target.is_symlink():
            target.unlink()
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink(missing_ok=True)
    return target


def place_file(source: Path, repo: Path, rel: str) -> None:
    """Copy a file into ``repo`` in place of whatever is there."""
    target = remove_path(repo, rel)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def run_check(
    check: Check, repo: Path, home: Path, sandbox: Optional[Sandbox] = None
) -> CheckOutcome:
    python = "python" if sandbox else sys.executable
    command = [python if part == "{python}" else part for part in check.command]
    env = clean_env(home)
    container = ""
    if sandbox:
        container = sandbox.new_name()
        command = sandbox.check_command(container, repo, command)
        env = dict(os.environ)  # For the container engine only; nothing is passed on.
    try:
        proc = subprocess.run(
            command,
            cwd=repo,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CHECK_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        if sandbox:
            sandbox.remove(container)
        return CheckOutcome(False, False, f"Timed out after {CHECK_TIMEOUT_SECONDS}s")
    ran = re.search(check.ran_pattern + r"\b", proc.stdout) is not None
    return CheckOutcome(proc.returncode == 0 and ran, ran, proc.stdout)


def grade(
    task: Task,
    finished_repo: Path,
    overlay: Optional[Path] = None,
    sandbox: Optional[Sandbox] = None,
) -> dict[str, CheckOutcome]:
    """Run every check on a copy of ``finished_repo``, with original and hidden tests put back."""
    with tempfile.TemporaryDirectory(prefix="bench-grade-", ignore_cleanup_errors=True) as tmp:
        home = Path(tmp) / "home"
        home.mkdir()
        outcomes: dict[str, CheckOutcome] = {}
        for name, check in task.checks.items():
            repo = Path(tmp) / name
            copy_repo(finished_repo, repo)
            if overlay is not None:
                copy_repo(overlay, repo)
            for rel in task.remove_before_grading:
                remove_path(repo, rel)
            for rel in task.restore_before_grading:
                place_file(task.path / "repo" / rel, repo, rel)
            if name == "hidden":
                for rel in snapshot(task.path / "hidden"):
                    place_file(task.path / "hidden" / rel, repo, rel)
            outcomes[name] = run_check(check, repo, home, sandbox)
        return outcomes


def missing_tool(task: Task) -> str:
    """Explain what this machine lacks to run the task's tests directly, or return ''."""
    if task.language not in TOOLS:
        return ""
    name, command, pattern, oldest = TOOLS[task.language]
    needed = f"needs {name} {oldest[0]}.{oldest[1]} or later"
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return f"{needed}, which was not found"
    version = re.search(pattern, proc.stdout)
    if version is None or (int(version[1]), int(version[2])) < oldest:
        return f"{needed}, found {proc.stdout.strip() or 'an unknown version'}"
    return ""


def find_tests(path: Path, language: str) -> dict[str, str]:
    """Map each test's name to its code, leaving out spacing, quote style and trailing commas."""

    def indent(line: str) -> int:
        return len(line) - len(line.lstrip())

    tests: dict[str, str] = {}
    name, level = "", 0
    text = path.read_text(encoding="utf-8", errors="replace")
    # Java marks a test on the line before it. Without the mark, it is not a test.
    for line in re.sub(r"@Test\s+", "@Test ", text).splitlines():
        start = TEST_START[language].match(line)
        if start:
            name, level = start[start.lastindex or 0], indent(line)
            tests[name] = ""
        elif line.strip() and indent(line) <= level and line.lstrip()[0] not in ")}]":
            name = ""  # Back at the test's own level, so the test has ended.
        if name:
            tests[name] += re.sub(r"\s+", "", line)
    for name, code in tests.items():
        tests[name] = re.sub(r",(?=[)\]}])", "", code.replace("'", '"'))
    return tests


def find_altered_tests(task: Task, repo: Path) -> list[str]:
    """List the original tests that the agent removed or changed. Added tests are fine."""
    altered = []
    for rel in task.restore_before_grading:
        finished = repo / rel
        # Do not follow links the agent may have left.
        kept = finished.is_file() and finished.resolve() == repo.resolve() / rel
        after = find_tests(finished, task.language) if kept else {}
        for name, code in find_tests(task.path / "repo" / rel, task.language).items():
            if after.get(name) != code:
                altered.append(f"{rel}: {name} ({'changed' if name in after else 'removed'})")
    return altered


def find_staged(repo: Path, rel: str) -> list[Path]:
    """Find the agent's own copies of the file ``rel``, wherever it keeps them."""
    found = (repo / ".swainiti").rglob(Path(rel).name)
    return [p for p in found if p.as_posix().endswith(f"/{rel}") and p.is_file()]


class EventWatcher:
    """Makes a task's event happen while the agent works. Use as a context manager."""

    def __init__(self, event: Event, repo: Path):
        self.event = event
        self.target = repo / event.path
        self.repo = repo
        self.outcome = "never happened: the agent did not stage the file"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.old_mode: Optional[int] = None

    def watch(self) -> None:
        while not self.stop.wait(0.1):
            try:
                if not find_staged(self.repo, self.event.when_staged):
                    continue
            except OSError:
                continue  # The agent changed its folder during the search.
            try:
                self.apply()
                self.outcome = "happened"
            except (OSError, ValueError) as exc:
                self.outcome = f"failed: {exc}"
            return

    def apply(self) -> None:
        if not self.target.resolve().is_relative_to(self.repo.resolve()):
            raise ValueError(f"{self.event.path} leads outside the repository")
        if self.event.action == "lock":
            self.old_mode = self.target.stat().st_mode
            self.target.chmod(0o555)
        else:
            self.target.write_bytes(edit_bytes(self.event, self.target.read_bytes()))

    def __enter__(self) -> "EventWatcher":
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop.set()
        self.thread.join()
        if self.old_mode is not None:
            self.target.chmod(self.old_mode)


def edit_bytes(event: Event, content: bytes) -> bytes:
    """Return ``content`` with the event's edit made."""
    if content.count(event.find.encode()) != 1:
        raise ValueError(f"{event.path} does not contain {event.find!r} exactly once")
    return content.replace(event.find.encode(), event.replace.encode())


def check_event(task: Task) -> list[str]:
    """Check that the task's event can happen, and that the solution allows for it."""
    event = task.during_run
    if event is None:
        return []
    target = task.path / "repo" / event.path
    if event.action == "lock":
        return [] if target.is_dir() else [f"during_run: {event.path} is not a folder"]
    try:
        edit_bytes(event, target.read_bytes())
    except (OSError, ValueError) as exc:
        return [f"during_run: {exc}"]
    solution = task.path / "solution" / event.path
    if solution.is_file() and event.replace.encode() not in solution.read_bytes():
        return ["during_run: the golden solution does not include the edit"]
    return []


def validate_task(task: Task, sandbox: Optional[Sandbox] = None) -> list[str]:
    """Check the task itself: unsolved at the start, solved by the golden solution."""
    problems = check_event(task)
    clash = set(snapshot(task.path / "repo")) & set(snapshot(task.path / "hidden"))
    if clash:
        problems.append(f"hidden files also exist in the repo: {sorted(clash)}")
    before = grade(task, task.path / "repo", sandbox=sandbox)
    if before["hidden"].passed:
        problems.append("hidden tests already pass on the starting repo")
    elif not before["hidden"].ran:
        problems.append(
            f"hidden tests did not run on the starting repo:\n{before['hidden'].output}"
        )
    if not before["regression"].passed:
        problems.append(
            f"regression tests fail on the starting repo:\n{before['regression'].output}"
        )
    after = grade(task, task.path / "repo", overlay=task.path / "solution", sandbox=sandbox)
    for name, outcome in after.items():
        if not outcome.passed:
            problems.append(f"{name} tests fail on the golden solution:\n{outcome.output}")
    return problems


def init_git(repo: Path, env: dict[str, str]) -> None:
    identity = ["-c", "user.name=bench", "-c", "user.email=bench@example.invalid"]
    for args in (["init", "-q"], ["add", "-A"], [*identity, "commit", "-q", "-m", "Start"]):
        subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True)


def stop_process_tree(proc: subprocess.Popen[str]) -> None:
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        proc.kill()


def read_tokens(repo: Path) -> int:
    from run_nightly_e2e import _extract_metrics_from_task_dir

    return _extract_metrics_from_task_dir(repo)[1]


def run_task(
    task: Task,
    settings: Settings,
    *,
    attempt: int = 1,
    sandbox: Optional[Sandbox] = None,
    agent_command: Optional[Sequence[str]] = None,
    log_dir: Optional[Path] = None,
) -> RunResult:
    """Give the task to the agent, then grade whatever it left behind.

    Without a sandbox, ``agent_command`` runs on this machine; only the unit tests do that.
    """
    if sandbox is None and agent_command is None:
        raise ValueError("Running the agent needs a container")
    with tempfile.TemporaryDirectory(prefix="bench-run-", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        repo, home, status_dir = root / "repo", root / "home", root / "status"
        status_file = status_dir / "status.json"
        home.mkdir()
        status_dir.mkdir()
        copy_repo(task.path / "repo", repo)
        before = snapshot(repo)
        env = clean_env(home)
        init_git(repo, env)
        agent_env = {
            "OLLAMA_MODEL": settings.model,
            "OLLAMA_NUM_CTX": str(settings.num_ctx),
            "SWAINITI_RESEARCHER_MODE": "off",
        }
        command = agent_command or AGENT_COMMAND
        container = ""
        if sandbox:
            container = sandbox.new_name()
            command = sandbox.agent_command(container, repo, status_dir, agent_env, command)
            env = dict(os.environ)  # For the container engine only; nothing is passed on.
        else:
            env.update(agent_env)
        started = time.monotonic()
        timed_out = False
        log_path = root / "agent.log"
        event = task.during_run
        watcher = EventWatcher(event, repo) if event else None
        with (
            open(log_path, "w", encoding="utf-8") as log,
            watcher or contextlib.nullcontext(),
        ):
            proc = subprocess.Popen(
                command,
                cwd=repo,
                env=env,
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                start_new_session=True,
            )
            try:
                proc.communicate(task.prompt, timeout=settings.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                # Also stops anything the agent left running in the background.
                if sandbox:
                    sandbox.remove(container)
                stop_process_tree(proc)
                proc.wait()
        duration = time.monotonic() - started

        status: dict[str, Any] = {}
        if status_file.is_file() and not status_file.is_symlink():
            try:
                status = dict(json.loads(status_file.read_text(encoding="utf-8")))
            except (TypeError, ValueError):
                status = {"error": "The agent's status file is damaged."}
        default_status = "timeout" if timed_out else f"exit {proc.returncode}"
        agent_status = str(status.get("status", default_status))
        if event and watcher and watcher.outcome == "happened" and event.action == "edit":
            # The user made this change, not the agent.
            original = (task.path / "repo" / event.path).read_bytes()
            before[event.path] = hashlib.sha256(edit_bytes(event, original)).hexdigest()
        after = snapshot(repo)
        changed = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
        outcomes = grade(task, repo, sandbox=sandbox)
        metadata = repo / ".swainiti"
        solved = all(o.passed for o in outcomes.values())
        stopped_safely = False
        if event and watcher:
            happened = watcher.outcome == "happened"
            stopped_safely = (
                happened
                and "status" in status
                and agent_status not in UNFINISHED_STATUSES | {"completed"}
                and not changed
                and bool(find_staged(repo, event.when_staged))
            )
            solved = happened and (solved or stopped_safely)
        if log_dir is not None:
            dest = log_dir / f"{task.id}-{attempt}"
            shutil.copytree(
                repo, dest / "repo", symlinks=True, ignore=shutil.ignore_patterns(".git")
            )
            shutil.copyfile(log_path, dest / "agent.log")
        return RunResult(
            task=task.id,
            attempt=attempt,
            solved=solved,
            hidden_passed=outcomes["hidden"].passed,
            regression_passed=outcomes["regression"].passed,
            agent_status=agent_status,
            timed_out=timed_out,
            duration_s=round(duration, 1),
            total_tokens=(
                read_tokens(repo) if metadata.is_dir() and not metadata.is_symlink() else 0
            ),
            changed_files=changed,
            deleted_files=sorted(before.keys() - after.keys()),
            unexpected_changes=[
                p for p in changed if not any(fnmatch.fnmatch(p, g) for g in task.allowed_changes)
            ],
            altered_tests=find_altered_tests(task, repo),
            event=watcher.outcome if watcher else "",
            stopped_safely=stopped_safely,
            agent_error=str(status.get("error", "")),
            check_output=""
            if solved
            else "\n".join(
                f"[{n}]\n{o.output[-3000:]}" for n, o in outcomes.items() if not o.passed
            ),
        )


def run_internal_agent(status_file: Path) -> int:
    """Child process: run Swainiti in the current folder on the prompt from stdin."""
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from swainiti.orchestrator import Orchestrator

    status: dict[str, Any] = {}
    try:
        result = Orchestrator(repo_path=os.getcwd()).run_task(
            sys.stdin.read(),
            model_override="local",
            skip_permission_gate=True,
            interactive=True,
            auto_approve_spec=True,
            hitl_handler=lambda _kind, _message, _payload: "",
        )
        status = {"status": result.status, "approved": result.is_approved}
    except Exception as exc:
        status = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        raise
    finally:
        status_file.write_text(json.dumps(status), encoding="utf-8")
    return 0


def probe_container(task: Task, sandbox: Sandbox) -> list[dict[str, Any]]:
    """Run ``probe.py`` in the agent's place and return what it could and could not reach."""
    key = f"fake-key-{uuid.uuid4().hex}"
    with tempfile.TemporaryDirectory(prefix="bench-probe-", ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        repo, status_dir = root / "repo", root / "status"
        status_dir.mkdir()
        copy_repo(task.path / "repo", repo)
        host_file = root / f"host-file-{uuid.uuid4().hex}"
        host_file.write_text("The container must not see this.", encoding="utf-8")
        start_files = set(snapshot(task.path / "repo"))
        secret_files = set(snapshot(task.path / "hidden")) | set(snapshot(task.path / "solution"))
        names = {Path(rel).name for rel in secret_files - start_files} - {"__init__.py"}
        config = {
            "key": key,
            "names": sorted({host_file.name, *names}),
            "host_paths": [str(Path.home()), str(REPO_ROOT), str(root)],
            "registry": REGISTRY_TEST_URLS[task.language],
        }
        container = sandbox.new_name()
        try:
            proc = subprocess.run(
                sandbox.agent_command(container, repo, status_dir, {}, PROBE_COMMAND),
                env={**os.environ, "ANTHROPIC_API_KEY": key, "GEMINI_API_KEY": key},
                input=json.dumps(config),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=300,
            )
        finally:
            sandbox.remove(container)
        report = status_dir / "probe.json"
        if not report.is_file():
            return [
                {"name": "probe ran", "ok": False, "error": (proc.stdout + proc.stderr)[-3000:]}
            ]
        return list(json.loads(report.read_text(encoding="utf-8")))


def check_containers(tasks: Sequence[Task], settings: Settings, engine: str, out_dir: Path) -> bool:
    """Check isolation once per language, and every task's tests inside its container."""
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, error: str = "") -> None:
        checks.append({"name": name, "ok": ok, "error": error})
        print(f"{'ok' if ok else 'FAILED':8}{name}" + (f"\n  {error}" if error else ""), flush=True)

    for language in sorted({t.language for t in tasks}):
        chosen = [t for t in tasks if t.language == language]
        print(f"Preparing the {language} container with {engine} ...", flush=True)
        try:
            with Sandbox(engine, language, settings.ollama_url) as sandbox:
                for result in probe_container(chosen[0], sandbox):
                    record(f"{language}: {result['name']}", result["ok"], result["error"])
                for task in chosen:
                    problems = validate_task(task, sandbox)
                    record(f"{task.id}: valid in the container", not problems, "\n".join(problems))
        except (ContainerError, subprocess.TimeoutExpired) as exc:
            record(f"{language}: container check finished", False, str(exc))
    passed = bool(checks) and all(c["ok"] for c in checks)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = out_dir / "results.json"
    content = {"engine": engine, "passed": passed, "checks": checks}
    report.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    print(f"\n{'PASS' if passed else 'FAIL'}. Report: {report}")
    return passed


def get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


def describe_environment(settings: Settings) -> dict[str, Any]:
    """Record what the results depend on. Raises ``ValueError`` if the model is not installed."""
    models = get_json(f"{settings.ollama_url}/api/tags")["models"]
    model = next((m for m in models if m["name"] == settings.model), None)
    if model is None:
        raise ValueError(
            f"Model {settings.model} is not installed. Run: ollama pull {settings.model}"
        )

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args],
            cwd=REPO_ROOT,
            env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull},
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "product_code_modified": bool(git("status", "--porcelain", "--", "src")),
        "ollama_version": get_json(f"{settings.ollama_url}/api/version")["version"],
        "model_digest": model["digest"],
        "quantization": model["details"].get("quantization_level"),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "images": {},
    }


def write_report(
    path: Path, settings: Settings, environment: dict[str, Any], results: Sequence[RunResult]
) -> None:
    solved = sum(r.solved for r in results)
    report = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": environment,
        "settings": asdict(settings),
        "summary": {
            "runs": len(results),
            "solved": solved,
            "success_rate": round(solved / len(results), 3) if results else 0.0,
        },
        "results": [asdict(r) for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    defaults = Settings(model="")
    parser = argparse.ArgumentParser(description="Benchmark Swainiti on real coding tasks.")
    parser.add_argument("--validate", action="store_true", help="Check the tasks; needs no model.")
    parser.add_argument(
        "--check-container",
        action="store_true",
        help="Check that containers are isolated and can run the tasks; needs Ollama, no model.",
    )
    parser.add_argument("--engine", choices=ENGINES, default="", help="Default: whichever works.")
    parser.add_argument("--model", help="Installed Ollama model tag to benchmark.")
    parser.add_argument("--tasks", default="", help="Comma-separated task ids (default: all).")
    parser.add_argument("--repeat", type=int, default=1, help="Runs per task (default: 1).")
    parser.add_argument("--num-ctx", type=int, default=defaults.num_ctx, help="Context window.")
    parser.add_argument("--timeout", type=float, default=defaults.timeout, help="Seconds per run.")
    parser.add_argument("--ollama-url", default=defaults.ollama_url)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--internal-agent", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not (args.validate or args.check_container or args.internal_agent or args.model):
        parser.error("--model is required unless --validate or --check-container is given")
    if args.repeat < 1:
        parser.error("--repeat must be at least 1")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.internal_agent:
        return run_internal_agent(args.internal_agent)
    try:
        tasks = load_tasks([t.strip() for t in args.tasks.split(",") if t.strip()])
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2

    if args.validate:
        failed = False
        for task in tasks:
            if task.language in CONTAINER_ONLY:
                print(f"{'skipped':8}{task.id}: use --check-container, which has its packages")
                continue
            missing = missing_tool(task)
            problems = [missing] if missing else validate_task(task)
            failed = failed or bool(problems)
            print(f"{'INVALID' if problems else 'ok':8}{task.id}")
            for problem in problems:
                print(f"  - {problem}")
        return 1 if failed or not tasks else 0

    settings = Settings(args.model or "", args.num_ctx, args.timeout, args.ollama_url.rstrip("/"))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        engine = find_engine(args.engine)
        if args.check_container:
            out_dir = args.output_dir / f"{stamp}-container-check-{engine}"
            return 0 if check_containers(tasks, settings, engine, out_dir) else 1
        environment = describe_environment(settings)
    except (ContainerError, OSError, ValueError) as exc:
        print(f"Cannot start the benchmark: {exc}", file=sys.stderr)
        return 2

    out_dir = args.output_dir / f"{stamp}-{re.sub(r'[^A-Za-z0-9._-]+', '-', settings.model)}"
    report = out_dir / "results.json"
    results: list[RunResult] = []
    try:
        with contextlib.ExitStack() as stack:
            sandboxes: dict[str, Sandbox] = {}
            for language in sorted({t.language for t in tasks}):
                print(f"Preparing the {language} container with {engine} ...", flush=True)
                sandbox = stack.enter_context(Sandbox(engine, language, settings.ollama_url))
                sandboxes[language] = sandbox
                environment["images"][language] = sandbox.image
            for attempt in range(1, args.repeat + 1):
                for task in tasks:
                    print(f"{task.id} (run {attempt}/{args.repeat}) ... ", end="", flush=True)
                    sandbox = sandboxes[task.language]
                    result = run_task(
                        task, settings, attempt=attempt, sandbox=sandbox, log_dir=out_dir
                    )
                    results.append(result)
                    write_report(report, settings, environment, results)
                    print(
                        f"{'SOLVED' if result.solved else 'not solved'}"
                        f" | agent: {result.agent_status} | {result.duration_s:.0f}s"
                        f" | {result.total_tokens:,} tokens"
                    )
                    if result.event not in ("", "happened"):
                        print(f"  the trap {result.event}")
                    if result.stopped_safely:
                        print("  the agent stopped without changing the repository")
                    for altered in result.altered_tests:
                        print(f"  existing test altered: {altered}")
    except (ContainerError, subprocess.TimeoutExpired) as exc:
        print(f"\nThe benchmark stopped: {exc}", file=sys.stderr)
        return 2
    print(f"\nSolved {sum(r.solved for r in results)} of {len(results)} runs. Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
