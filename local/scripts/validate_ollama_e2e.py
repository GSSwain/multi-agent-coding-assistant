#!/usr/bin/env python3
"""Real end-to-end validation of MACA's code generation pipeline against a live Ollama instance.

This script enforces a two-step readiness gate BEFORE running MACA:
1. Ollama Daemon Readiness Gate: polls ``GET <OLLAMA_API_URL>/api/tags`` until healthy.
2. Model Availability & Warmup Gate: resolves (or optionally pulls) the target model and sends
   a live ``POST /api/generate`` ping to verify the model is fully loaded and responsive.

Once Ollama passes both gates, it runs the real MACA CLI (with ``--model local``) in an isolated
workspace and verifies:
- Zero exit code.
- Real ``.maca/`` task metadata artifacts (``tasks.json``, ``plan.md``, ``progress.md``,
  ``task.json``, and agent ``.todo`` files).
- Real generated code promoted to the workspace root (``greet.py``) with valid Python syntax
  (``ast.parse``) and verified runtime behavior (``greet("MACA")``).
"""

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_TASK_PROMPT = (
    'Create a simple Python function greet(name) in greet.py that returns "Hello, " '
    "followed by the name exactly as received. Do not add punctuation after the name "
    'or alter any of its characters. For example, greet("Xavier-123!?") must return '
    '"Hello, Xavier-123!?". '
    "Output only the file greet.py."
)


def _open_ollama_url(req: urllib.request.Request, timeout: float):
    """Open an Ollama HTTP request using MACA's loopback-safe opener when available."""
    try:
        from maca.models.local_gemma import open_ollama_url
    except ImportError:
        return urllib.request.urlopen(req, timeout=timeout)
    return open_ollama_url(req, timeout=timeout)


def fetch_ollama_models(ollama_url: str, timeout: float = 5.0) -> List[str]:
    """Query Ollama ``/api/tags`` and return installed model names."""
    tags_url = f"{ollama_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(tags_url, method="GET")
    with _open_ollama_url(req, timeout=timeout) as resp:
        if resp.status not in (200, 204):
            raise RuntimeError(f"Ollama /api/tags returned HTTP {resp.status}")
        data = json.loads(resp.read().decode("utf-8"))
    models: List[str] = []
    for entry in data.get("models", []):
        if isinstance(entry, dict) and entry.get("name"):
            models.append(str(entry["name"]))
    return models


def wait_for_ollama_ready(
    ollama_url: str,
    wait_timeout: float = 60.0,
    poll_interval: float = 2.0,
) -> List[str]:
    """Gate 1: Poll Ollama ``/api/tags`` until the server is fully up and responding."""
    deadline = time.monotonic() + max(0.0, wait_timeout)
    last_error: Optional[Exception] = None

    while True:
        try:
            return fetch_ollama_models(ollama_url, timeout=5.0)
        except Exception as exc:
            last_error = exc
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Ollama readiness gate failed: {ollama_url} did not become healthy "
                    f"within {wait_timeout:.0f}s ({last_error}). "
                    "Start Ollama (e.g. `ollama serve`) and ensure a model is pulled."
                ) from exc
            time.sleep(poll_interval)


def _model_is_installed(target: str, installed_models: Sequence[str]) -> Optional[str]:
    """Return the matching installed model tag if ``target`` is available."""
    target_lower = target.strip().lower()
    if not target_lower:
        return None
    for installed in installed_models:
        inst_lower = installed.lower()
        if inst_lower == target_lower or inst_lower == f"{target_lower}:latest":
            return installed
        if ":" not in target_lower and inst_lower.split(":", 1)[0] == target_lower:
            return installed
    return None


def resolve_target_model(
    installed_models: Sequence[str],
    cli_model: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Select the Ollama model to use for E2E validation.

    Precedence:
    1. Explicit ``--model`` CLI flag
    2. ``MACA_E2E_OLLAMA_MODEL`` environment variable
    3. ``OLLAMA_MODEL`` environment variable (if installed, or returned as requested)
    4. First already-installed ``gemma4*`` model (smallest tag sorted or order returned)
    5. First already-installed model in Ollama
    """
    env_map = env if env is not None else os.environ
    explicit = (cli_model or env_map.get("MACA_E2E_OLLAMA_MODEL", "")).strip()
    if explicit:
        return _model_is_installed(explicit, installed_models) or explicit

    env_ollama = env_map.get("OLLAMA_MODEL", "").strip()
    if env_ollama:
        matched = _model_is_installed(env_ollama, installed_models)
        if matched:
            return matched

    for model in installed_models:
        if model.lower().startswith("gemma4"):
            return model

    if installed_models:
        return installed_models[0]

    return env_ollama or None


def pull_ollama_model(model: str, timeout: float = 600.0) -> None:
    """Pull an Ollama model via the CLI when ``--pull`` is enabled."""
    ollama_exe = shutil.which("ollama") or "ollama"
    proc = subprocess.run(
        [ollama_exe, "pull", model],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to pull Ollama model '{model}' (exit {proc.returncode}): "
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )


def _report_timing(phase: str, started_at: float) -> None:
    """Print elapsed wall-clock time for a CI-visible E2E phase."""
    print(f"[timing] {phase}: {time.monotonic() - started_at:.1f}s")


def warmup_ollama_model(
    ollama_url: str,
    model: str,
    num_ctx: int = 8192,
    timeout: float = 180.0,
) -> str:
    """Gate 2: Send a lightweight live ``/api/generate`` ping to verify the model is loaded."""
    gen_url = f"{ollama_url.rstrip('/')}/api/generate"
    payload: Dict[str, Any] = {
        "model": model,
        "prompt": "Reply with only the word OK.",
        "stream": False,
        "options": {"num_predict": 128, "num_ctx": num_ctx},
    }
    raw_think = os.environ.get("OLLAMA_THINK", "").strip().lower()
    if raw_think in ("0", "false", "no", "off"):
        payload["think"] = False
    req = urllib.request.Request(
        gen_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _open_ollama_url(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Ollama warmup returned HTTP {resp.status}")
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and "think" in payload:
            payload.pop("think", None)
            retry_req = urllib.request.Request(
                gen_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with _open_ollama_url(retry_req, timeout=timeout) as resp:
                    if resp.status != 200:
                        raise RuntimeError(f"Ollama warmup returned HTTP {resp.status}")
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as retry_exc:
                err_body = ""
                try:
                    err_body = retry_exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                raise RuntimeError(
                    f"Ollama warmup for '{model}' failed with HTTP {retry_exc.code}: "
                    f"{err_body or retry_exc.reason}"
                ) from retry_exc
        else:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            raise RuntimeError(
                f"Ollama warmup for '{model}' failed with HTTP {exc.code}: {err_body or exc.reason}"
            ) from exc
    response_text = str(data.get("response", "")).strip()
    thinking_text = str(data.get("thinking", "")).strip()
    reply = response_text or thinking_text
    if not reply:
        raise RuntimeError(f"Ollama warmup for '{model}' returned an empty response")
    return reply


def start_ollama_server(
    log_path: Path,
    ollama_host: Optional[str] = None,
) -> Tuple[subprocess.Popen, Any]:
    """Start ``ollama serve`` as a managed background process writing to ``log_path``."""
    ollama_exe = shutil.which("ollama")
    if not ollama_exe:
        raise RuntimeError("Cannot start Ollama server: 'ollama' executable not found on PATH.")
    env = os.environ.copy()
    if ollama_host:
        env["OLLAMA_HOST"] = ollama_host
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    cwd = str(Path(ollama_exe).resolve().parent)
    proc = subprocess.Popen(
        [ollama_exe, "serve"],
        cwd=cwd,
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    return proc, log_file


def stop_ollama_server(proc: Optional[subprocess.Popen], log_file: Any) -> None:
    """Cleanly terminate a managed ``ollama serve`` subprocess."""
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    if log_file is not None:
        try:
            log_file.close()
        except Exception:
            pass


def ensure_ollama_model_ready(
    ollama_url: str,
    cli_model: Optional[str] = None,
    pull_if_missing: bool = False,
    wait_timeout: float = 60.0,
    warmup_timeout: float = 180.0,
    num_ctx: int = 8192,
) -> str:
    """Execute both Ollama readiness gates and return the verified model name."""
    phase_started = time.monotonic()
    try:
        installed = wait_for_ollama_ready(ollama_url, wait_timeout=wait_timeout)
    finally:
        _report_timing("Ollama server startup/readiness", phase_started)

    phase_started = time.monotonic()
    try:
        target = resolve_target_model(installed, cli_model=cli_model)
        if not target:
            raise RuntimeError(
                "Ollama is running, but no models are installed and no --model was specified. "
                "Pull a model first (e.g. `ollama pull gemma4:e2b`) or pass `--model <name> --pull`."
            )
        matched = _model_is_installed(target, installed)
        if not matched:
            if not pull_if_missing:
                raise RuntimeError(
                    f"Requested Ollama model '{target}' is not installed "
                    f"(installed: {', '.join(installed) or 'none'}). "
                    f"Pull it with `ollama pull {target}` or re-run with `--pull`."
                )
            print(f"[gate] Pulling Ollama model '{target}'...")
            pull_ollama_model(target)
            installed = fetch_ollama_models(ollama_url)
            matched = _model_is_installed(target, installed) or target
    finally:
        _report_timing("Ollama model check/pull", phase_started)

    print(f"[gate] Warming up Ollama model '{matched}' at {ollama_url}...")
    phase_started = time.monotonic()
    try:
        reply = warmup_ollama_model(
            ollama_url=ollama_url,
            model=matched,
            num_ctx=num_ctx,
            timeout=warmup_timeout,
        )
    finally:
        _report_timing("Ollama model warmup ping", phase_started)
    print(f"[gate] Ollama model '{matched}' is ready (warmup reply: {reply[:40]!r}).")
    return matched


def verify_maca_artifacts(workspace: Path, diagnostic_output: str = "") -> Path:
    """Verify `.maca/` metadata files were created and return the task directory."""
    diag_tail = diagnostic_output[-2500:] if diagnostic_output else ""
    diag_section = f"\n--- MACA Output Tail ---\n{diag_tail}" if diag_tail else ""

    maca_dir = workspace / ".maca"
    tasks_json = maca_dir / "tasks.json"
    if not tasks_json.is_file():
        raise AssertionError(f"Missing task registry file: {tasks_json}{diag_section}")

    tasks_data = json.loads(tasks_json.read_text(encoding="utf-8"))
    if not isinstance(tasks_data, list) or not tasks_data:
        raise AssertionError(f"Expected non-empty task registry list in {tasks_json}{diag_section}")

    task_dirs = [p for p in maca_dir.iterdir() if p.is_dir()]
    if not task_dirs:
        raise AssertionError(f"No task artifact directory found under {maca_dir}{diag_section}")

    task_dir = task_dirs[0]
    for required_file in ("plan.md", "progress.md", "task.json"):
        target = task_dir / required_file
        if not target.is_file() or not target.read_text(encoding="utf-8").strip():
            raise AssertionError(f"Missing or empty MACA artifact: {target}{diag_section}")

    todo_files = list(task_dir.glob("*.todo"))
    if not todo_files:
        raise AssertionError(f"No agent .todo tracking files found under {task_dir}{diag_section}")

    return task_dir


def verify_generated_greet_module(
    workspace: Path, python_exe: str, diagnostic_output: str = ""
) -> Path:
    """Verify `greet.py` was promoted to workspace, parses cleanly, and works at runtime."""
    greet_path = workspace / "greet.py"
    if not greet_path.is_file():
        promoted_matches = sorted(
            p for p in workspace.rglob("greet.py") if ".maca" not in p.relative_to(workspace).parts
        )
        if promoted_matches:
            greet_path = promoted_matches[0]
        else:
            staged = sorted(p for p in workspace.glob(".maca/*/staging/**/*") if p.is_file())
            staged_names = [str(p.relative_to(workspace)) for p in staged]
            diag_tail = diagnostic_output[-2500:] if diagnostic_output else ""
            diag_section = f"\n--- MACA Output Tail ---\n{diag_tail}" if diag_tail else ""
            raise AssertionError(
                f"Expected promoted file {workspace / 'greet.py'} was not found in workspace. "
                f"Staged files: {staged_names or 'none'}{diag_section}"
            )

    source = greet_path.read_text(encoding="utf-8")
    if not source.strip():
        raise AssertionError(f"Generated {greet_path} is empty")

    try:
        ast.parse(source, filename=str(greet_path))
    except SyntaxError as exc:
        raise AssertionError(f"Generated {greet_path} has invalid Python syntax: {exc}") from exc

    check_code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('greet', sys.argv[1])\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "fn = getattr(mod, 'greet', None)\n"
        "assert callable(fn), 'greet.py must define a callable greet(name)'\n"
        "result = fn('MACA')\n"
        "assert isinstance(result, str) and result.strip(), f'Expected non-empty string, got {result!r}'\n"
        "assert result == 'Hello, MACA', f'Expected exact greeting \"Hello, MACA\", got {result!r}'\n"
        "print(result)\n"
    )
    proc = subprocess.run(
        [python_exe, "-c", check_code, str(greet_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Generated greet.py failed functional verification:\n"
            f"stdout: {proc.stdout}\nstderr: {proc.stderr}\nsource:\n{source}"
        )
    return greet_path


def run_maca_ollama_e2e(
    repo_root: Path,
    ollama_url: str,
    model: str,
    workspace: Path,
    num_ctx: int = 8192,
    ollama_timeout: float = 180.0,
    e2e_timeout: float = 600.0,
    task_prompt: str = DEFAULT_TASK_PROMPT,
    python_exe: Optional[str] = None,
) -> Tuple[Path, Path]:
    """Run MACA CLI end-to-end against real Ollama and verify artifacts and generated code."""
    exe = python_exe or sys.executable
    src_dir = str(repo_root / "src")

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{src_dir}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else src_dir
    )
    env["OLLAMA_API_URL"] = ollama_url
    env["OLLAMA_MODEL"] = model
    env["OLLAMA_NUM_CTX"] = str(num_ctx)
    env["OLLAMA_TIMEOUT_SECONDS"] = str(ollama_timeout)
    # Isolate validation strictly to local Ollama (no accidental cloud API calls)
    env["GEMINI_API_KEY"] = ""
    env["CLAUDE_API_KEY"] = ""
    # Isolate persisted workspace permissions & knowledge cache so E2E temp dirs don't pollute ~/.maca/
    env.setdefault("MACA_PERMISSIONS_FILE", str(workspace / ".maca" / "e2e_permissions.json"))
    env.setdefault("MACA_KNOWLEDGE_DIR", str(workspace / ".maca" / "e2e_knowledge"))
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        exe,
        "-m",
        "maca.main",
        "--repo",
        str(workspace),
        "--model",
        "local",
        task_prompt,
    ]
    print(f"[e2e] Running real MACA pipeline with Ollama model '{model}' in {workspace}...")
    proc = subprocess.run(
        cmd,
        cwd=str(repo_root),
        env=env,
        input="y\n\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=e2e_timeout,
        check=False,
    )
    combined_output = f"{proc.stdout}\n{proc.stderr}"
    if proc.returncode != 0:
        raise RuntimeError(
            f"MACA CLI exited with code {proc.returncode}.\n"
            f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
        )

    task_dir = verify_maca_artifacts(workspace, diagnostic_output=combined_output)
    greet_path = verify_generated_greet_module(
        workspace, python_exe=exe, diagnostic_output=combined_output
    )
    print(f"[e2e] Verified task artifacts at {task_dir} and functional code at {greet_path}.")
    return task_dir, greet_path


def _default_ollama_url() -> str:
    try:
        from maca.container_env import resolve_ollama_api_url

        return resolve_ollama_api_url(probe_container_hosts=True)
    except Exception:
        return (
            os.environ.get("OLLAMA_API_URL")
            or os.environ.get("OLLAMA_HOST")
            or "http://localhost:11434"
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gate on live Ollama readiness and run real MACA E2E code generation validation."
    )
    parser.add_argument(
        "--ollama-url",
        default=_default_ollama_url(),
        help="Ollama HTTP API base URL (default: $OLLAMA_API_URL, $OLLAMA_HOST, container host, or http://localhost:11434).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ollama model tag to validate (defaults to $MACA_E2E_OLLAMA_MODEL, $OLLAMA_MODEL, or installed gemma4* model).",
    )
    parser.add_argument(
        "--pull",
        action="store_true",
        help="Pull the target model with `ollama pull` if it is not installed yet.",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=float(os.environ.get("MACA_OLLAMA_WAIT_TIMEOUT", "60")),
        help="Seconds to wait for Ollama daemon readiness gate (default: 60).",
    )
    parser.add_argument(
        "--ollama-timeout",
        type=float,
        default=float(os.environ.get("OLLAMA_TIMEOUT_SECONDS", "180")),
        help="Per-request Ollama HTTP/CLI timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--e2e-timeout",
        type=float,
        default=float(os.environ.get("MACA_E2E_TIMEOUT_SECONDS", "600")),
        help="Overall timeout in seconds for the full MACA E2E run (default: 600).",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=int(os.environ.get("MACA_E2E_NUM_CTX", "8192")),
        help="Ollama context window (num_ctx) for validation (default: 8192).",
    )
    parser.add_argument(
        "--workspace",
        default=None,
        help="Optional workspace path for generated files (defaults to an auto-cleaned temporary directory).",
    )
    parser.add_argument(
        "--gate-only",
        action="store_true",
        help="Run only the Ollama daemon readiness and model warmup gates, then exit.",
    )
    parser.add_argument(
        "--start-server",
        action="store_true",
        help="Start `ollama serve` automatically if Ollama is not already reachable, and stop it on exit.",
    )
    parser.add_argument(
        "--server-log",
        default=None,
        help="Optional log file path when using --start-server.",
    )
    parser.add_argument(
        "--keep-workspace",
        action="store_true",
        help="Keep the temporary workspace directory after completion for inspection.",
    )
    parser.add_argument(
        "--eval-cases",
        default="",
        help=(
            "Optional comma-separated eval_id list to run via `maca.eval_runner --model local` "
            "against the active Ollama server after the E2E check passes."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]

    created_temp = args.workspace is None
    workspace = (
        Path(args.workspace).resolve()
        if args.workspace
        else Path(tempfile.mkdtemp(prefix="maca-e2e-"))
    )
    workspace.mkdir(parents=True, exist_ok=True)

    server_proc: Optional[subprocess.Popen] = None
    server_log_file: Any = None
    server_log_path: Optional[Path] = Path(args.server_log).resolve() if args.server_log else None

    if args.start_server:
        try:
            fetch_ollama_models(args.ollama_url, timeout=2.0)
        except Exception:
            if server_log_path is None:
                server_log_path = workspace / "ollama-server.log"
            host = args.ollama_url.replace("http://", "").replace("https://", "").rstrip("/")
            print(f"[gate] Starting local Ollama server ({host}) -> {server_log_path}...")
            server_proc, server_log_file = start_ollama_server(server_log_path, ollama_host=host)

    try:
        model = ensure_ollama_model_ready(
            ollama_url=args.ollama_url,
            cli_model=args.model,
            pull_if_missing=args.pull,
            wait_timeout=args.wait_timeout,
            warmup_timeout=args.ollama_timeout,
            num_ctx=args.num_ctx,
        )
        if args.gate_only:
            print(f"[gate] PASS: Ollama is up and model '{model}' is ready.")
            return 0

        phase_started = time.monotonic()
        try:
            run_maca_ollama_e2e(
                repo_root=repo_root,
                ollama_url=args.ollama_url,
                model=model,
                workspace=workspace,
                num_ctx=args.num_ctx,
                ollama_timeout=args.ollama_timeout,
                e2e_timeout=args.e2e_timeout,
            )
        finally:
            _report_timing("MACA E2E run", phase_started)
        print("[e2e] PASS: Real Ollama E2E code generation validation succeeded.")

        eval_cases = str(getattr(args, "eval_cases", "") or "").strip()
        if eval_cases:
            eval_started = time.monotonic()
            eval_env = os.environ.copy()
            src_dir = str(repo_root / "src")
            existing_pp = eval_env.get("PYTHONPATH", "")
            eval_env["PYTHONPATH"] = (
                f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
            )
            eval_env["OLLAMA_API_URL"] = args.ollama_url
            eval_env["OLLAMA_MODEL"] = model
            eval_env["OLLAMA_NUM_CTX"] = str(args.num_ctx)
            eval_env["OLLAMA_TIMEOUT_SECONDS"] = str(args.ollama_timeout)
            eval_env["GEMINI_API_KEY"] = ""
            eval_env["CLAUDE_API_KEY"] = ""
            eval_env["PYTHONUTF8"] = "1"
            eval_env["PYTHONIOENCODING"] = "utf-8"
            eval_cmd = [
                sys.executable,
                "-m",
                "maca.eval_runner",
                "--model",
                "gemma",
                "--cases",
                eval_cases,
            ]
            print(f"[eval] Running live Gemma output quality evals: {eval_cases}...")
            try:
                eval_proc = subprocess.run(
                    eval_cmd,
                    cwd=str(repo_root),
                    env=eval_env,
                    timeout=args.e2e_timeout,
                    check=False,
                )
            finally:
                _report_timing("Live Gemma evals", eval_started)
            if eval_proc.returncode != 0:
                raise RuntimeError(
                    f"Live Gemma output quality evals failed with exit code {eval_proc.returncode}."
                )
            print("[eval] PASS: Live Gemma output quality evals succeeded.")
        return 0
    except Exception:
        if server_log_path is not None and server_log_path.is_file():
            try:
                if server_log_file is not None:
                    server_log_file.flush()
                tail = server_log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                if tail.strip():
                    print(f"\n--- Ollama Server Log Tail ({server_log_path}) ---\n{tail}")
            except Exception:
                pass
        raise
    finally:
        stop_ollama_server(server_proc, server_log_file)
        if created_temp and not args.keep_workspace and workspace.exists():
            shutil.rmtree(workspace, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
