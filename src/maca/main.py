import argparse
import os
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager
from typing import Iterator, Optional

# Inject package root directory to allow standalone execution
package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if package_root not in sys.path:
    sys.path.append(package_root)

from maca import maca_config as config  # noqa: E402
from maca.intent import INTENT_CONTINUE, IntentClassifier  # noqa: E402
from maca.orchestrator import Orchestrator  # noqa: E402
from maca.permissions import (  # noqa: E402
    grant_workspace_permission,
    has_workspace_permission,
)
from maca.rich_compat import Console, Panel, Prompt, Table  # noqa: E402
from maca.task_refiner import format_resume_command  # noqa: E402
from maca.tech_discovery import is_workspace_empty  # noqa: E402

console = Console()


def display_welcome(orch=None):
    welcome_text = (
        "[bold cyan]Welcome to the Multi-Agent Coding Assistant (MACA)![/bold cyan]\n"
        "MACA classifies your coding task complexity and routes it to the best model:\n"
        " - [bold green]Simple Complexity[/bold green] -> [bold cyan]Local Gemma[/bold cyan] (via Ollama)\n"
        " - [bold yellow]Medium Complexity[/bold yellow] -> [bold cyan]Google Gemini[/bold cyan] (via API)\n"
        " - [bold red]Complex / Very Complex Complexity[/bold red] -> [bold cyan]Anthropic Claude[/bold cyan] (via API)\n\n"
        "Type your task prompt directly, type [bold green]continue[/bold green] to resume a recent task, or use special slash commands:\n"
        " - [bold magenta]/exit[/bold magenta] or [bold magenta]/quit[/bold magenta]: Exit the assistant\n"
        " - [bold magenta]/status[/bold magenta]: Run live connection checks on all models\n"
        " - [bold magenta]/model <name>[/bold magenta]: Override default model (options: gemma, gemini, claude, auto)\n"
        " - [bold magenta]/clean[/bold magenta]: Clean up staging directories under .maca/\n"
        " - [bold magenta]/help[/bold magenta]: Show this help message"
    )
    console.print(
        Panel(
            welcome_text,
            title="[bold white]MACA CLI v1.0.0-alpha[/bold white]",
            border_style="cyan",
        )
    )

    if orch:
        print_backends_status(orch, run_handshakes=False)


def print_backends_status(orch, run_handshakes=False):
    title = (
        "Backend Connectivity (Live Handshakes)"
        if run_handshakes
        else "Backend Connectivity (Fast Check)"
    )
    with (
        console.status("[bold yellow]Checking backends...", spinner="dots")
        if run_handshakes
        else console.status("[bold yellow]Checking config...", spinner="dots")
    ):
        status_dict = orch.check_backends_status(run_handshakes=run_handshakes)

    table = Table(title=title)
    table.add_column("Backend Model", style="cyan")
    table.add_column("Connectivity Status", style="magenta")

    for name, stat in status_dict.items():
        style_color = "green" if "ONLINE" in stat or "CONFIGURED" in stat else "red"
        if "OFFLINE" in stat:
            style_color = "yellow"
        table.add_row(name, f"[{style_color}]{stat}[/{style_color}]")

    console.print(table)

    for name, stat in status_dict.items():
        if "CONNECTION FAILED" in stat:
            console.print(f"[bold red]Full Error for {name}:[/bold red]\n{stat}\n")


def contains_filename_or_project(prompt):
    prompt_lower = prompt.lower()

    extensions = [
        ".py",
        ".js",
        ".ts",
        ".html",
        ".css",
        ".json",
        ".md",
        ".sh",
        ".java",
        ".cpp",
        ".h",
        ".cs",
        ".go",
        ".rs",
        ".yml",
        ".yaml",
        ".txt",
    ]
    if any(ext in prompt_lower for ext in extensions):
        return True

    clean_prompt = (
        prompt_lower.replace(",", " ").replace(".", " ").replace("?", " ").replace("!", " ")
    )
    words = clean_prompt.split()
    keywords = {"file", "project", "folder", "directory", "repo", "repository"}
    if any(w in keywords for w in words):
        return True

    return False


def _apply_target_input(orch, task_description: str, target_input: str):
    """Resolve user-supplied target file or folder name.

    If target_input is a directory/folder path (no file extension), creates the folder
    and returns an Orchestrator scoped to that target directory.
    If target_input is a file name (has extension), appends (Target: <file>) to task_description.
    """
    target_clean = target_input.strip()
    if not target_clean:
        return orch, task_description

    _, ext = os.path.splitext(target_clean.rstrip("/\\"))
    is_dir_target = (
        not ext
        or target_clean.endswith(("/", "\\"))
        or os.path.isdir(os.path.abspath(os.path.join(orch.repo_path, target_clean)))
    )
    if is_dir_target:
        target_norm = target_clean.replace("\\", os.sep)
        if os.path.isabs(target_norm) or target_clean.startswith(("./", "../", ".\\", "..\\")):
            new_repo_path = os.path.abspath(target_norm)
        else:
            new_repo_path = os.path.abspath(os.path.join(orch.repo_path, target_norm))
        os.makedirs(new_repo_path, exist_ok=True)
        return (
            Orchestrator(new_repo_path, allowed_directory=orch.allowed_directory),
            task_description,
        )

    return orch, f"{task_description} (Target: {target_clean})"


def parse_interactive_command(prompt, parser):
    """Parse a full command line if pasted/entered into the interactive prompt.
    Returns (task_description, model_override, is_command_line) or (None, None, False)
    """
    import shlex

    prompt_stripped = prompt.strip()

    prefixes = (
        "maca ",
        "./maca ",
        ".\\maca ",
        "maca.exe ",
        ".\\maca.exe ",
        "python ",
        "python3 ",
        "python.exe ",
        "py ",
    )
    prompt_lower = prompt_stripped.lower()
    starts_with_prefix = any(prompt_lower.startswith(p) for p in prefixes)

    if not starts_with_prefix:
        return None, None, False

    try:
        posix_mode = os.name != "nt"
        tokens = shlex.split(prompt_stripped, posix=posix_mode)
        if not posix_mode:
            tokens = [
                t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in ('"', "'") else t
                for t in tokens
            ]
    except Exception:
        return None, None, False

    if not tokens:
        return None, None, False

    start_idx = 0
    cmd_lower = tokens[0].lower()
    if cmd_lower in ("python", "python3", "python.exe", "python3.exe", "py"):
        idx = 1
        if cmd_lower == "py" and len(tokens) > idx and tokens[idx].startswith("-3"):
            idx += 1
        if len(tokens) > idx + 1 and tokens[idx] == "-m" and "maca" in tokens[idx + 1]:
            start_idx = idx + 2
        elif len(tokens) > idx and (
            tokens[idx].endswith(".py") or "main.py" in tokens[idx] or "maca" in tokens[idx]
        ):
            start_idx = idx + 1
        else:
            start_idx = idx
    elif "maca" in cmd_lower:
        start_idx = 1
    else:
        return None, None, False

    try:
        sub_args, unknown = parser.parse_known_args(tokens[start_idx:])
        return sub_args.task, sub_args.model, True
    except Exception:
        return None, None, False


def handle_continue_intent(orch: Orchestrator, model_override: Optional[str] = None) -> bool:
    """Identify recent task(s) in the working directory, confirm with the user, and resume."""
    candidates = orch.task_store.get_recent_candidates()
    if not candidates:
        console.print(
            "[bold yellow]No previous tasks found in this working directory to continue.[/bold yellow]"
        )
        return False

    if len(candidates) == 1:
        selected_task = candidates[0]
        console.print(
            Panel(
                f"[bold white]Task:[/bold white] {selected_task.get('task_description', '')}\n"
                f"[bold white]Stage:[/bold white] {selected_task.get('stage', 'unknown')} | "
                f"[bold white]Status:[/bold white] {selected_task.get('status', 'unknown')}\n"
                f"[bold white]Last Updated:[/bold white] {selected_task.get('updated_at', 'unknown')}",
                title="[bold cyan]Most Recent Task[/bold cyan]",
                border_style="cyan",
            )
        )
        confirm = Prompt.ask(
            "[bold yellow]Continue this task? (y/n)[/bold yellow]",
            choices=["y", "n"],
            default="y",
        )
        if confirm.strip().lower() != "y":
            console.print("[bold yellow]Continue cancelled.[/bold yellow]")
            return False
    else:
        table = Table(title="Recent Tasks in This Working Directory")
        table.add_column("#", style="cyan")
        table.add_column("Task", style="white")
        table.add_column("Stage", style="yellow")
        table.add_column("Status", style="magenta")
        table.add_column("Last Updated", style="green")

        for idx, task in enumerate(candidates, start=1):
            table.add_row(
                str(idx),
                str(task.get("task_description", "")),
                str(task.get("stage", "unknown")),
                str(task.get("status", "unknown")),
                str(task.get("updated_at", "unknown")),
            )

        console.print(table)
        valid_choices = [str(i) for i in range(1, len(candidates) + 1)] + ["cancel"]
        choice = Prompt.ask(
            "[bold yellow]Multiple recent tasks found. Which task do you want to continue? (enter number or 'cancel')[/bold yellow]",
            choices=valid_choices,
            default="1",
        )
        if choice.strip().lower() == "cancel":
            console.print("[bold yellow]Continue cancelled.[/bold yellow]")
            return False
        selected_task = candidates[int(choice) - 1]

    orch.resume_task(selected_task, model_override=model_override)
    return True


def _configure_utf8_console() -> None:
    """Ensure stdout/stderr use UTF-8 on platforms with legacy default encodings."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _ensure_workspace_permission(repo_path: str) -> bool:
    """Verify or prompt for workspace access permission, persisting approval on consent."""
    if has_workspace_permission(repo_path):
        console.print("[bold green]✓ Permission already granted for this path.[/bold green]")
        return True

    try:
        confirm = Prompt.ask(
            "[bold yellow]Do you grant MACA permission to access and modify files in this path? (y/n)[/bold yellow]",
            choices=["y", "n"],
            default="y",
        )
        if confirm.lower() != "y":
            console.print("[bold red]Access denied by user. Safe exit.[/bold red]")
            return False
    except (KeyboardInterrupt, EOFError):
        console.print("\n[bold red]Safe exit.[/bold red]")
        return False

    try:
        grant_workspace_permission(repo_path)
    except OSError as exc:
        console.print(
            f"[bold yellow]Warning: could not persist workspace permission ({exc}).[/bold yellow]"
        )
    return True


def launch_adk_web_ui(
    repo_path: str,
    allowed_directory: Optional[str] = None,
    port: int = 8000,
) -> int:
    """Launch ADK 2's local Web UI for interactive tracing, graph inspection, and debugging."""
    agents_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env["MACA_REPO_PATH"] = os.path.abspath(repo_path)
    if allowed_directory:
        env["MACA_ALLOWED_DIR"] = allowed_directory

    console.print(
        Panel(
            f"[bold cyan]Starting Google ADK 2 Local Dev UI[/bold cyan]\n"
            f"URL: [bold green]http://127.0.0.1:{port}[/bold green] (select agent [bold]maca[/bold])\n"
            f"Target Workspace: {os.path.abspath(repo_path)}\n"
            f"Trace DB: {os.path.join(os.path.abspath(repo_path), '.maca', 'traces.db')}",
            title="[bold white]MACA ADK 2 Local UI[/bold white]",
            border_style="cyan",
        )
    )
    cmd = [sys.executable, "-m", "google.adk.cli", "web", "--port", str(port), agents_dir]
    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-Agent Coding Assistant (MACA)")
    parser.add_argument("task", nargs="?", default=None, help="The coding task description")
    parser.add_argument("--repo", default=".", help="Target repository directory path")
    parser.add_argument(
        "--allowed-dir",
        default=None,
        help="Directory within repo allowed for reading context (workspace repo path is what can be modified)",
    )
    parser.add_argument(
        "--model",
        default=None,
        choices=["gemma", "gemini", "claude"],
        help="Force a specific model",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean up .maca/ staging and task metadata directories",
    )
    parser.add_argument(
        "--resume",
        default=None,
        metavar="TASK_ID",
        help="Resume a specific conversation/task directly by its ID",
    )
    parser.add_argument(
        "--ui",
        action="store_true",
        help="Launch the ADK 2 local Web UI for interactive tracing, graph visualization, and debugging",
    )
    parser.add_argument(
        "--ui-port",
        type=int,
        default=8000,
        help="Port for the ADK 2 local Web UI when --ui is specified (default: 8000)",
    )
    return parser


def _verify_sandbox_access(repo_path: str) -> None:
    """Verify read/write access on repo_path; fall back to read-only dry-run mode on failure."""
    try:
        os.makedirs(repo_path, exist_ok=True)
        os.listdir(repo_path)
        test_file = os.path.join(repo_path, ".maca_sandbox_test")
        with open(test_file, "w", encoding="utf-8") as f:
            f.write("test")
        os.remove(test_file)
        console.print(
            "[bold green]✓ Sandbox check: Read/Write access verified successfully.[/bold green]\n"
        )
    except Exception as exc:
        config.SANDBOX_READ_ONLY = True
        console.print(
            f"[bold red]Sandbox Alert: Target directory is restricted or read-only ({exc}).[/bold red]\n"
            "[bold yellow]MACA will run safely in Dry-Run mode (code will be generated and previewed, but not written to disk).[/bold yellow]\n"
        )


@contextmanager
def _sigterm_as_keyboard_interrupt() -> Iterator[None]:
    """Convert SIGTERM into KeyboardInterrupt on main thread so tasks checkpoint & print resume info."""
    if not hasattr(signal, "SIGTERM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt("Task terminated via SIGTERM")

    prev_handler = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
        yield
    finally:
        try:
            signal.signal(signal.SIGTERM, prev_handler)
        except Exception:
            pass


def resume_task_by_id(
    orch: Orchestrator,
    task_id: str,
    model_override: Optional[str] = None,
) -> bool:
    """Look up a conversation/task by ID and resume it directly."""
    record = orch.task_store.get_task_by_id(task_id)
    if record is None:
        console.print(
            f"[bold red]No conversation/task found matching ID '{task_id}' in {orch.repo_path}.[/bold red]"
        )
        return False
    with _sigterm_as_keyboard_interrupt():
        orch.resume_task(record, model_override=model_override)
    return True


def _execute_task_prompt(
    orch: Orchestrator,
    intent_classifier: IntentClassifier,
    task_description: str,
    model_override: Optional[str],
) -> None:
    """Route a task prompt to continue-resume or full workflow execution."""
    if intent_classifier.identify(task_description) == INTENT_CONTINUE:
        handle_continue_intent(orch, model_override=model_override)
        return

    active_orch = orch
    if is_workspace_empty(
        orch.repo_path, allowed_directory=orch.allowed_directory
    ) and not contains_filename_or_project(task_description):
        target = Prompt.ask(
            "[bold yellow]Current directory is empty and no file or directory was specified. "
            "Target file/folder name (or path to an existing project directory):[/bold yellow]"
        )
        active_orch, task_description = _apply_target_input(orch, task_description, target)

    with _sigterm_as_keyboard_interrupt():
        active_orch.run_task(task_description, model_override=model_override)


def _handle_slash_command(
    prompt: str,
    orch: Orchestrator,
    model_override: Optional[str],
) -> tuple[bool, Optional[str]]:
    """Execute an interactive slash command. Returns ``(should_exit, updated_model_override)``."""
    parts = prompt.strip().split()
    cmd = parts[0].lower()

    if cmd in ("/exit", "/quit"):
        console.print("[bold cyan]Goodbye![/bold cyan]")
        return True, model_override
    if cmd == "/help":
        display_welcome(orch)
        return False, model_override
    if cmd == "/status":
        print_backends_status(orch, run_handshakes=True)
        return False, model_override
    if cmd == "/clean":
        count, _ = orch.workspace.cleanup_tasks(staging_only=True)
        console.print(f"[bold green]✓ Cleaned {count} staging directories from .maca/[/bold green]")
        return False, model_override
    if cmd == "/model":
        if len(parts) <= 1:
            console.print("[bold red]Usage: /model <gemma|gemini|claude|auto>[/bold red]")
            return False, model_override
        val = parts[1].lower()
        if val in ("gemma", "gemini", "claude"):
            console.print(f"[bold green]Model override set to {val.upper()}[/bold green]")
            return False, val
        if val == "auto":
            console.print(
                "[bold green]Model routing set to AUTO (based on complexity)[/bold green]"
            )
            return False, None
        console.print("[bold red]Invalid model. Options: gemma, gemini, claude, auto[/bold red]")
        return False, model_override

    console.print(f"[bold red]Unknown command: {cmd}[/bold red]")
    return False, model_override


def _run_interactive_repl(
    orch: Orchestrator,
    intent_classifier: IntentClassifier,
    parser: argparse.ArgumentParser,
    initial_model_override: Optional[str],
) -> None:
    """Run the interactive MACA console REPL loop."""
    display_welcome(orch)
    model_override = initial_model_override

    while True:
        try:
            model_indicator = f" ({model_override})" if model_override else " (auto)"
            prompt = Prompt.ask(f"[bold green]MACA{model_indicator} >[/bold green]")
            if not prompt.strip():
                continue

            if prompt.strip().startswith("/"):
                should_exit, model_override = _handle_slash_command(prompt, orch, model_override)
                if should_exit:
                    break
                continue

            sub_task, sub_model, is_cmd = parse_interactive_command(prompt, parser)
            if is_cmd:
                if not sub_task or not sub_task.strip():
                    console.print(
                        "[bold red]Error: No task description provided in command line.[/bold red]"
                    )
                    continue
                task_description = sub_task
                current_model_override = sub_model or model_override
            else:
                task_description = prompt
                current_model_override = model_override

            _execute_task_prompt(orch, intent_classifier, task_description, current_model_override)
        except (KeyboardInterrupt, EOFError):
            console.print("\n[bold cyan]Goodbye![/bold cyan]")
            break
        except Exception as exc:
            console.print(f"[bold red]Error processing request: {exc}[/bold red]")
            console.print("[yellow]Continuing session...[/yellow]")


def main():
    _configure_utf8_console()
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.ui:
        sys.exit(
            launch_adk_web_ui(
                repo_path=args.repo,
                allowed_directory=args.allowed_dir,
                port=args.ui_port,
            )
        )

    repo_path = os.path.abspath(args.repo)
    console.print(f"[bold cyan]Current Working Directory:[/bold cyan] {os.getcwd()}")
    console.print(f"[bold cyan]Target Repository Path:[/bold cyan] {repo_path}")

    if not _ensure_workspace_permission(repo_path):
        sys.exit(0)

    _verify_sandbox_access(repo_path)

    orch = Orchestrator(args.repo, allowed_directory=args.allowed_dir)
    intent_classifier = IntentClassifier()

    if args.clean:
        count, _ = orch.workspace.cleanup_tasks()
        console.print(
            f"[bold green]✓ Cleaned {count} task artifact directories from .maca/[/bold green]"
        )
        if not args.task and not args.resume:
            return

    if args.resume:
        try:
            resume_task_by_id(orch, args.resume, model_override=args.model)
        except KeyboardInterrupt:
            tasks = orch.task_store.load_tasks()
            tid = str(tasks[0].get("task_id") or args.resume) if tasks else args.resume
            orch.display.show_resume_hint(
                format_resume_command(tid, orch.repo_path),
                task_id=tid,
                reason="Task terminated",
            )
        except Exception as exc:
            console.print(f"[bold red]Error resuming task: {exc}[/bold red]")
        return

    if args.task:
        try:
            _execute_task_prompt(orch, intent_classifier, args.task, args.model)
        except KeyboardInterrupt:
            tasks = orch.task_store.load_tasks()
            if tasks:
                tid = str(tasks[0].get("task_id") or "")
                orch.display.show_resume_hint(
                    format_resume_command(tid, orch.repo_path),
                    task_id=tid,
                    reason="Task terminated",
                )
        except Exception as exc:
            console.print(f"[bold red]Error running task: {exc}[/bold red]")
        return

    _run_interactive_repl(orch, intent_classifier, parser, args.model)


if __name__ == "__main__":
    main()
