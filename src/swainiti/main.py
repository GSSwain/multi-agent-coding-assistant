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

from swainiti import swainiti_config as config  # noqa: E402
from swainiti.intent import INTENT_CONTINUE, IntentClassifier  # noqa: E402
from swainiti.local_model_selector import (  # noqa: E402
    NAMED_MODEL_OVERRIDES,
    SUPPORTED_LOCAL_FAMILIES,
    is_valid_model_override,
)
from swainiti.orchestrator import Orchestrator  # noqa: E402
from swainiti.permissions import (  # noqa: E402
    grant_workspace_permission,
    has_workspace_permission,
)
from swainiti.progress import parse_progress_mode  # noqa: E402
from swainiti.rich_compat import Console, Panel, Prompt, Table  # noqa: E402
from swainiti.task_refiner import TaskTerminatedInterrupt, format_resume_command  # noqa: E402
from swainiti.tech_discovery import is_workspace_empty  # noqa: E402
from swainiti.version import format_version_string, get_swainiti_version  # noqa: E402

console = Console()


def display_welcome(orch=None):
    welcome_text = (
        "[bold cyan]Welcome to the Swainiti![/bold cyan]\n"
        "Swainiti classifies your coding task complexity and routes it to the best model:\n"
        " - [bold green]Simple Complexity[/bold green] -> [bold cyan]Local LLM[/bold cyan] (via Ollama — auto-selects best local model)\n"
        " - [bold yellow]Medium Complexity[/bold yellow] -> [bold cyan]Google Gemini[/bold cyan] (via API)\n"
        " - [bold red]Complex / Very Complex Complexity[/bold red] -> [bold cyan]Anthropic Claude[/bold cyan] (via API)\n\n"
        "Type your task prompt directly, type [bold green]continue[/bold green] (or [bold green]continue <id>[/bold green]) to resume a previous conversation, or use special slash commands:\n"
        " - [bold magenta]/resume [id][/bold magenta] or [bold magenta]/continue [id][/bold magenta]: List previous conversations (10 per page) or resume by ID\n"
        " - [bold magenta]/exit[/bold magenta] or [bold magenta]/quit[/bold magenta]: Exit the assistant\n"
        " - [bold magenta]/status[/bold magenta]: Run live connection checks on all models\n"
        " - [bold magenta]/model <name>[/bold magenta]: Override default model "
        f"(options: {', '.join(NAMED_MODEL_OVERRIDES)}, auto, or any Ollama <model>:<tag> e.g. qwen4:35b-a3b)\n"
        " - [bold magenta]/progress <summarized|verbose>[/bold magenta]: Switch task progress reporting mode\n"
        " - [bold magenta]/clean[/bold magenta]: Clean up staging directories under .swainiti/\n"
        " - [bold magenta]/help[/bold magenta]: Show this help message"
    )
    console.print(
        Panel(
            welcome_text,
            title=f"[bold white]Swainiti CLI v{get_swainiti_version()}[/bold white]",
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
            Orchestrator(
                new_repo_path,
                allowed_directory=orch.allowed_directory,
                progress_mode=getattr(getattr(orch, "display", None), "progress_mode", None),
            ),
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
        "swainiti ",
        "./swainiti ",
        ".\\swainiti ",
        "swainiti.exe ",
        ".\\swainiti.exe ",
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
        if len(tokens) > idx + 1 and tokens[idx] == "-m" and "swainiti" in tokens[idx + 1]:
            start_idx = idx + 2
        elif len(tokens) > idx and (
            tokens[idx].endswith(".py") or "main.py" in tokens[idx] or "swainiti" in tokens[idx]
        ):
            start_idx = idx + 1
        else:
            start_idx = idx
    elif "swainiti" in cmd_lower:
        start_idx = 1
    else:
        return None, None, False

    try:
        sub_args, unknown = parser.parse_known_args(tokens[start_idx:])
        resolved_model = _resolve_cli_model_override(sub_args)
        if getattr(sub_args, "resume", None):
            return f"resume {sub_args.resume}", resolved_model, True
        raw_task = sub_args.task
        if isinstance(raw_task, list):
            joined = " ".join(str(t) for t in raw_task if str(t).strip()).strip()
            task_str: Optional[str] = joined or None
        else:
            task_str = raw_task
        return task_str, resolved_model, True
    except Exception:
        return None, None, False


def _truncate_cell(text: str, max_len: int = 64) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def handle_continue_intent(
    orch: Orchestrator,
    model_override: Optional[str] = None,
    *,
    target_id: Optional[str] = None,
    page_size: int = 10,
) -> bool:
    """List all previous conversations in reverse chronological order (paginated) and resume one.

    When ``target_id`` is provided, resumes that conversation directly by ID.
    """
    if target_id and str(target_id).strip():
        return resume_task_by_id(orch, str(target_id).strip(), model_override=model_override)

    all_tasks = orch.task_store.load_tasks()
    if not all_tasks:
        console.print(
            "[bold yellow]No previous conversations found in this working directory to continue.[/bold yellow]"
        )
        return False

    eff_page_size = max(1, int(page_size))
    total = len(all_tasks)
    total_pages = (total + eff_page_size - 1) // eff_page_size
    page = 1
    selected_task = None

    while selected_task is None:
        start_idx = (page - 1) * eff_page_size
        end_idx = min(start_idx + eff_page_size, total)
        page_items = all_tasks[start_idx:end_idx]

        table = Table(
            title=(
                f"Previous Conversations (Page {page}/{total_pages} — "
                f"showing {start_idx + 1}-{end_idx} of {total}, newest first)"
            )
        )
        table.add_column("#", style="cyan")
        table.add_column("ID", style="bold cyan")
        table.add_column("Task", style="white")
        table.add_column("Stage", style="yellow")
        table.add_column("Status", style="magenta")
        table.add_column("Last Updated", style="green")

        for offset, task in enumerate(page_items):
            row_num = start_idx + offset + 1
            table.add_row(
                str(row_num),
                str(task.get("task_id", "")),
                _truncate_cell(str(task.get("task_description", ""))),
                str(task.get("stage", "unknown")),
                str(task.get("status", "unknown")),
                str(task.get("updated_at", "unknown")),
            )

        console.print(table)

        nav_parts = [f"number ({start_idx + 1}-{end_idx}) or conversation ID"]
        if page < total_pages:
            nav_parts.append("'n' next")
        if page > 1:
            nav_parts.append("'p' prev")
        nav_parts.append("'cancel'")
        prompt_text = f"[bold yellow]Select conversation ({', '.join(nav_parts)})[/bold yellow]"

        try:
            raw_choice = str(Prompt.ask(prompt_text, default=str(start_idx + 1))).strip()
        except (KeyboardInterrupt, EOFError):
            console.print("[bold yellow]Continue cancelled.[/bold yellow]")
            return False

        choice_low = raw_choice.lower()
        if choice_low in ("cancel", "q", "quit", "exit"):
            console.print("[bold yellow]Continue cancelled.[/bold yellow]")
            return False
        if choice_low in ("n", "next"):
            if page < total_pages:
                page += 1
            else:
                console.print("[yellow]Already on the last page.[/yellow]")
            continue
        if choice_low in ("p", "prev", "previous"):
            if page > 1:
                page -= 1
            else:
                console.print("[yellow]Already on the first page.[/yellow]")
            continue

        if raw_choice.isdigit():
            idx = int(raw_choice)
            if 1 <= idx <= total:
                selected_task = all_tasks[idx - 1]
                break
            console.print(
                f"[bold red]Invalid selection '{raw_choice}'. Choose 1-{total}.[/bold red]"
            )
            continue

        matched = orch.task_store.get_task_by_id(raw_choice)
        if matched is not None:
            selected_task = matched
            break

        console.print(
            f"[bold red]Invalid selection '{raw_choice}'. Enter a row number, conversation ID, "
            "'n'/'p' to paginate, or 'cancel'.[/bold red]"
        )

    with _install_termination_signal_handlers():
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
            "[bold yellow]Do you grant Swainiti permission to access and modify files in this path? (y/n)[/bold yellow]",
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
    env["SWAINITI_REPO_PATH"] = os.path.abspath(repo_path)
    if allowed_directory:
        env["SWAINITI_ALLOWED_DIR"] = allowed_directory

    console.print(
        Panel(
            f"[bold cyan]Starting Google ADK 2 Local Dev UI[/bold cyan]\n"
            f"URL: [bold green]http://127.0.0.1:{port}[/bold green] (select agent [bold]swainiti[/bold])\n"
            f"Target Workspace: {os.path.abspath(repo_path)}\n"
            f"Trace DB: {os.path.join(os.path.abspath(repo_path), '.swainiti', 'traces.db')}",
            title="[bold white]Swainiti ADK 2 Local UI[/bold white]",
            border_style="cyan",
        )
    )
    cmd = [sys.executable, "-m", "google.adk.cli", "web", "--port", str(port), agents_dir]
    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


def _resolve_cli_model_override(args: argparse.Namespace) -> Optional[str]:
    """Combine ``--model`` and ``--family`` CLI options into a single model override."""
    override: Optional[str] = getattr(args, "model", None)
    family: Optional[str] = getattr(args, "family", None)
    if family:
        fam = str(family).strip().lower()
        if not override or override.lower() == "local":
            override = "local" if fam == "auto" else fam
    return override


def _parse_model_arg(value: str) -> str:
    cleaned = (value or "").strip()
    if is_valid_model_override(cleaned):
        return cleaned.lower() if ":" not in cleaned else cleaned
    raise argparse.ArgumentTypeError(
        f"Invalid model '{value}'. Choose {', '.join(NAMED_MODEL_OVERRIDES)}, "
        "or an explicit Ollama model tag (e.g. qwen4:35b-a3b)."
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Swainiti")
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=format_version_string(),
        help="Show Swainiti package version and exit",
    )
    parser.add_argument(
        "task",
        nargs="*",
        default=None,
        help="The coding task description (or 'continue [conversation_id]' / 'resume [conversation_id]')",
    )
    parser.add_argument("--repo", default=".", help="Target repository directory path")
    parser.add_argument(
        "--allowed-dir",
        default=None,
        help="Directory within repo allowed for reading context (workspace repo path is what can be modified)",
    )
    parser.add_argument(
        "--model",
        default=None,
        type=_parse_model_arg,
        help=(
            "Force a specific model backend ('local' auto-selects the latest best Ollama model; "
            f"use a family shortcut ({'/'.join(f for f in SUPPORTED_LOCAL_FAMILIES if f != 'auto')}), "
            "'gemini'/'claude' for cloud, or any specific Ollama tag like 'qwen4:35b-a3b' or 'gpt-oss:20b')"
        ),
    )
    parser.add_argument(
        "--family",
        default=None,
        choices=list(SUPPORTED_LOCAL_FAMILIES),
        help=(
            "Select a local Ollama open-weight model family "
            f"({', '.join(SUPPORTED_LOCAL_FAMILIES)}); shorthand for '--model <family>'."
        ),
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean up .swainiti/ staging and task metadata directories",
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
    parser.add_argument(
        "--progress",
        choices=["summarized", "summary", "verbose"],
        default=None,
        help=(
            "Progress update mode: 'summarized' (concise stage summaries + key decisions/blockers) "
            "or 'verbose' (full plans, specs, reports, and tables). Defaults to SWAINITI_PROGRESS_MODE or 'verbose'."
        ),
    )
    parser.add_argument(
        "--summarized",
        action="store_const",
        const="summarized",
        dest="progress",
        help="Shorthand for --progress summarized",
    )
    parser.add_argument(
        "--verbose",
        action="store_const",
        const="verbose",
        dest="progress",
        help="Shorthand for --progress verbose",
    )
    return parser


def _verify_sandbox_access(repo_path: str) -> None:
    """Verify read/write access on repo_path; fall back to read-only dry-run mode on failure."""
    try:
        os.makedirs(repo_path, exist_ok=True)
        os.listdir(repo_path)
        test_file = os.path.join(repo_path, ".swainiti_sandbox_test")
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
            "[bold yellow]Swainiti will run safely in Dry-Run mode (code will be generated and previewed, but not written to disk).[/bold yellow]\n"
        )


@contextmanager
def _install_termination_signal_handlers() -> Iterator[None]:
    """Convert SIGTERM/SIGHUP into TaskTerminatedInterrupt on main thread to checkpoint & print resume info."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    managed_signals = [
        sig for sig in (getattr(signal, "SIGTERM", None), getattr(signal, "SIGHUP", None)) if sig
    ]
    if not managed_signals:
        yield
        return

    def _handle_term(signum, _frame):
        raise TaskTerminatedInterrupt(f"Task terminated by signal {signum}")

    prev_handlers = {}
    try:
        for sig in managed_signals:
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _handle_term)
        yield
    finally:
        for sig, prev in prev_handlers.items():
            try:
                signal.signal(sig, prev)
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
            f"[bold red]No conversation/task found matching ID '{task_id}' in {orch.repo_path}.[/bold red]\n"
            "[yellow]Run 'swainiti continue' to browse available conversations.[/yellow]"
        )
        return False
    with _install_termination_signal_handlers():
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
        target_id = intent_classifier.extract_continue_task_id(task_description)
        handle_continue_intent(orch, model_override=model_override, target_id=target_id)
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

    with _install_termination_signal_handlers():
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
    if cmd in ("/resume", "/continue"):
        target_id = parts[1].strip() if len(parts) > 1 else None
        handle_continue_intent(orch, model_override=model_override, target_id=target_id)
        return False, model_override
    if cmd == "/clean":
        count, _ = orch.workspace.cleanup_tasks(staging_only=True)
        console.print(
            f"[bold green]✓ Cleaned {count} staging directories from .swainiti/[/bold green]"
        )
        return False, model_override
    if cmd == "/progress":
        display = getattr(orch, "display", None)
        if len(parts) <= 1:
            curr = getattr(display, "progress_mode", config.PROGRESS_MODE)
            console.print(
                f"[bold cyan]Current progress mode:[/bold cyan] [bold green]{curr}[/bold green] "
                "(usage: /progress <summarized|verbose>)"
            )
            return False, model_override
        try:
            updated = parse_progress_mode(parts[1], strict=True)
        except ValueError:
            console.print(
                "[bold red]Invalid progress mode. Choose 'summarized' or 'verbose'.[/bold red]"
            )
            return False, model_override
        if display is not None and hasattr(display, "set_progress_mode"):
            display.set_progress_mode(updated)
        console.print(f"[bold green]Progress mode set to {updated}[/bold green]")
        return False, model_override
    if cmd == "/model":
        if len(parts) <= 1:
            console.print(
                f"[bold red]Usage: /model <{'|'.join(NAMED_MODEL_OVERRIDES)}|auto|model:tag>[/bold red]"
            )
            return False, model_override
        raw_val = parts[1].strip()
        val_lower = raw_val.lower()
        if val_lower == "auto":
            console.print(
                "[bold green]Model routing set to AUTO (based on complexity)[/bold green]"
            )
            return False, None
        if is_valid_model_override(raw_val):
            selected = raw_val if ":" in raw_val else val_lower
            display_val = selected if ":" in selected else selected.upper()
            console.print(f"[bold green]Model override set to {display_val}[/bold green]")
            return False, selected
        console.print(
            f"[bold red]Invalid model. Options: {', '.join(NAMED_MODEL_OVERRIDES)}, auto, or an Ollama <model>:<tag>.[/bold red]"
        )
        return False, model_override

    console.print(f"[bold red]Unknown command: {cmd}[/bold red]")
    return False, model_override


def _run_interactive_repl(
    orch: Orchestrator,
    intent_classifier: IntentClassifier,
    parser: argparse.ArgumentParser,
    initial_model_override: Optional[str],
) -> None:
    """Run the interactive Swainiti console REPL loop."""
    display_welcome(orch)
    model_override = initial_model_override

    while True:
        try:
            model_indicator = f" ({model_override})" if model_override else " (auto)"
            prompt = Prompt.ask(f"[bold green]Swainiti{model_indicator} >[/bold green]")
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


def _warn_legacy_maca_dirs(repo_path: str) -> None:
    """Print a one-line notice if legacy ~/.maca or <repo>/.maca directories exist without .swainiti."""
    legacy_global = os.path.join(os.path.expanduser("~"), ".maca")
    new_global = os.path.join(os.path.expanduser("~"), ".swainiti")
    if os.path.isdir(legacy_global) and not os.path.exists(new_global):
        console.print(
            "[yellow]Note: MACA was renamed to Swainiti. Config now lives in ~/.swainiti/ "
            "(legacy ~/.maca/ is no longer read automatically).[/yellow]"
        )
    legacy_ws = os.path.join(repo_path, ".maca")
    new_ws = os.path.join(repo_path, ".swainiti")
    if os.path.isdir(legacy_ws) and not os.path.exists(new_ws):
        console.print(
            "[yellow]Note: MACA was renamed to Swainiti. Workspace metadata now lives in .swainiti/ "
            "(legacy .maca/ is no longer read automatically).[/yellow]"
        )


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
    _warn_legacy_maca_dirs(repo_path)

    if not _ensure_workspace_permission(repo_path):
        sys.exit(0)

    _verify_sandbox_access(repo_path)

    effective_progress_mode = (
        parse_progress_mode(args.progress) if args.progress else config.PROGRESS_MODE
    )
    orch = Orchestrator(
        args.repo,
        allowed_directory=args.allowed_dir,
        progress_mode=effective_progress_mode,
    )
    intent_classifier = IntentClassifier()

    raw_task_arg = args.task
    if isinstance(raw_task_arg, list):
        cli_task: Optional[str] = (
            " ".join(str(t) for t in raw_task_arg if str(t).strip()).strip() or None
        )
    else:
        cli_task = raw_task_arg

    if args.clean:
        count, _ = orch.workspace.cleanup_tasks()
        console.print(
            f"[bold green]✓ Cleaned {count} task artifact directories from .swainiti/[/bold green]"
        )
        if not cli_task and not args.resume:
            return

    effective_model_override = _resolve_cli_model_override(args)

    if args.resume:
        try:
            resume_task_by_id(orch, args.resume, model_override=effective_model_override)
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

    if cli_task:
        try:
            _execute_task_prompt(orch, intent_classifier, cli_task, effective_model_override)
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

    _run_interactive_repl(orch, intent_classifier, parser, effective_model_override)


if __name__ == "__main__":
    main()
