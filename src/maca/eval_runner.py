"""ADK 2 output quality evaluation runner for MACA."""

from __future__ import annotations

import argparse
import ast
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_set import EvalSet

from maca import maca_config as config
from maca.orchestrator import Orchestrator
from maca.permissions import PERMISSIONS_FILE_ENV
from maca.rich_compat import Console, Table

console = Console()

DEFAULT_EVALSET_PATH = Path("eval/maca_quality.evalset.json")
DEFAULT_CONFIG_PATH = Path("eval/test_config.json")


@dataclass
class EvalCaseScore:
    eval_id: str
    passed: bool
    status_match: float
    hitl_compliance: float
    code_syntax_validity: float
    artifact_integrity: float
    duration_seconds: float
    actual_status: str
    details: List[str] = field(default_factory=list)


@dataclass
class EvalSuiteSummary:
    eval_set_id: str
    case_scores: List[EvalCaseScore]
    thresholds: Dict[str, float]
    passed: bool

    @property
    def overall_pass_rate(self) -> float:
        if not self.case_scores:
            return 0.0
        return sum(1 for c in self.case_scores if c.passed) / len(self.case_scores)


def load_eval_set(path: Path = DEFAULT_EVALSET_PATH) -> EvalSet:
    return EvalSet.model_validate_json(path.read_text(encoding="utf-8"))


def load_eval_config(path: Path = DEFAULT_CONFIG_PATH) -> EvalConfig:
    return EvalConfig.model_validate_json(path.read_text(encoding="utf-8"))


def _check_python_syntax(
    workspace: Path, generated_files: Dict[str, str]
) -> tuple[float, List[str]]:
    issues: List[str] = []
    py_files = [fp for fp in generated_files if fp.endswith(".py")]
    if not py_files:
        return 1.0, issues
    valid = 0
    for rel_path in py_files:
        content = generated_files[rel_path]
        disk_path = workspace / rel_path
        if disk_path.exists():
            content = disk_path.read_text(encoding="utf-8")
        try:
            ast.parse(content, filename=rel_path)
            valid += 1
        except SyntaxError as exc:
            issues.append(f"SyntaxError in {rel_path}: {exc}")
    return valid / len(py_files), issues


def _check_artifacts(
    workspace: Path,
    task_name: str,
    *,
    require_artifacts: bool,
    require_spec_artifact: bool,
    require_no_promoted_files: bool,
) -> tuple[float, List[str]]:
    issues: List[str] = []
    checks = 0
    passed = 0

    if require_no_promoted_files:
        checks += 1
        non_maca = [p.name for p in workspace.iterdir() if p.name != ".maca"]
        if not non_maca:
            passed += 1
        else:
            issues.append(f"Unexpected promoted files written to workspace: {non_maca}")

    if require_artifacts and task_name:
        task_dir = workspace / ".maca" / task_name
        for rel in ("plan.md", "progress.md", "task.json"):
            checks += 1
            p = task_dir / rel
            if p.exists() and p.stat().st_size > 0:
                passed += 1
            else:
                issues.append(f"Missing or empty artifact: {rel}")

    if require_spec_artifact and task_name:
        checks += 1
        spec_p = workspace / ".maca" / task_name / "spec.md"
        if spec_p.exists() and spec_p.stat().st_size > 0:
            passed += 1
        else:
            issues.append("Missing or empty spec.md artifact")

    if checks == 0:
        return 1.0, issues
    return passed / checks, issues


def run_eval_suite(
    evalset_path: Path = DEFAULT_EVALSET_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    mock_mode: bool = True,
    model_override: Optional[str] = "gemma",
) -> EvalSuiteSummary:
    """Execute all ADK 2 EvalSet cases and evaluate output quality against thresholds."""
    eval_set = load_eval_set(evalset_path)
    eval_cfg = load_eval_config(config_path)
    thresholds: Dict[str, float] = {
        str(k): float(v)
        for k, v in (eval_cfg.criteria or {}).items()
        if isinstance(v, (int, float))
    }

    old_mock = config.MOCK_GEMMA_FALLBACK
    old_perm_env = os.environ.get(PERMISSIONS_FILE_ENV)
    old_researcher_mode = config.RESEARCHER_MODE
    if mock_mode:
        config.MOCK_GEMMA_FALLBACK = True
        config.RESEARCHER_MODE = "off"

    case_scores: List[EvalCaseScore] = []
    try:
        for case in eval_set.eval_cases:
            state_cfg = dict(case.session_input.state or {}) if case.session_input else {}
            prompt = ""
            if case.conversation:
                parts = case.conversation[0].user_content.parts or []
                prompt = "\n".join(str(p.text) for p in parts if getattr(p, "text", None)).strip()

            expected_status = str(state_cfg.get("expected_status") or "completed")
            expected_hitl = list(state_cfg.get("expected_hitl_kinds") or [])
            simulated_replies: Dict[str, str] = dict(state_cfg.get("simulated_hitl_replies") or {})

            with tempfile.TemporaryDirectory(prefix=f"maca-eval-{case.eval_id}-") as tmpdir:
                workspace = Path(tmpdir)
                os.environ[PERMISSIONS_FILE_ENV] = str(workspace / ".maca" / "eval_perms.json")
                orch = Orchestrator(repo_path=str(workspace))

                def _hitl_handler(kind: str, _msg: str, _payload: Dict[str, Any]) -> str:
                    return str(simulated_replies.get(kind, ""))

                t0 = time.monotonic()
                result = orch.run_task(
                    prompt,
                    model_override=model_override,
                    skip_permission_gate=bool(state_cfg.get("skip_permission_gate", True)),
                    interactive=bool(state_cfg.get("interactive", False)),
                    auto_approve_spec=bool(state_cfg.get("auto_approve_spec", False)),
                    hitl_handler=_hitl_handler,
                )
                elapsed = time.monotonic() - t0

                details: List[str] = []
                status_score = 1.0 if result.status == expected_status else 0.0
                if status_score < 1.0:
                    details.append(f"Expected status '{expected_status}', got '{result.status}'")

                actual_hitl = [h["kind"] for h in result.hitl_interrupts]
                hitl_score = 1.0 if actual_hitl == expected_hitl else 0.0
                if hitl_score < 1.0:
                    details.append(f"Expected HITL {expected_hitl}, got {actual_hitl}")

                syntax_score = 1.0
                if state_cfg.get("require_python_syntax"):
                    syntax_score, syn_issues = _check_python_syntax(
                        workspace, result.generated_files
                    )
                    details.extend(syn_issues)

                artifact_score, art_issues = _check_artifacts(
                    workspace,
                    result.task_name,
                    require_artifacts=bool(state_cfg.get("require_artifacts", False)),
                    require_spec_artifact=bool(state_cfg.get("require_spec_artifact", False)),
                    require_no_promoted_files=bool(
                        state_cfg.get("require_no_promoted_files", False)
                    ),
                )
                details.extend(art_issues)

                case_passed = (
                    status_score >= thresholds.get("status_match_score", 1.0)
                    and hitl_score >= thresholds.get("hitl_compliance_score", 1.0)
                    and syntax_score >= thresholds.get("code_syntax_validity_score", 1.0)
                    and artifact_score >= thresholds.get("artifact_integrity_score", 1.0)
                )
                case_scores.append(
                    EvalCaseScore(
                        eval_id=case.eval_id,
                        passed=case_passed,
                        status_match=status_score,
                        hitl_compliance=hitl_score,
                        code_syntax_validity=syntax_score,
                        artifact_integrity=artifact_score,
                        duration_seconds=elapsed,
                        actual_status=result.status,
                        details=details,
                    )
                )
    finally:
        config.MOCK_GEMMA_FALLBACK = old_mock
        config.RESEARCHER_MODE = old_researcher_mode
        if old_perm_env is None:
            os.environ.pop(PERMISSIONS_FILE_ENV, None)
        else:
            os.environ[PERMISSIONS_FILE_ENV] = old_perm_env

    suite_passed = bool(case_scores) and (
        sum(1 for c in case_scores if c.passed) / len(case_scores)
    ) >= thresholds.get("overall_pass_rate", 1.0)
    return EvalSuiteSummary(
        eval_set_id=eval_set.eval_set_id,
        case_scores=case_scores,
        thresholds=thresholds,
        passed=suite_passed,
    )


def print_eval_summary(summary: EvalSuiteSummary) -> None:
    table = Table(title=f"ADK 2 Output Quality Eval Results ({summary.eval_set_id})")
    table.add_column("Eval Case", style="cyan")
    table.add_column("Status", style="white")
    table.add_column("HITL", style="yellow")
    table.add_column("Syntax", style="green")
    table.add_column("Artifacts", style="magenta")
    table.add_column("Time", style="white")
    table.add_column("Result", style="bold")

    for c in summary.case_scores:
        badge = "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]"
        table.add_row(
            c.eval_id,
            f"{c.status_match:.2f} ({c.actual_status})",
            f"{c.hitl_compliance:.2f}",
            f"{c.code_syntax_validity:.2f}",
            f"{c.artifact_integrity:.2f}",
            f"{c.duration_seconds:.2f}s",
            badge,
        )
    console.print(table)
    for c in summary.case_scores:
        if c.details:
            console.print(f"[red]{c.eval_id} details:[/red] {'; '.join(c.details)}")
    verdict = "PASS" if summary.passed else "FAIL"
    console.print(
        f"\nRESULT: {verdict} (pass_rate={summary.overall_pass_rate:.2f}, "
        f"cases={len(summary.case_scores)})"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run MACA ADK 2 output quality eval suite.")
    parser.add_argument(
        "--evalset", type=Path, default=DEFAULT_EVALSET_PATH, help="Path to ADK EvalSet JSON"
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to ADK EvalConfig JSON"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run against live Ollama/cloud models instead of deterministic mock mode",
    )
    parser.add_argument("--model", default="gemma", help="Model override (default: gemma)")
    args = parser.parse_args(argv)

    summary = run_eval_suite(
        evalset_path=args.evalset,
        config_path=args.config,
        mock_mode=not args.live,
        model_override=args.model,
    )
    print_eval_summary(summary)
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
