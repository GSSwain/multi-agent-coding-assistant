"""ADK 2 output quality evaluation runner for Swainiti."""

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

from swainiti import swainiti_config as config
from swainiti.agents.reviewer import ReviewerAgent
from swainiti.intent import INTENT_CONTINUE, IntentClassifier
from swainiti.local_model_selector import NAMED_MODEL_OVERRIDES, is_valid_model_override
from swainiti.models.adk_bridge import run_adk_structured_agent
from swainiti.orchestrator import Orchestrator
from swainiti.permissions import PERMISSIONS_FILE_ENV
from swainiti.rich_compat import Console, Table
from swainiti.schemas import (
    QADiagnosisInput,
    QADiagnosisOutput,
    ReviewFinding,
    ReviewInput,
    ReviewOutput,
    SpecDAGOutput,
    SubTaskSchema,
    TaskClassificationInput,
    TaskClassificationOutput,
    VerificationInput,
    VerificationOutput,
    parse_jsonl_models,
    to_claude_json_schema,
    to_gemini_response_schema,
    to_ollama_format_schema,
)
from swainiti.task_dag import build_execution_order, parse_spec_subtasks
from swainiti.tech_discovery import REPO_TECH_FILENAME, load_cached_repo_tech
from swainiti.test_runner import is_test_file_path

console = Console()

DEFAULT_EVALSET_PATH = Path("eval/swainiti_quality.evalset.json")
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
    tech_discovery_accuracy: float = 1.0
    subtask_dag_accuracy: float = 1.0
    qa_gate_accuracy: float = 1.0
    structured_schema_accuracy: float = 1.0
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


def _seed_workspace_files(workspace: Path, seed_files: Dict[str, str]) -> None:
    """Safely populate pre-existing files in a temporary eval workspace."""
    root_real = workspace.resolve()
    for rel_path, content in seed_files.items():
        clean = str(rel_path).strip().replace("\\", "/")
        if not clean or clean.startswith(("/", "//")):
            continue
        dest = (workspace / clean).resolve()
        if os.path.commonpath([str(root_real), str(dest)]) != str(root_real):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(str(content), encoding="utf-8")


def _check_artifacts(
    workspace: Path,
    task_name: str,
    *,
    require_artifacts: bool,
    require_spec_artifact: bool,
    require_no_promoted_files: bool,
    require_repo_tech_artifact: bool = False,
    forbid_repo_tech_artifact: bool = False,
    seeded_top_level: Optional[set[str]] = None,
) -> tuple[float, List[str]]:
    issues: List[str] = []
    checks = 0
    passed = 0
    seeded = seeded_top_level or set()

    if require_no_promoted_files:
        checks += 1
        non_swainiti = [
            p.name for p in workspace.iterdir() if p.name != ".swainiti" and p.name not in seeded
        ]
        if not non_swainiti:
            passed += 1
        else:
            issues.append(f"Unexpected promoted files written to workspace: {non_swainiti}")

    if require_artifacts and task_name:
        task_dir = workspace / ".swainiti" / task_name
        for rel in ("plan.md", "progress.md", "task.json"):
            checks += 1
            p = task_dir / rel
            if p.exists() and p.stat().st_size > 0:
                passed += 1
            else:
                issues.append(f"Missing or empty artifact: {rel}")

    if require_spec_artifact and task_name:
        checks += 1
        spec_p = workspace / ".swainiti" / task_name / "spec.md"
        if spec_p.exists() and spec_p.stat().st_size > 0:
            passed += 1
        else:
            issues.append("Missing or empty spec.md artifact")

    repo_tech_path = workspace / ".swainiti" / REPO_TECH_FILENAME
    if require_repo_tech_artifact:
        checks += 1
        if repo_tech_path.is_file() and repo_tech_path.stat().st_size > 0:
            passed += 1
        else:
            issues.append(f"Missing or empty .swainiti/{REPO_TECH_FILENAME} artifact")

    if forbid_repo_tech_artifact:
        checks += 1
        if not repo_tech_path.exists():
            passed += 1
        else:
            issues.append(
                f"Unexpected .swainiti/{REPO_TECH_FILENAME} written in greenfield workspace"
            )

    if checks == 0:
        return 1.0, issues
    return passed / checks, issues


def _check_tech_discovery(
    orch: Orchestrator,
    workspace: Path,
    state_cfg: Dict[str, Any],
) -> tuple[float, List[str]]:
    """Score brownfield tech-stack discovery, version fidelity, and bootstrap non-regression."""
    expected_tech = state_cfg.get("expected_tech_context")
    expected_versions = state_cfg.get("expected_pinned_versions")
    expect_no_bootstrap = bool(state_cfg.get("expected_bootstrap_skipped", False))

    if not expected_tech and not expected_versions and not expect_no_bootstrap:
        return 1.0, []

    issues: List[str] = []
    checks = 0
    passed = 0

    tasks = orch.task_store.load_tasks()
    task_record = tasks[0] if tasks else {}
    recorded_ctx = task_record.get("tech_context") if isinstance(task_record, dict) else None
    cached_ctx = load_cached_repo_tech(str(workspace))
    effective_ctx = (
        recorded_ctx if isinstance(recorded_ctx, dict) and recorded_ctx else (cached_ctx or {})
    )

    if expect_no_bootstrap:
        checks += 1
        if not task_record.get("bootstrap_config"):
            passed += 1
        else:
            issues.append(
                f"Expected greenfield bootstrap to be skipped, got {task_record.get('bootstrap_config')}"
            )

    if isinstance(expected_tech, dict):
        for key, expected_val in expected_tech.items():
            checks += 1
            actual_val = effective_ctx.get(key)
            if isinstance(expected_val, str) and isinstance(actual_val, str):
                ok = actual_val.strip().lower() == expected_val.strip().lower()
            else:
                ok = actual_val == expected_val
            if ok:
                passed += 1
            else:
                issues.append(
                    f"tech_context[{key!r}]: expected {expected_val!r}, got {actual_val!r}"
                )

    if isinstance(expected_versions, dict):
        versions_map = effective_ctx.get("versions") if isinstance(effective_ctx, dict) else {}
        for slug, expected_ver in expected_versions.items():
            checks += 1
            meta = versions_map.get(slug) if isinstance(versions_map, dict) else None
            actual_ver = (
                str(meta.get("version") or meta.get("declared") or "")
                if isinstance(meta, dict)
                else ""
            )
            if actual_ver == str(expected_ver):
                passed += 1
            else:
                issues.append(
                    f"tech_context.versions[{slug!r}]: expected {expected_ver!r}, got {actual_ver!r}"
                )

    if checks == 0:
        return 1.0, issues
    return passed / checks, issues


def _check_subtask_dag(
    orch: Orchestrator,
    workspace: Path,
    task_name: str,
    state_cfg: Dict[str, Any],
) -> tuple[float, List[str]]:
    """Score per-subtask DAG execution order, local-first SIMPLE routing, and artifact tracking."""
    expected_dag = state_cfg.get("expected_subtask_dag")
    if not isinstance(expected_dag, dict) or not expected_dag:
        return 1.0, []

    issues: List[str] = []
    checks = 0
    passed = 0

    tasks = orch.task_store.load_tasks()
    task_record = tasks[0] if tasks else {}
    raw_execs = task_record.get("subtask_executions") if isinstance(task_record, dict) else None
    executions: List[Dict[str, Any]] = (
        [e for e in raw_execs if isinstance(e, dict)] if isinstance(raw_execs, list) else []
    )

    min_subtasks = expected_dag.get("min_subtasks")
    if isinstance(min_subtasks, int):
        checks += 1
        if len(executions) >= min_subtasks:
            passed += 1
        else:
            issues.append(f"Expected at least {min_subtasks} DAG sub-tasks, got {len(executions)}")

    if expected_dag.get("all_completed"):
        checks += 1
        if executions and all(e.get("status") == "completed" for e in executions):
            passed += 1
        else:
            issues.append(f"Not all DAG sub-tasks completed: {executions}")

    if expected_dag.get("respects_dependencies"):
        checks += 1
        id_index = {str(e.get("id") or ""): i for i, e in enumerate(executions)}
        dep_ok = bool(executions)
        for idx, rec in enumerate(executions):
            for dep in rec.get("depends_on") or []:
                dep_id = str(dep)
                if dep_id in id_index and id_index[dep_id] >= idx:
                    dep_ok = False
                    issues.append(
                        f"DAG dependency violation: {rec.get('id')} ran before dependency {dep_id}"
                    )
        if dep_ok:
            passed += 1

    if expected_dag.get("simple_uses_local_coder"):
        checks += 1
        simple_recs = [e for e in executions if str(e.get("complexity") or "").upper() == "SIMPLE"]
        if simple_recs and all(
            str(e.get("coder_type") or "").upper() == "SPEC"
            and (
                "LOCAL" in str(e.get("model_name") or "").upper()
                or "GEMMA" in str(e.get("model_name") or "").upper()
            )
            for e in simple_recs
        ):
            passed += 1
        else:
            issues.append(f"Expected SIMPLE spec sub-tasks to use local SpecCoder: {simple_recs}")

    if expected_dag.get("require_escalated_subtask"):
        checks += 1
        non_simple = [e for e in executions if str(e.get("complexity") or "").upper() != "SIMPLE"]
        if non_simple and all(str(e.get("coder_type") or "").upper() == "SPEC" for e in non_simple):
            passed += 1
        else:
            issues.append(f"Expected non-SIMPLE sub-tasks to use SpecCoder: {non_simple}")

    if expected_dag.get("require_progress_dag_section") and task_name:
        checks += 1
        progress_path = workspace / ".swainiti" / task_name / "progress.md"
        if progress_path.is_file() and "Sub-Tasks (DAG)" in progress_path.read_text(
            encoding="utf-8"
        ):
            passed += 1
        else:
            issues.append("Missing 'Sub-Tasks (DAG)' section in progress.md")

    if expected_dag.get("require_coder_todo_done") and task_name:
        checks += 1
        todo_path = workspace / ".swainiti" / task_name / "coder.todo"
        if todo_path.is_file():
            todo_text = todo_path.read_text(encoding="utf-8")
            if "- [x]" in todo_text and "- [ ]" not in todo_text:
                passed += 1
            else:
                issues.append(f"Expected all DAG items checked in coder.todo, got:\n{todo_text}")
        else:
            issues.append("Missing coder.todo artifact")

    if checks == 0:
        return 1.0, issues
    return passed / checks, issues


def _check_qa_gate(
    orch: Orchestrator,
    workspace: Path,
    task_name: str,
    generated_files: Dict[str, str],
    state_cfg: Dict[str, Any],
) -> tuple[float, List[str]]:
    """Score mandatory QA test-plan spec section, isolated test execution, and artifacts."""
    expected_qa = state_cfg.get("expected_qa_gate")
    if not isinstance(expected_qa, dict) or not expected_qa:
        return 1.0, []

    issues: List[str] = []
    checks = 0
    passed = 0

    tasks = orch.task_store.load_tasks()
    task_record = tasks[0] if tasks else {}
    qa_report = task_record.get("qa_report") if isinstance(task_record, dict) else None

    if expected_qa.get("require_test_plan_in_spec") and task_name:
        checks += 1
        spec_path = workspace / ".swainiti" / task_name / "spec.md"
        if (
            spec_path.is_file()
            and "automated testing specification" in spec_path.read_text(encoding="utf-8").lower()
        ):
            passed += 1
        else:
            issues.append("Missing 'Automated Testing Specification' section in spec.md")

    if expected_qa.get("require_qa_passed"):
        checks += 1
        if (
            isinstance(qa_report, dict)
            and bool(qa_report.get("passed"))
            and int(qa_report.get("tests_run") or 0) >= 1
        ):
            passed += 1
        else:
            issues.append(f"Expected passing qa_report with tests_run>=1, got: {qa_report}")

    if expected_qa.get("require_test_report_artifact") and task_name:
        checks += 1
        report_p = workspace / ".swainiti" / task_name / "test_report.md"
        qa_todo_p = workspace / ".swainiti" / task_name / "qa.todo"
        if report_p.is_file() and report_p.stat().st_size > 0 and qa_todo_p.is_file():
            passed += 1
        else:
            issues.append("Missing test_report.md or qa.todo QA artifacts")

    if expected_qa.get("require_test_files_promoted"):
        checks += 1
        if any(is_test_file_path(fp) for fp in generated_files):
            passed += 1
        else:
            issues.append(
                f"Expected automated test file in generated files: {sorted(generated_files)}"
            )

    if checks == 0:
        return 1.0, issues
    return passed / checks, issues


class _SchemaProbeClient:
    """Deterministic probe client verifying ADK output_schema forwarding & hybrid prompts."""

    model = "eval-probe"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.seen_schema: Any = None
        self.seen_prompt: str = ""

    def generate(
        self,
        prompt: str,
        system_instruction: str = "",
        *,
        response_schema: Any = None,
    ) -> str:
        self.seen_schema = response_schema
        self.seen_prompt = prompt
        return self.reply


def _check_complexity_schema(
    prompt: str, expected_sio: Dict[str, Any], effective_complexity: str
) -> Optional[str]:
    exp_comp = str(expected_sio.get("expected_complexity") or "SIMPLE")
    probe = _SchemaProbeClient(f'{{"complexity": "{exp_comp}", "reason": "eval verified"}}')
    parsed_clf, _ = run_adk_structured_agent(
        name="EvalTaskClassifier",
        client=probe,
        system_instruction="Classify task complexity as JSON.",
        input_schema=TaskClassificationInput,
        output_schema=TaskClassificationOutput,
        input_data=TaskClassificationInput(task_description=prompt),
    )
    if (
        parsed_clf is not None
        and parsed_clf.complexity == exp_comp
        and probe.seen_schema is TaskClassificationOutput
        and effective_complexity == exp_comp
    ):
        return None
    return f"TaskClassification schema check failed (parsed={parsed_clf}, actual={effective_complexity})"


def _check_intent_schema(prompt: str, expected_sio: Dict[str, Any]) -> Optional[str]:
    exp_intent = str(expected_sio.get("expected_intent") or "NEW_TASK")
    out = IntentClassifier().identify_structured(prompt)
    if out.intent == exp_intent:
        return None
    return f"Expected IntentClassificationOutput={exp_intent}, got {out.intent}"


def _check_continue_intent_schema() -> Optional[str]:
    out = IntentClassifier().identify_structured("resume previous task")
    if out.intent == INTENT_CONTINUE and out.target == "resume previous task":
        return None
    return f"Continue intent schema check failed: {out}"


def _check_reviewer_approved_schema(
    workspace: Path, task_name: str, prompt: str, generated_files: Dict[str, str]
) -> Optional[str]:
    probe = _SchemaProbeClient('{"approved": true, "summary": "All clean.", "findings": []}')
    parsed_rev, _ = run_adk_structured_agent(
        name="EvalReviewer",
        client=probe,
        system_instruction="Audit code and return ReviewOutput JSON.",
        input_schema=ReviewInput,
        output_schema=ReviewOutput,
        input_data=ReviewInput(task_description=prompt, generated_files=generated_files),
        rendered_prompt="Review generated files.",
    )
    reviewer_todo = workspace / ".swainiti" / task_name / "reviewer.todo" if task_name else None
    todo_ok = bool(
        reviewer_todo
        and reviewer_todo.is_file()
        and "APPROVED" in reviewer_todo.read_text(encoding="utf-8")
    )
    if (
        parsed_rev is not None
        and parsed_rev.approved is True
        and parsed_rev.findings == []
        and probe.seen_schema is ReviewOutput
        and todo_ok
    ):
        return None
    return f"Reviewer approved schema check failed (parsed={parsed_rev}, todo={todo_ok})"


def _check_review_rejection_findings_schema(
    prompt: str, generated_files: Dict[str, str]
) -> Optional[str]:
    finding_payload = ReviewOutput(
        approved=False,
        summary="Missing error handling.",
        findings=[
            ReviewFinding(
                severity="MAJOR",
                file="app.py",
                summary="Unhandled exception",
                suggestion="Return 400 JSON error response",
            )
        ],
    ).model_dump_json()
    probe = _SchemaProbeClient(finding_payload)
    parsed_rej, _ = run_adk_structured_agent(
        name="EvalReviewerReject",
        client=probe,
        system_instruction="Audit code and return ReviewOutput JSON.",
        input_schema=ReviewInput,
        output_schema=ReviewOutput,
        input_data=ReviewInput(task_description=prompt, generated_files=generated_files),
        rendered_prompt="Review generated files.",
    )
    if parsed_rej is None:
        return "Review rejection ReviewOutput validation returned None"
    rendered = ReviewerAgent.format_review_output(parsed_rej)
    if (
        parsed_rej.approved is False
        and len(parsed_rej.findings) == 1
        and parsed_rej.findings[0].severity == "MAJOR"
        and not ReviewerAgent(probe).is_approved(rendered)
        and "[MAJOR] `app.py`" in rendered
    ):
        return None
    return f"Review rejection findings formatting failed: {rendered}"


def _check_provider_schema_adaptations() -> Optional[str]:
    ollama_s = to_ollama_format_schema(ReviewOutput)
    gemini_s = to_gemini_response_schema(ReviewOutput)
    claude_s = to_claude_json_schema(ReviewOutput)
    if (
        isinstance(ollama_s, dict)
        and "$defs" not in ollama_s
        and isinstance(gemini_s, dict)
        and "additionalProperties" not in str(gemini_s)
        and isinstance(claude_s, dict)
        and claude_s.get("additionalProperties") is False
    ):
        return None
    return "Provider schema conversion check failed for Ollama/Gemini/Claude"


def _check_raw_file_blocks_preserved(generated_files: Dict[str, str]) -> Optional[str]:
    py_files = [fp for fp in generated_files if fp.endswith(".py")]
    if py_files and all(not generated_files[fp].lstrip().startswith("{") for fp in py_files):
        return None
    return "Generated Python code was missing or unexpectedly JSON-wrapped"


def _check_spec_dag_schema_roundtrip(workspace: Path, task_name: str) -> Optional[str]:
    spec_p = workspace / ".swainiti" / task_name / "spec.md"
    if not spec_p.is_file():
        return "Missing spec.md for SpecDAGOutput roundtrip check"

    subtasks = parse_spec_subtasks(spec_p.read_text(encoding="utf-8"))
    schema_tasks = [
        SubTaskSchema(
            id=t.id,
            title=t.title,
            complexity=t.complexity,  # type: ignore[arg-type]
            depends_on=list(t.depends_on),
            files=list(t.target_files),
            description=t.description,
        )
        for t in subtasks
    ]
    dag_model = SpecDAGOutput(tasks=schema_tasks)
    jsonl_blob = "\n".join(t.model_dump_json() for t in dag_model.tasks)
    roundtrip = parse_spec_subtasks(jsonl_blob)
    if len(roundtrip) == len(subtasks) and len(roundtrip) >= 2:
        build_execution_order(roundtrip, allow_cycle_break=False)
        return None
    return f"SpecDAGOutput JSONL roundtrip mismatch ({len(roundtrip)} vs {len(subtasks)})"


def _check_jsonl_partial_recovery() -> Optional[str]:
    noisy = (
        '{"id":"T1","title":"Model","complexity":"SIMPLE","depends_on":[],"files":["m.py"]}\n'
        "{malformed json line\n"
        '{"id":"T2","title":"Tests","complexity":"SIMPLE","depends_on":["T1"],"files":["t.py"]}\n'
    )
    recovered = parse_jsonl_models(noisy, SubTaskSchema)
    if len(recovered) == 2 and recovered[1].depends_on == ["T1"]:
        return None
    return f"JSONL partial recovery failed: {recovered}"


def _check_verifier_hybrid_schema(prompt: str) -> Optional[str]:
    sample_src = 'def ok():\n    return "quoted"\n'
    probe = _SchemaProbeClient('{"done": true, "missing": []}')
    parsed_ver, _ = run_adk_structured_agent(
        name="EvalVerifier",
        client=probe,
        system_instruction="Verify spec completion as JSON.",
        input_schema=VerificationInput,
        output_schema=VerificationOutput,
        input_data=VerificationInput(
            task_description=prompt,
            spec="# Spec",
            generated_files={"app.py": sample_src},
            build_summary="All tests passed",
        ),
        rendered_prompt=f"--- FILE: app.py ---\n{sample_src}",
    )
    if (
        parsed_ver is not None
        and parsed_ver.done is True
        and probe.seen_schema is VerificationOutput
        and 'return "quoted"' in probe.seen_prompt
        and '\\"quoted\\"' not in probe.seen_prompt
    ):
        return None
    return "Verifier hybrid input_schema/output_schema check failed"


def _check_qa_diagnosis_schema(prompt: str) -> Optional[str]:
    probe = _SchemaProbeClient(
        '{"target": "coder", "root_cause": "bad sum", "fix_instructions": ["Fix add()"]}'
    )
    parsed_diag, _ = run_adk_structured_agent(
        name="EvalQADiagnose",
        client=probe,
        system_instruction="Diagnose failure as JSON.",
        input_schema=QADiagnosisInput,
        output_schema=QADiagnosisOutput,
        input_data=QADiagnosisInput(
            task_description=prompt,
            summary="Tests failed",
            failure_output="AssertionError: 1 != 2",
        ),
        rendered_prompt="Failure: AssertionError: 1 != 2",
    )
    if (
        parsed_diag is not None
        and parsed_diag.target == "CODER"
        and "Fix add()" in parsed_diag.fix_instructions
        and probe.seen_schema is QADiagnosisOutput
    ):
        return None
    return f"QADiagnosis schema check failed: {parsed_diag}"


def _check_structured_schemas(
    orch: Orchestrator,
    workspace: Path,
    task_name: str,
    prompt: str,
    generated_files: Dict[str, str],
    state_cfg: Dict[str, Any],
    *,
    actual_complexity: str = "",
) -> tuple[float, List[str]]:
    """Validate Pydantic input_schema/output_schema contracts and provider schema adaptations."""
    issues: List[str] = []
    expected_sio = state_cfg.get("expected_structured_io")
    if not isinstance(expected_sio, dict) or not expected_sio:
        return 1.0, issues

    tc = getattr(orch, "current_task_context", None)
    eff_comp = actual_complexity or (getattr(tc, "complexity", "") if tc is not None else "")

    check_specs = [
        (
            bool(expected_sio.get("require_complexity_schema")),
            lambda: _check_complexity_schema(prompt, expected_sio, eff_comp),
        ),
        (
            bool(expected_sio.get("require_intent_schema")),
            lambda: _check_intent_schema(prompt, expected_sio),
        ),
        (
            bool(expected_sio.get("require_continue_intent_schema")),
            _check_continue_intent_schema,
        ),
        (
            bool(expected_sio.get("require_reviewer_approved_schema")),
            lambda: _check_reviewer_approved_schema(workspace, task_name, prompt, generated_files),
        ),
        (
            bool(expected_sio.get("require_review_rejection_findings_schema")),
            lambda: _check_review_rejection_findings_schema(prompt, generated_files),
        ),
        (
            bool(expected_sio.get("require_provider_schema_adaptations")),
            _check_provider_schema_adaptations,
        ),
        (
            bool(expected_sio.get("require_raw_file_blocks_preserved")),
            lambda: _check_raw_file_blocks_preserved(generated_files),
        ),
        (
            bool(expected_sio.get("require_spec_dag_schema_roundtrip") and task_name),
            lambda: _check_spec_dag_schema_roundtrip(workspace, task_name),
        ),
        (
            bool(expected_sio.get("require_jsonl_partial_recovery")),
            _check_jsonl_partial_recovery,
        ),
        (
            bool(expected_sio.get("require_verifier_hybrid_schema")),
            lambda: _check_verifier_hybrid_schema(prompt),
        ),
        (
            bool(expected_sio.get("require_qa_diagnosis_schema")),
            lambda: _check_qa_diagnosis_schema(prompt),
        ),
    ]

    active_checks = [check_fn for enabled, check_fn in check_specs if enabled]
    if not active_checks:
        return 1.0, issues

    passed = 0
    for check_fn in active_checks:
        error = check_fn()
        if error is None:
            passed += 1
        else:
            issues.append(error)
    return passed / len(active_checks), issues


def run_eval_suite(
    evalset_path: Path = DEFAULT_EVALSET_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    *,
    model_override: Optional[str] = "local",
    case_ids: Optional[List[str]] = None,
) -> EvalSuiteSummary:
    """Execute ADK 2 EvalSet cases against a real model (local Ollama model by default)."""
    eval_set = load_eval_set(evalset_path)
    eval_cfg = load_eval_config(config_path)
    thresholds: Dict[str, float] = {
        str(k): float(v)
        for k, v in (eval_cfg.criteria or {}).items()
        if isinstance(v, (int, float))
    }

    effective_model = model_override or "local"
    selected_ids = {cid.strip() for cid in (case_ids or []) if cid and cid.strip()}
    cases_to_run = (
        [c for c in eval_set.eval_cases if c.eval_id in selected_ids]
        if selected_ids
        else list(eval_set.eval_cases)
    )
    if selected_ids and not cases_to_run:
        raise ValueError(f"No eval cases matched --cases filter: {sorted(selected_ids)}")

    old_perm_env = os.environ.get(PERMISSIONS_FILE_ENV)
    old_researcher_mode = config.RESEARCHER_MODE
    config.RESEARCHER_MODE = "off"

    case_scores: List[EvalCaseScore] = []
    try:
        for case in cases_to_run:
            state_cfg = dict(case.session_input.state or {}) if case.session_input else {}
            prompt = ""
            if case.conversation:
                parts = case.conversation[0].user_content.parts or []
                prompt = "\n".join(str(p.text) for p in parts if getattr(p, "text", None)).strip()

            expected_status = str(state_cfg.get("expected_status") or "completed")
            expected_hitl = list(state_cfg.get("expected_hitl_kinds") or [])
            simulated_replies: Dict[str, str] = dict(state_cfg.get("simulated_hitl_replies") or {})

            with tempfile.TemporaryDirectory(prefix=f"swainiti-eval-{case.eval_id}-") as tmpdir:
                workspace = Path(tmpdir)
                seed_files = state_cfg.get("seed_files")
                seeded_top_level: set[str] = set()
                if isinstance(seed_files, dict) and seed_files:
                    _seed_workspace_files(workspace, seed_files)
                    seeded_top_level = {
                        p.name for p in workspace.iterdir() if p.name != ".swainiti"
                    }
                os.environ[PERMISSIONS_FILE_ENV] = str(workspace / ".swainiti" / "eval_perms.json")
                orch = Orchestrator(repo_path=str(workspace))

                def _hitl_handler(kind: str, _msg: str, _payload: Dict[str, Any]) -> str:
                    return str(simulated_replies.get(kind, ""))

                t0 = time.monotonic()
                result = orch.run_task(
                    prompt,
                    model_override=effective_model,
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
                    require_repo_tech_artifact=bool(
                        state_cfg.get("require_repo_tech_artifact", False)
                    ),
                    forbid_repo_tech_artifact=bool(
                        state_cfg.get("forbid_repo_tech_artifact", False)
                    ),
                    seeded_top_level=seeded_top_level,
                )
                details.extend(art_issues)

                tech_score, tech_issues = _check_tech_discovery(orch, workspace, state_cfg)
                details.extend(tech_issues)

                dag_score, dag_issues = _check_subtask_dag(
                    orch, workspace, result.task_name, state_cfg
                )
                details.extend(dag_issues)

                qa_score, qa_issues = _check_qa_gate(
                    orch, workspace, result.task_name, result.generated_files, state_cfg
                )
                details.extend(qa_issues)

                schema_score, schema_issues = _check_structured_schemas(
                    orch,
                    workspace,
                    result.task_name,
                    prompt,
                    result.generated_files,
                    state_cfg,
                    actual_complexity=result.complexity,
                )
                details.extend(schema_issues)

                case_passed = (
                    status_score >= thresholds.get("status_match_score", 1.0)
                    and hitl_score >= thresholds.get("hitl_compliance_score", 1.0)
                    and syntax_score >= thresholds.get("code_syntax_validity_score", 1.0)
                    and artifact_score >= thresholds.get("artifact_integrity_score", 1.0)
                    and tech_score >= thresholds.get("tech_discovery_accuracy_score", 1.0)
                    and dag_score >= thresholds.get("subtask_dag_accuracy_score", 1.0)
                    and qa_score >= thresholds.get("qa_gate_accuracy_score", 1.0)
                    and schema_score >= thresholds.get("structured_schema_accuracy_score", 1.0)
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
                        tech_discovery_accuracy=tech_score,
                        subtask_dag_accuracy=dag_score,
                        qa_gate_accuracy=qa_score,
                        structured_schema_accuracy=schema_score,
                        details=details,
                    )
                )
    finally:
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
    table.add_column("Tech", style="blue")
    table.add_column("DAG", style="cyan")
    table.add_column("QA", style="green")
    table.add_column("Schema", style="magenta")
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
            f"{c.tech_discovery_accuracy:.2f}",
            f"{c.subtask_dag_accuracy:.2f}",
            f"{c.qa_gate_accuracy:.2f}",
            f"{c.structured_schema_accuracy:.2f}",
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


def _parse_eval_model_arg(value: str) -> str:
    cleaned = (value or "").strip()
    if is_valid_model_override(cleaned):
        return cleaned.lower() if ":" not in cleaned else cleaned
    raise argparse.ArgumentTypeError(
        f"Invalid model '{value}'. Choose {', '.join(NAMED_MODEL_OVERRIDES)}, "
        "or an explicit Ollama model tag (e.g. qwen4:35b-a3b)."
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Swainiti ADK 2 output quality eval suite.")
    parser.add_argument(
        "--evalset", type=Path, default=DEFAULT_EVALSET_PATH, help="Path to ADK EvalSet JSON"
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to ADK EvalConfig JSON"
    )
    parser.add_argument(
        "--model",
        default="local",
        type=_parse_eval_model_arg,
        help=(
            f"Model backend to evaluate (default: local; supports {'|'.join(NAMED_MODEL_OVERRIDES)} "
            "or any Ollama <model>:<tag>)"
        ),
    )
    parser.add_argument(
        "--cases",
        default="",
        help="Optional comma-separated subset of eval_id names to run",
    )
    args = parser.parse_args(argv)
    case_ids = [c.strip() for c in args.cases.split(",") if c.strip()] if args.cases else None

    summary = run_eval_suite(
        evalset_path=args.evalset,
        config_path=args.config,
        model_override=args.model,
        case_ids=case_ids,
    )
    print_eval_summary(summary)
    return 0 if summary.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
