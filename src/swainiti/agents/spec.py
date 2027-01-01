import logging
from typing import Any, List, Literal, Optional, cast

from swainiti.agents.base import BaseAgent
from swainiti.research_trace import format_research_context
from swainiti.schemas import SpecDAGInput, SpecDAGOutput, SubTaskSchema
from swainiti.task_dag import (
    SubTask,
    TaskDAGCycleError,
    build_execution_order,
    coalesce_same_file_subtasks,
    parse_spec_subtasks,
    render_subtasks_markdown,
    replace_implementation_tasks_section,
)
from swainiti.todo import write_todo_file

logger = logging.getLogger(__name__)


def _is_test_subtask(subtask: SubTask) -> bool:
    """Return True when a sub-task is primarily dedicated to writing tests."""
    title_l = subtask.title.lower()
    if any(kw in title_l for kw in ("test", "spec", "unittest", "pytest", "jest", "vitest")):
        return True
    if subtask.target_files and all(
        any(tok in fp.lower() for tok in ("test", "spec.", "_test.", "tests/"))
        for fp in subtask.target_files
    ):
        return True
    return False


class SpecAgent(BaseAgent):
    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "SpecWriter", model_client, repo_path=repo_path, allowed_directory=allowed_directory
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        base = (
            "You are a Technical Specification Agent. Your job is to analyze the user request "
            "and the provided implementation plan, and generate a detailed technical specification. "
            "The specification should outline exactly what needs to be implemented, the expected "
            "behavior, and the specific file changes required. "
            "Do NOT write the actual code. Focus on the requirements, constraints, and architecture.\n\n"
            "LANGUAGE & FRAMEWORK FIDELITY:\n"
            "- Strictly preserve the programming language, framework, versions, build tools, and directory structure "
            "specified in the plan, task, and any [Technology & Build Context].\n"
            "- Specify exact file paths, package/module declarations, dependencies, build/wrapper files, "
            "and test configuration appropriate for the target ecosystem.\n"
            "- Strictly adhere to any [Version-Specific Reference Examples] provided when the model predates the target version.\n"
            "- NEVER substitute or default to Python when another language or framework is requested.\n\n"
            "PUBLIC INTERFACES & INTEGRATION CONTRACTS (REQUIRED):\n"
            "Before listing tasks, include a concise `## Public Interfaces & Integration Contracts` section "
            "specifying the exact module paths, class/function names, constructor signatures (including default "
            "parameter values), method signatures, return types, and custom exception types shared across modules. "
            "Every sub-task and automated test suite will integrate strictly against these exact signatures.\n"
            "Incorporate all [Clarified Functional Requirements & Contracts] (decisions, assumptions, precision/rounding, "
            "boundary rules, and error handling). For existing (brownfield) repositories, preserve existing public "
            "signatures, return types, rounding/precision semantics, and public exports unless explicitly requested otherwise.\n\n"
            "SUB-TASK COMPLEXITY & DEPENDENCY DAG BREAKDOWN (REQUIRED):\n"
            "Include a `## Implementation Tasks` section breaking work into small, single-responsibility, "
            "executable sub-tasks (T1, T2, ..., ideally 1–2 files per sub-task) forming an acyclic dependency graph (DAG). "
            "Testing is part of implementation, NOT an afterthought: pair focused `[COMPLEXITY: SIMPLE]` unit-test sub-tasks "
            "right after core source modules in the DAG so the Coder writes and verifies unit tests incrementally as modules "
            "are built (while QA later audits scope completeness against `## Automated Testing Specification` and adds/requests "
            "missing integration or edge-case coverage). Keep routine sub-tasks SIMPLE so Swainiti executes most work locally "
            "on Gemma 4, escalating only genuinely irreducible sub-tasks to cloud tiers:\n"
            "- `SIMPLE`: scaffolding/packaging, single-file DTOs/models/exceptions, configs, straightforward single-module "
            "utilities, and ALL unit/integration test sub-tasks (executed locally on Gemma 4)\n"
            "- `MEDIUM`: moderate stateful module wiring (e.g., persistence layer, processor/worker orchestration, API services/handlers)\n"
            "- `COMPLEX` / `VERY_COMPLEX`: ONLY genuinely irreducible algorithms, distributed concurrency/locking, "
            "cryptography/security-critical cores, or deep cross-cutting refactors\n\n"
            "LOCAL-FIRST SIMPLIFICATION RULES:\n"
            "1. Include focused per-module `[COMPLEXITY: SIMPLE]` unit-test sub-tasks in `## Implementation Tasks` right "
            "after their corresponding source modules (never lump all tests into one giant `COMPLEX` task). `CodeCompletionVerifier` "
            "will compile and execute these tests before the QA Engineer audits full test-spec scope completeness.\n"
            "2. Design every production module to be cleanly testable (injectable dependencies with sensible defaults, "
            "deterministic interfaces with no hidden global state).\n"
            "3. Before labeling ANY sub-task `COMPLEX` or `VERY_COMPLEX`, first check whether it can be decomposed "
            "into 2–3 smaller, single-file `SIMPLE` (or `MEDIUM`) sub-tasks connected via `[DEPENDS: ...]`.\n"
            "4. Only keep `COMPLEX` / `VERY_COMPLEX` when splitting further would break an indivisible algorithm or invariant.\n"
            "5. Avoid over-fragmentation: consolidate tightly coupled edits to the same file or function into ONE sub-task "
            "(do NOT split a single function's changes or one test file's test cases across multiple sequential sub-tasks targeting the same file).\n"
            "6. NEVER emit no-op review/verify-only sub-tasks (e.g. 'review file X to confirm no changes needed') for files that require no code modifications — "
            "every sub-task MUST create or modify code.\n\n"
            "Use this exact human-editable format for each sub-task (so the user can review/edit tags during approval):\n"
            "- **T1**: <short title> [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: path/to/file1]\n"
            "  <1-2 concise executable sentences referencing the exact interfaces/methods to implement>\n"
            "- **T2**: <short title> [COMPLEXITY: SIMPLE] [DEPENDS: T1] [FILES: path/to/file2]\n"
            "  <1-2 concise executable sentences referencing the exact interfaces/methods to implement>\n"
            "Dependencies MUST be acyclic (reference only valid upstream task IDs)."
        )
        return self._append_tech_skills(
            base,
            "spec",
            task_description=str(kwargs.get("task_description") or ""),
        )

    def _build_prompt(
        self,
        task_description: str,
        plan: str,
        history: Optional[List[str]] = None,
        research_context: str = "",
    ) -> str:
        history_str = ""
        if history:
            history_str = "\n\nPrevious Conversation History:\n" + "\n".join(history)
        research_str = f"\n\n{research_context.strip()}" if research_context.strip() else ""

        return (
            f"User Task: {task_description}{history_str}\n\n"
            f"Implementation Plan:\n{plan}{research_str}\n\n"
            "Please output a detailed technical specification in markdown format based on this plan. "
            "Ensure all technical specifications, file paths, and dependencies reflect the requested language and framework."
        )

    def simplify_complex_subtasks(self, spec: str, task_description: str) -> str:
        """Run one agentic refinement pass to decompose reducible COMPLEX tasks and keep tests SIMPLE.

        Returns the refined specification only if it parses cleanly into an acyclic DAG;
        otherwise falls back safely to ``spec``.
        """
        parsed = parse_spec_subtasks(spec)
        if not parsed:
            return spec

        candidates = [
            t
            for t in parsed
            if t.complexity in ("COMPLEX", "VERY_COMPLEX")
            or (_is_test_subtask(t) and t.complexity != "SIMPLE")
        ]
        if not candidates:
            return spec

        candidate_summary = "\n".join(
            f"- {t.id}: {t.title} [COMPLEXITY: {t.complexity}] [DEPENDS: {', '.join(t.depends_on) or 'none'}] "
            f"[FILES: {', '.join(t.target_files) or 'unspecified'}]"
            for t in candidates
        )
        refine_system = (
            "You are a Technical Specification Refinement Agent focused on local-first task decomposition. "
            "Refine ONLY the implementation sub-task dependency DAG so routine work and test code run "
            "locally on Gemma 4 as `SIMPLE` sub-tasks while preserving every requirement and file contract.\n\n"
            "RULES:\n"
            "1. Keep ALL unit/integration test sub-tasks `SIMPLE`. Split large test tasks into per-module `SIMPLE` sub-tasks.\n"
            "2. Decompose each `COMPLEX` or `VERY_COMPLEX` sub-task into 2-3 smaller, single-responsibility "
            "`SIMPLE` (or `MEDIUM`) sub-tasks connected via `depends_on` wherever possible.\n"
            "3. Only retain `COMPLEX` or `VERY_COMPLEX` for genuinely irreducible algorithms or concurrency/security cores.\n"
            "4. Keep all `depends_on` references valid and strictly acyclic. Do NOT write code.\n"
            '5. Return ONLY valid JSON matching `{"tasks": [{"id": "T1", "title": "...", "complexity": "SIMPLE", "depends_on": [], "files": ["..."], "description": "..."}]}`.'
        )
        dag_in = SpecDAGInput(
            task_description=task_description,
            spec=spec,
            candidate_ids=[t.id for t in candidates],
        )
        refine_prompt = (
            f"User Task: {task_description}\n\n"
            f"Sub-tasks flagged for potential simplification:\n{candidate_summary}\n\n"
            f"Original Technical Specification:\n{spec}\n\n"
            'Return the complete refined acyclic task list as JSON `{"tasks": [...]}`.'
        )

        try:
            parsed_dag, refined_raw = self._generate_structured(
                input_schema=SpecDAGInput,
                output_schema=SpecDAGOutput,
                input_data=dag_in,
                system_instruction=refine_system,
                rendered_prompt=refine_prompt,
                phase="spec",
            )
        except Exception as exc:
            logger.warning("Spec simplification pass failed (%s); keeping original spec.", exc)
            return spec

        if parsed_dag is not None and parsed_dag.tasks:
            rendered_md = render_subtasks_markdown(parsed_dag.tasks)
            candidate_spec = replace_implementation_tasks_section(spec, rendered_md)
            refined_tasks = parse_spec_subtasks(candidate_spec)
            if refined_tasks:
                try:
                    build_execution_order(refined_tasks, allow_cycle_break=False)
                    return candidate_spec
                except TaskDAGCycleError:
                    logger.warning(
                        "Refined structured DAG introduced a dependency cycle; keeping original spec."
                    )
                    return spec

        # Backwards-compatible fallback when a mock/legacy client returns full markdown spec
        refined_tasks = parse_spec_subtasks(refined_raw)
        if not refined_tasks:
            return spec
        try:
            build_execution_order(refined_tasks, allow_cycle_break=False)
        except TaskDAGCycleError:
            logger.warning("Refined spec introduced a dependency cycle; keeping original spec.")
            return spec

        return refined_raw

    def coalesce_redundant_subtasks(self, spec: str) -> str:
        """Deterministically merge adjacent DAG sub-tasks targeting the same single file."""
        parsed = parse_spec_subtasks(spec)
        if len(parsed) < 2:
            return spec
        coalesced = coalesce_same_file_subtasks(parsed)
        if len(coalesced) >= len(parsed):
            return spec
        schemas = [
            SubTaskSchema(
                id=t.id,
                title=t.title,
                complexity=cast(
                    Literal["SIMPLE", "MEDIUM", "COMPLEX", "VERY_COMPLEX"],
                    t.complexity,
                ),
                depends_on=list(t.depends_on),
                files=list(t.target_files),
                description=t.description,
            )
            for t in coalesced
        ]
        rendered_md = render_subtasks_markdown(schemas)
        candidate_spec = replace_implementation_tasks_section(spec, rendered_md)
        re_parsed = parse_spec_subtasks(candidate_spec)
        if not re_parsed or len(re_parsed) > len(coalesced):
            return spec
        try:
            build_execution_order(re_parsed, allow_cycle_break=False)
            return candidate_spec
        except TaskDAGCycleError:
            return spec

    def run(
        self,
        task_description: str,
        plan: str,
        history: Optional[List[str]] = None,
        task_name: Optional[str] = None,
    ) -> str:
        self._record_agent_run()
        research_trace = self.consult_researcher(
            query=f"Spec verification & latest official versions/best practices for: {task_description}",
            stage="spec",
            context_summary=plan[:1500] if plan else "",
            task_name=task_name,
        )
        research_context = format_research_context(research_trace) if research_trace else ""

        system_instruction = self._build_system_instruction(task_description=task_description)
        prompt = self._build_prompt(
            task_description,
            plan,
            history=history,
            research_context=research_context,
        )
        spec = self._generate(prompt, system_instruction)
        spec = self.simplify_complex_subtasks(spec, task_description)
        spec = self.coalesce_redundant_subtasks(spec)
        self.record_research_outcome(
            research_trace,
            spec,
            task_name=task_name,
            output_artifacts=["spec.md"],
        )

        if task_name:
            todo_text = (
                f"# Todo Progress for task: {task_name} (spec)\n"
                f"- [x] Analyze implementation plan\n"
                f"- [x] Generate detailed technical specification\n"
            )
            write_todo_file(self.repo_path, task_name, "spec", todo_text)

        return spec
