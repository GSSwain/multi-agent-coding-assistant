"""Unit and integration tests for per-subtask complexity parsing, TaskDAG scheduling,
and local-first per-subtask model routing (Issue #51).
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.agents.spec import SpecAgent
from swainiti.context import TaskContext
from swainiti.models.local_llm import _strip_ollama_cli_thinking
from swainiti.orchestrator import Orchestrator
from swainiti.permissions import PERMISSIONS_FILE_ENV
from swainiti.stages.coding import CodingStage
from swainiti.task_dag import (
    SubTask,
    TaskDAG,
    TaskDAGCycleError,
    build_execution_order,
    normalize_complexity,
    parse_spec_subtasks,
)


class TestTaskDAGParserAndScheduler(unittest.TestCase):
    def test_parse_canonical_spec_subtasks_and_dependencies(self):
        spec = """# Technical Specification

## Overview
Order processing service.

## Implementation Tasks
- **T1**: Define data models [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: src/models.py, src/schemas.py]
  Create dataclasses for Order and OrderItem.
- **T2**: Build repository layer [COMPLEXITY: SIMPLE] [DEPENDS: T1] [FILES: src/repo.py]
  Implement CRUD helpers backed by SQLite.
- **T3**: Implement distributed idempotency state machine [COMPLEXITY: COMPLEX] [DEPENDS: T1, T2] [FILES: src/engine.py]
  Handle retries, locks, and compensation transitions safely.
"""
        subtasks = parse_spec_subtasks(spec)
        self.assertEqual(len(subtasks), 3)
        self.assertEqual([t.id for t in subtasks], ["T1", "T2", "T3"])
        self.assertEqual([t.complexity for t in subtasks], ["SIMPLE", "SIMPLE", "COMPLEX"])
        self.assertEqual(subtasks[0].depends_on, ())
        self.assertEqual(subtasks[0].target_files, ("src/models.py", "src/schemas.py"))
        self.assertEqual(subtasks[1].depends_on, ("T1",))
        self.assertEqual(subtasks[2].depends_on, ("T1", "T2"))
        self.assertIn("retries, locks", subtasks[2].description)

    def test_parse_multiline_metadata_and_inline_backtick_files(self):
        spec = """## Implementation Tasks
### T1: Scaffold API router
- Complexity: SIMPLE
- Depends on: none
- Files: `src/router.py`
  Add FastAPI router and health endpoint in `src/health.py`.

### T2: Wire auth middleware
- Complexity: VERY COMPLEX
- Depends on: T1
  Implement JWT verification in `src/auth.py`.
"""
        subtasks = parse_spec_subtasks(spec)
        self.assertEqual(len(subtasks), 2)
        self.assertEqual(subtasks[0].complexity, "SIMPLE")
        self.assertEqual(subtasks[0].target_files, ("src/router.py", "src/health.py"))
        self.assertEqual(subtasks[1].complexity, "VERY_COMPLEX")
        self.assertEqual(subtasks[1].depends_on, ("T1",))
        self.assertEqual(subtasks[1].target_files, ("src/auth.py",))

    def test_parse_ignores_code_fences_and_returns_empty_without_complexity_tags(self):
        legacy_spec = """# Specification
1. Create `app.py`
2. Add tests in `test_app.py`
```markdown
- **T1**: Example inside code fence [COMPLEXITY: SIMPLE] [DEPENDS: none]
```
"""
        self.assertEqual(parse_spec_subtasks(legacy_spec), [])

    def test_parse_preserves_letter_suffixed_and_dotted_subtask_ids(self):
        """Regression test: simplified IDs like T8A, T8B, T8.1 must not be swallowed into T7."""
        spec = """## Implementation Tasks
- **T7**: Error Handling [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: src/GlobalExceptionHandler.java]
- **T8A**: Project CRUD Logic [COMPLEXITY: SIMPLE] [DEPENDS: T7] [FILES: src/ProjectService.java]
  Implement create and read methods.
- **T8B**: Project Summary Logic [COMPLEXITY: SIMPLE] [DEPENDS: T8A] [FILES: src/ProjectService.java]
  Implement summary counts.
- **T9**: Project Service Tests [COMPLEXITY: SIMPLE] [DEPENDS: T8A, T8B] [FILES: src/ProjectServiceTest.java]
- **T9.1**: Extra Edge Case Tests [COMPLEXITY: SIMPLE] [DEPENDS: T9] [FILES: src/EdgeTest.java]
"""
        subtasks = parse_spec_subtasks(spec)
        self.assertEqual([t.id for t in subtasks], ["T7", "T8A", "T8B", "T9", "T9.1"])
        by_id = {t.id: t for t in subtasks}
        self.assertEqual(by_id["T7"].target_files, ("src/GlobalExceptionHandler.java",))
        self.assertEqual(by_id["T8A"].depends_on, ("T7",))
        self.assertEqual(by_id["T8B"].depends_on, ("T8A",))
        self.assertEqual(by_id["T9"].depends_on, ("T8A", "T8B"))
        self.assertEqual(by_id["T9.1"].depends_on, ("T9",))
        ordered = build_execution_order(subtasks)
        self.assertEqual([t.id for t in ordered], ["T7", "T8A", "T8B", "T9", "T9.1"])

    def test_diamond_dag_and_out_of_order_declaration(self):
        # Declared intentionally out of topological order: T4, T3, T2, T1
        tasks = [
            SubTask("T4", "Integration tests", "Tests", "SIMPLE", depends_on=("T2", "T3")),
            SubTask("T3", "API handler", "Handler", "MEDIUM", depends_on=("T1",)),
            SubTask("T2", "Storage adapter", "Adapter", "SIMPLE", depends_on=("T1",)),
            SubTask("T1", "Core types", "Types", "SIMPLE", depends_on=()),
        ]
        ordered = build_execution_order(tasks)
        ids = [t.id for t in ordered]
        self.assertEqual(ids[0], "T1")
        self.assertEqual(ids[-1], "T4")
        self.assertEqual(set(ids[1:3]), {"T2", "T3"})

    def test_task_dag_sequential_gating_on_dependency_completion(self):
        tasks = [
            SubTask("T1", "Models", "Models", "SIMPLE", depends_on=()),
            SubTask("T2", "Service", "Service", "MEDIUM", depends_on=("T1",)),
            SubTask("T3", "Tests", "Tests", "SIMPLE", depends_on=("T2",)),
        ]
        dag = TaskDAG(tasks, allow_cycle_break=False)

        first = dag.next_ready()
        self.assertIsNotNone(first)
        assert first is not None
        self.assertEqual(first.id, "T1")
        # Before T1 is marked completed, T1 remains the only ready task
        still_first = dag.next_ready()
        assert still_first is not None
        self.assertEqual(still_first.id, "T1")

        dag.mark_completed("T1", model_name="GEMMA (LOCAL)", coder_type="SPEC")
        second = dag.next_ready()
        assert second is not None
        self.assertEqual(second.id, "T2")

        dag.mark_completed("T2", model_name="GEMINI (REMOTE)", coder_type="SPEC")
        third = dag.next_ready()
        assert third is not None
        self.assertEqual(third.id, "T3")

        dag.mark_completed("T3", model_name="GEMMA (LOCAL)", coder_type="SPEC")
        self.assertTrue(dag.is_complete())
        self.assertIsNone(dag.next_ready())

    def test_cycle_detection_strict_and_graceful_fallback(self):
        cyclic = [
            SubTask("T1", "Step A", "A", "SIMPLE", depends_on=("T2",)),
            SubTask("T2", "Step B", "B", "MEDIUM", depends_on=("T1",)),
        ]
        with self.assertRaises(TaskDAGCycleError):
            build_execution_order(cyclic, allow_cycle_break=False)

        recovered = build_execution_order(cyclic, allow_cycle_break=True)
        self.assertEqual([t.id for t in recovered], ["T1", "T2"])

    def test_normalize_complexity_variants(self):
        self.assertEqual(normalize_complexity("simple"), "SIMPLE")
        self.assertEqual(normalize_complexity("very-complex"), "VERY_COMPLEX")
        self.assertEqual(normalize_complexity("very complex"), "VERY_COMPLEX")
        self.assertEqual(normalize_complexity("unknown", default="MEDIUM"), "MEDIUM")

    def test_parse_bare_bold_gemma_subtasks_and_strip_thinking_preamble(self):
        """Regression test for live Gemma 4 output using bare **T1**: paragraphs and Thinking... preamble."""
        live_like_spec = """Thinking...
I will plan T1-T2 tasks now.
* T1-T2 (Models): Simple
...done thinking.

### Dependency DAG Breakdown (Implementation Tasks)

**T1**: Define base data structures [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: models.py]
Create Job dataclass and JobStatus enum.

**T2**: Implement SQLite job store [COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: storage.py]
Implement SQLiteJobStore CRUD operations.

T3: Write unit tests [COMPLEXITY: SIMPLE] [DEPENDS: T1, T2] [FILES: test_queue.py]
Add unittest coverage.
"""
        tasks = parse_spec_subtasks(live_like_spec)
        self.assertEqual([t.id for t in tasks], ["T1", "T2", "T3"])
        self.assertEqual([t.complexity for t in tasks], ["SIMPLE", "MEDIUM", "SIMPLE"])
        self.assertEqual(tasks[1].depends_on, ("T1",))
        self.assertEqual(tasks[2].depends_on, ("T1", "T2"))
        self.assertEqual(
            _strip_ollama_cli_thinking("Thinking...\ninternal reasoning\n...done thinking.\n\nOK"),
            "OK",
        )

    def test_parse_next_line_bracket_tags_below_task_header(self):
        """Regression test for live Gemma output putting [COMPLEXITY: ...] [DEPENDS: ...] on the next line."""
        spec = """### 3. Implementation Tasks (Dependency DAG)

**T1**: Implement core data models
[COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: job_queue/models.py]
Define JobStatus enum and Job dataclass.

**T2**: Implement SQLite persistence layer
[COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: job_queue/storage.py]
Implement SQLiteJobStore CRUD methods.

**T3**: Unit test storage module
[COMPLEXITY: SIMPLE] [DEPENDS: T2] [FILES: test_queue.py]
Verify add_job and get_job.
"""
        tasks = parse_spec_subtasks(spec)
        self.assertEqual([t.id for t in tasks], ["T1", "T2", "T3"])
        self.assertEqual([t.complexity for t in tasks], ["SIMPLE", "MEDIUM", "SIMPLE"])
        self.assertEqual(tasks[0].depends_on, ())
        self.assertEqual(tasks[0].target_files, ("job_queue/models.py",))
        self.assertEqual(tasks[1].depends_on, ("T1",))
        self.assertEqual(tasks[2].depends_on, ("T2",))

    def test_parser_ignores_untagged_requirement_ids(self):
        """Non-task requirement IDs (R1, UC1, AC1) without complexity/depends tags must not pollute DAG."""
        spec = """# Spec
## Functional Requirements
- **R1**: Job definition with unique ID and payload.
- **R2**: SQLite persistence layer.
- **UC1**: Enqueue and dequeue a job.

## Implementation Sub-Tasks
- **T1**: Define models [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: models.py]
- **T2**: Implement SQLite store [COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: store.py]
"""
        tasks = parse_spec_subtasks(spec)
        self.assertEqual([t.id for t in tasks], ["T1", "T2"])

    def test_spec_agent_simplifies_complex_and_test_subtasks_agentically(self):
        initial_spec = """# Spec
## Implementation Tasks
- **T1**: Define models [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: models.py]
- **T2**: Build queue engine [COMPLEXITY: COMPLEX] [DEPENDS: T1] [FILES: queue_engine.py]
- **T3**: Write comprehensive unit tests [COMPLEXITY: COMPLEX] [DEPENDS: T1, T2] [FILES: test_queue.py]
"""
        refined_spec = """# Spec
## Implementation Tasks
- **T1**: Define models [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: models.py]
- **T2**: Implement queue enqueue helper [COMPLEXITY: SIMPLE] [DEPENDS: T1] [FILES: queue_engine.py]
- **T3**: Implement queue retry and dispatch [COMPLEXITY: MEDIUM] [DEPENDS: T2] [FILES: queue_engine.py]
- **T4**: Write unit tests for models and queue [COMPLEXITY: SIMPLE] [DEPENDS: T1, T3] [FILES: test_queue.py]
"""
        client = mock.MagicMock()
        client.generate.side_effect = [initial_spec, refined_spec]
        old_mode = config.RESEARCHER_MODE
        config.RESEARCHER_MODE = "off"
        try:
            agent = SpecAgent(client)
            out = agent.run("Build queue with tests", "1. Build queue")
        finally:
            config.RESEARCHER_MODE = old_mode

        self.assertEqual(client.generate.call_count, 2)
        tasks = parse_spec_subtasks(out)
        self.assertEqual([t.id for t in tasks], ["T1", "T2", "T3", "T4"])
        self.assertEqual(tasks[-1].complexity, "SIMPLE")
        self.assertNotIn("COMPLEX", [t.complexity for t in tasks])

    def test_spec_agent_skips_refinement_when_no_complex_or_non_simple_tests(self):
        clean_spec = """# Spec
## Implementation Tasks
- **T1**: Define models [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: models.py]
- **T2**: Wire service [COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: service.py]
- **T3**: Unit tests [COMPLEXITY: SIMPLE] [DEPENDS: T1, T2] [FILES: test_service.py]
"""
        client = mock.MagicMock()
        client.generate.return_value = clean_spec
        old_mode = config.RESEARCHER_MODE
        config.RESEARCHER_MODE = "off"
        try:
            agent = SpecAgent(client)
            out = agent.run("Build service", "1. Build service")
        finally:
            config.RESEARCHER_MODE = old_mode

        self.assertEqual(client.generate.call_count, 1)
        self.assertEqual(out, clean_spec)

    def test_spec_agent_keeps_original_spec_if_refinement_introduces_cycle(self):
        initial_spec = """# Spec
## Implementation Tasks
- **T1**: Core engine [COMPLEXITY: COMPLEX] [DEPENDS: none] [FILES: engine.py]
"""
        cyclic_spec = """# Spec
## Implementation Tasks
- **T1**: Part A [COMPLEXITY: SIMPLE] [DEPENDS: T2] [FILES: engine.py]
- **T2**: Part B [COMPLEXITY: SIMPLE] [DEPENDS: T1] [FILES: engine.py]
"""
        client = mock.MagicMock()
        client.generate.side_effect = [initial_spec, cyclic_spec]
        old_mode = config.RESEARCHER_MODE
        config.RESEARCHER_MODE = "off"
        try:
            agent = SpecAgent(client)
            out = agent.run("Build engine", "1. Build engine")
        finally:
            config.RESEARCHER_MODE = old_mode

        self.assertEqual(out, initial_spec)


class TestPerSubtaskRoutingAndExecution(unittest.TestCase):
    def setUp(self):
        from tests.fake_llm import patch_fake_llm

        self.old_perm_env = os.environ.get(PERMISSIONS_FILE_ENV)
        self.old_researcher = config.RESEARCHER_MODE
        config.RESEARCHER_MODE = "off"
        self._fake_ctx = patch_fake_llm()
        self._fake_ctx.__enter__()
        self._gemini_key_patch = mock.patch.object(
            config, "get_gemini_api_key", return_value="test-gemini-key"
        )
        self._claude_key_patch = mock.patch.object(
            config, "get_claude_api_key", return_value="test-claude-key"
        )
        self._gemini_key_patch.start()
        self._claude_key_patch.start()
        self.tmpdir = tempfile.TemporaryDirectory(prefix="swainiti-dag-test-")
        self.repo = Path(self.tmpdir.name)
        os.environ[PERMISSIONS_FILE_ENV] = str(self.repo / ".swainiti" / "perms.json")

    def tearDown(self):
        self._claude_key_patch.stop()
        self._gemini_key_patch.stop()
        self._fake_ctx.__exit__(None, None, None)
        config.RESEARCHER_MODE = self.old_researcher
        if self.old_perm_env is None:
            os.environ.pop(PERMISSIONS_FILE_ENV, None)
        else:
            os.environ[PERMISSIONS_FILE_ENV] = self.old_perm_env
        self.tmpdir.cleanup()

    def test_mixed_dag_routes_simple_locally_and_passes_upstream_files(self):
        orch = Orchestrator(repo_path=str(self.repo))
        coding_stage = CodingStage(orch)
        spec = """# Spec
## Implementation Tasks
- **T3**: Write unit tests [COMPLEXITY: SIMPLE] [DEPENDS: T2] [FILES: test_app.py]
  Add basic unit tests covering core logic.
- **T1**: Define DTO models [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: models.py]
  Create data structures in models.py.
- **T2**: Implement concurrency engine [COMPLEXITY: COMPLEX] [DEPENDS: T1] [FILES: engine.py]
  Build thread-safe transaction engine using models.py.
"""
        tc = TaskContext(
            task="Build order engine", task_name="build-order-engine", repo_path=str(self.repo)
        )
        tc.complexity = "COMPLEX"

        observed_calls = []

        def fake_run_coder_step(
            *,
            coder_type,
            task_description,
            plan,
            spec,
            repo_files_content,
            client,
            model_name,
            task_context,
            nudge=None,
            skip_research=False,
            complexity=None,
            phase=None,
        ):
            observed_calls.append(
                {
                    "coder_type": coder_type,
                    "model_name": model_name,
                    "client_type": type(client).__name__,
                    "seen_files": sorted(repo_files_content.keys()),
                    "prompt": task_description,
                    "skip_research": skip_research,
                }
            )
            if "Sub-Task T1" in task_description:
                files = {"models.py": "class Order:\n    pass\n"}
            elif "Sub-Task T2" in task_description:
                files = {"engine.py": "from models import Order\n"}
            else:
                files = {"test_app.py": "def test_ok():\n    assert True\n"}
            return files, {}, "ok"

        with (
            mock.patch.object(orch, "_is_gemini_online", return_value=True),
            mock.patch.object(orch, "_is_claude_online", return_value=True),
            mock.patch.object(coding_stage, "run_coder_step", side_effect=fake_run_coder_step),
        ):
            gen_files, _, _ = coding_stage.execute_subtask_dag(
                task_description="Build order engine",
                plan="1. Build models, engine, tests",
                spec=spec,
                repo_files_content={"README.md": "# Repo"},
                default_client=mock.MagicMock(),
                default_model_name="CLAUDE (REMOTE)",
                task_context=tc,
                model_override=None,
            )

        # Executed in topological order: T1 -> T2 -> T3 (despite T3 listed first in spec)
        self.assertEqual(len(observed_calls), 3)
        self.assertIn("Sub-Task T1", observed_calls[0]["prompt"])
        self.assertIn("Sub-Task T2", observed_calls[1]["prompt"])
        self.assertIn("Sub-Task T3", observed_calls[2]["prompt"])

        # Local-first routing: all DAG sub-tasks use SpecCoder (spec already exists);
        # T1 & T3 (SIMPLE) stay local on LOCAL (<model>), T2 (COMPLEX) escalates to CLAUDE (REMOTE)
        self.assertEqual(observed_calls[0]["coder_type"], "SPEC")
        self.assertTrue(observed_calls[0]["model_name"].startswith("LOCAL"))
        self.assertEqual(observed_calls[1]["coder_type"], "SPEC")
        self.assertEqual(observed_calls[1]["model_name"], "CLAUDE (REMOTE)")
        self.assertEqual(observed_calls[2]["coder_type"], "SPEC")
        self.assertTrue(observed_calls[2]["model_name"].startswith("LOCAL"))

        # Upstream generated files flow into downstream sub-tasks
        self.assertEqual(observed_calls[0]["seen_files"], ["README.md"])
        self.assertEqual(observed_calls[1]["seen_files"], ["README.md", "models.py"])
        self.assertEqual(observed_calls[2]["seen_files"], ["README.md", "engine.py", "models.py"])

        # All files merged & staged incrementally
        self.assertEqual(sorted(gen_files.keys()), ["engine.py", "models.py", "test_app.py"])
        staging_dir = self.repo / ".swainiti" / tc.task_name / "staging"
        self.assertTrue((staging_dir / "models.py").is_file())
        self.assertTrue((staging_dir / "engine.py").is_file())
        self.assertTrue((staging_dir / "test_app.py").is_file())

        # coder.todo has all 3 DAG items marked completed [x]
        todo_text = (self.repo / ".swainiti" / tc.task_name / "coder.todo").read_text(
            encoding="utf-8"
        )
        self.assertIn("- [x] T1:", todo_text)
        self.assertIn("- [x] T2:", todo_text)
        self.assertIn("- [x] T3:", todo_text)
        self.assertNotIn("- [ ]", todo_text)

        # progress.md & task.json record Sub-Tasks (DAG)
        progress_md = (self.repo / ".swainiti" / tc.task_name / "progress.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("Sub-Tasks (DAG):", progress_md)
        self.assertIn("T1", progress_md)
        self.assertIn("LOCAL", progress_md)
        self.assertIn("CLAUDE (REMOTE)", progress_md)

        task_json = json.loads(
            (self.repo / ".swainiti" / tc.task_name / "task.json").read_text(encoding="utf-8")
        )
        self.assertEqual(len(task_json["stages"]["coding_dag"]["subtasks"]), 3)
        self.assertEqual(len(task_json["stages"]["coding_dag"]["context"]["subtask_executions"]), 3)

    def test_gemini_override_routes_subtask_tiers_correctly(self):
        orch = Orchestrator(repo_path=str(self.repo))
        coding_stage = CodingStage(orch)
        spec = """## Implementation Tasks
- **T1**: Config boilerplate [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: cfg.py]
- **T2**: Complex scheduler [COMPLEXITY: COMPLEX] [DEPENDS: T1] [FILES: sched.py]
"""
        tc = TaskContext(task="Task", task_name="gemini-tier-dag", repo_path=str(self.repo))
        tc.complexity = "COMPLEX"
        models_used = []

        def fake_run_coder_step(**kwargs):
            models_used.append(
                (kwargs["coder_type"], kwargs["model_name"], getattr(kwargs["client"], "model", ""))
            )
            return {"a.py": "x = 1\n"}, {}, "ok"

        with (
            mock.patch.object(orch, "_is_gemini_online", return_value=True),
            mock.patch.object(coding_stage, "run_coder_step", side_effect=fake_run_coder_step),
        ):
            coding_stage.execute_subtask_dag(
                task_description="Task",
                plan="Plan",
                spec=spec,
                repo_files_content={},
                default_client=mock.MagicMock(),
                default_model_name="GEMINI",
                task_context=tc,
                model_override="gemini",
            )

        self.assertEqual(models_used[0][0], "SPEC")
        self.assertEqual(models_used[0][2], config.GEMINI_MODEL)
        self.assertEqual(models_used[1][0], "SPEC")
        self.assertEqual(models_used[1][2], config.GEMINI_COMPLEX_MODEL)

    def test_end_to_end_workflow_with_user_edited_spec_keeps_all_simple_local(self):
        """Simulate user editing spec.md during HITL approval to downgrade T2 -> SIMPLE."""
        orch = Orchestrator(repo_path=str(self.repo))

        def hitl_downgrade_spec(kind, _msg, payload):
            if kind == "spec_approval":
                spec_path = self.repo / payload["spec_path"]
                content = spec_path.read_text(encoding="utf-8")
                spec_path.write_text(
                    content.replace("[COMPLEXITY: MEDIUM]", "[COMPLEXITY: SIMPLE]"),
                    encoding="utf-8",
                )
                return ""
            return "y"

        with (
            mock.patch.object(orch, "_is_gemini_online", return_value=True),
            mock.patch.object(orch, "_is_claude_online", return_value=True),
        ):
            result = orch.run_task(
                "Build a Flask REST API with SQL database integration in app.py",
                model_override=None,
                skip_permission_gate=True,
                interactive=False,
                auto_approve_spec=False,
                hitl_handler=hitl_downgrade_spec,
            )

        self.assertEqual(result.status, "completed")
        tasks = orch.task_store.load_tasks()
        self.assertTrue(tasks)
        execs = tasks[0].get("subtask_executions") or []
        self.assertGreaterEqual(len(execs), 2)
        # Because user edited T2 from MEDIUM -> SIMPLE, EVERY sub-task stayed local via SpecCoder!
        for rec in execs:
            self.assertEqual(rec["complexity"], "SIMPLE")
            self.assertEqual(rec["coder_type"], "SPEC")
            self.assertTrue(rec["model_name"].startswith("LOCAL"))
            self.assertEqual(rec["status"], "completed")

    def test_legacy_untagged_spec_falls_back_to_single_pass(self):
        orch = Orchestrator(repo_path=str(self.repo))
        coding_stage = CodingStage(orch)
        tc = TaskContext(task="Legacy task", task_name="legacy-task", repo_path=str(self.repo))
        tc.complexity = "MEDIUM"

        with (
            mock.patch.object(
                coding_stage,
                "execute_subtask_dag",
                side_effect=AssertionError("DAG should not run for untagged legacy spec"),
            ),
            mock.patch.object(
                coding_stage,
                "run_coder_step",
                return_value=({"app.py": "x = 1\n"}, {}, "ok"),
            ) as mock_single,
            mock.patch.object(
                coding_stage,
                "completion_verification_loop",
                return_value=({"app.py": "x = 1\n"}, {}),
            ),
        ):
            files, _ = coding_stage.code_and_verify(
                task_description="Legacy task",
                plan="1. Create app.py",
                spec="# Legacy Spec\nImplement app.py without complexity tags.",
                complexity="MEDIUM",
                repo_files_content={},
                client=mock.MagicMock(),
                model_name="GEMINI (REMOTE)",
                task_context=tc,
            )

        mock_single.assert_called_once()
        self.assertIn("app.py", files)

    def test_coalesce_same_file_subtasks_merges_sequential_single_file_tasks(self):
        from swainiti.task_dag import coalesce_same_file_subtasks

        fragmented_spec = """# Spec
## Implementation Tasks
- **T1**: Calculate total quantity [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: billing/calculator.py]
  Sum item quantities.
- **T2**: Apply bulk discount [COMPLEXITY: SIMPLE] [DEPENDS: T1] [FILES: billing/calculator.py]
  Multiply subtotal by 0.9 when quantity >= 10.
- **T3**: Round total [COMPLEXITY: SIMPLE] [DEPENDS: T2] [FILES: billing/calculator.py]
  Preserve 2-decimal rounding.
- **T4**: Test standard invoice [COMPLEXITY: SIMPLE] [DEPENDS: T3] [FILES: tests/test_billing.py]
  Verify orders under 10 unchanged.
- **T5**: Test bulk discount [COMPLEXITY: SIMPLE] [DEPENDS: T4] [FILES: tests/test_billing.py]
  Verify orders >= 10 discounted.
"""
        subtasks = parse_spec_subtasks(fragmented_spec)
        merged = coalesce_same_file_subtasks(subtasks)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0].id, "T1")
        self.assertEqual(merged[0].complexity, "SIMPLE")
        self.assertEqual(merged[0].target_files, ("billing/calculator.py",))
        self.assertIn("Calculate total quantity", merged[0].description)
        self.assertIn("Apply bulk discount", merged[0].description)
        self.assertIn("Round total", merged[0].description)
        self.assertEqual(merged[1].id, "T4")
        self.assertEqual(merged[1].depends_on, ("T1",))
        self.assertEqual(merged[1].target_files, ("tests/test_billing.py",))

        # Intentional mixed-complexity split on the same file stays separate
        mixed = parse_spec_subtasks(
            "# Spec\n## Implementation Tasks\n"
            "- **T1**: Simple helper [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: engine.py]\n"
            "- **T2**: Core algorithm [COMPLEXITY: MEDIUM] [DEPENDS: T1] [FILES: engine.py]\n"
        )
        self.assertEqual(len(coalesce_same_file_subtasks(mixed)), 2)

        client = mock.MagicMock()
        client.generate.return_value = fragmented_spec
        agent = SpecAgent(client)
        out = agent.run("Update billing", "1. Update billing")
        self.assertEqual(client.generate.call_count, 1)
        out_tasks = parse_spec_subtasks(out)
        self.assertEqual(len(out_tasks), 2)
        self.assertEqual(out_tasks[1].depends_on, ("T1",))

    def test_replace_implementation_tasks_section_handles_h3_heading(self):
        from swainiti.task_dag import replace_implementation_tasks_section

        spec = (
            "## Spec Title\n\n"
            "### Implementation Tasks\n"
            "- **T1**: First [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: billing/calculator.py]\n"
            "- **T2**: Second [COMPLEXITY: SIMPLE] [DEPENDS: T1] [FILES: tests/test_billing.py]\n"
            "- **T3**: Third [COMPLEXITY: SIMPLE] [DEPENDS: T2] [FILES: tests/test_billing.py]\n\n"
            "### File Changes Specification\n"
            "Keep this section untouched.\n"
        )
        new_md = (
            "- **T1**: First [COMPLEXITY: SIMPLE] [DEPENDS: none] [FILES: billing/calculator.py]\n"
            "- **T2**: Combined tests [COMPLEXITY: SIMPLE] [DEPENDS: T1] [FILES: tests/test_billing.py]"
        )
        updated = replace_implementation_tasks_section(spec, new_md)
        self.assertEqual(updated.count("Implementation Tasks"), 1)
        self.assertIn("### File Changes Specification", updated)
        self.assertIn("Keep this section untouched.", updated)
        self.assertEqual(len(parse_spec_subtasks(updated)), 2)


if __name__ == "__main__":
    unittest.main()
