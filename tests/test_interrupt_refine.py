"""Tests for mid-task interrupt handling, delta/intent refinement, double-checking, and WIP cleanup (#81)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any, Dict, List
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.adk_runner import default_console_interrupt_handler
from swainiti.agents.refiner import TaskRefinerAgent, fallback_analyze_delta
from swainiti.main import resume_task_by_id
from swainiti.orchestrator import Orchestrator
from swainiti.permissions import PERMISSIONS_FILE_ENV
from swainiti.schemas import TaskRefinementOutput
from swainiti.task_refiner import (
    InterruptDecision,
    WorkflowCheckpoint,
    compute_unified_diff,
    format_resume_command,
    should_double_check_with_user,
    summarize_diff_stats,
)
from swainiti.test_runner import BuildTestResult
from tests.fake_llm import patch_fake_llm


class _StubRefinerClient:
    """Minimal stub LLM client returning controlled JSON/markdown responses for TaskRefinerAgent."""

    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.prompts: List[str] = []

    def generate(self, prompt: str, system_instruction: str = "", **kwargs: Any) -> str:
        self.prompts.append(prompt)
        if self.responses:
            return self.responses.pop(0)
        return "{}"


class TestDeltaAndIntentUtilities(unittest.TestCase):
    def test_compute_unified_diff_and_stats(self):
        old_plan = "1. Create api.py using SQLite\n2. Add GET /items\n"
        new_plan = "1. Create api.py using PostgreSQL\n2. Add GET /items\n3. Add rate limiting\n"
        diff = compute_unified_diff(old_plan, new_plan, "plan.md")
        self.assertIn("-1. Create api.py using SQLite", diff)
        self.assertIn("+1. Create api.py using PostgreSQL", diff)
        self.assertIn("+3. Add rate limiting", diff)
        added, removed = summarize_diff_stats(diff)
        self.assertEqual(added, 2)
        self.assertEqual(removed, 1)

        # Identical (even with CRLF vs LF) produces empty diff
        self.assertEqual(compute_unified_diff("line1\r\nline2", "line1\nline2", "plan.md"), "")

    def test_should_double_check_with_user_heuristics(self):
        clean_minor = TaskRefinementOutput(
            change_summary="Rename helper",
            inferred_intent="Rename foo to bar",
            change_scope="MINOR_ADJUSTMENT",
            restart_from="coder",
            needs_confirmation=False,
            confidence="HIGH",
        )
        self.assertFalse(
            should_double_check_with_user(
                clean_minor, plan_changed=False, spec_changed=True, staged_files=["app.py"]
            )
        )

        # Low/medium confidence triggers double-check
        med_conf = clean_minor.model_copy(update={"confidence": "MEDIUM"})
        self.assertTrue(should_double_check_with_user(med_conf))

        # Obsolete staged files trigger double-check
        with_obsolete = clean_minor.model_copy(update={"obsolete_files": ["legacy.py"]})
        self.assertTrue(should_double_check_with_user(with_obsolete))

        # PLAN_PIVOT triggers double-check
        pivot = clean_minor.model_copy(update={"change_scope": "PLAN_PIVOT"})
        self.assertTrue(should_double_check_with_user(pivot))

        # Dual edits to plan.md and spec.md trigger double-check
        self.assertTrue(
            should_double_check_with_user(clean_minor, plan_changed=True, spec_changed=True)
        )

    def test_refiner_agent_parses_structured_delta_and_intent(self):
        payload = {
            "change_summary": "Switched storage from SQLite to PostgreSQL and dropped sqlite_store.py",
            "inferred_intent": "Use PostgreSQL as the backing datastore instead of SQLite.",
            "change_scope": "SPEC_UPDATE",
            "restart_from": "coder",
            "affected_files": ["db.py", "app.py"],
            "obsolete_files": ["sqlite_store.py"],
            "updated_task_description": "Build REST API backed by PostgreSQL",
            "coder_delta_instructions": "Replace sqlite3 calls with psycopg2 pool in db.py",
            "needs_confirmation": True,
            "clarifying_questions": ["Should we target psycopg3 or SQLAlchemy?"],
            "confidence": "MEDIUM",
        }
        client = _StubRefinerClient([json.dumps(payload)])
        agent = TaskRefinerAgent(client)
        diff = compute_unified_diff("Use SQLite", "Use PostgreSQL", "spec.md")
        result = agent.analyze_delta(
            original_task="Build REST API",
            current_stage="coded",
            spec_diff=diff,
            staged_files=["app.py", "sqlite_store.py"],
        )
        self.assertEqual(result.change_scope, "SPEC_UPDATE")
        self.assertEqual(result.restart_from, "coder")
        self.assertEqual(result.obsolete_files, ["sqlite_store.py"])
        self.assertTrue(result.needs_confirmation)
        self.assertEqual(len(result.clarifying_questions), 1)
        self.assertIn("Use PostgreSQL", client.prompts[0])

    def test_refiner_agent_fallback_when_client_unavailable(self):
        result = fallback_analyze_delta(
            original_task="Build CLI tool",
            current_stage="coded",
            plan_diff=compute_unified_diff("Use argparse", "Use click", "plan.md"),
            staged_files=["cli.py"],
            has_spec=True,
        )
        self.assertEqual(result.change_scope, "PLAN_PIVOT")
        self.assertEqual(result.restart_from, "spec")
        self.assertTrue(result.needs_confirmation)
        self.assertIn("plan.md updated", result.change_summary)

    def test_workspace_cleanup_task_and_task_store_delete(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            record = orch.task_store.create_task("Temp task", task_name="temp-task")
            orch.workspace.write_file(".swainiti/temp-task/plan.md", "# Plan\n")
            orch.workspace.flush_to_staging("temp-task", {"foo.py": "x = 1\n"})
            self.assertTrue(
                os.path.exists(os.path.join(tmpdir, ".swainiti", "temp-task", "staging"))
            )

            removed, rel = orch.workspace.cleanup_task("temp-task")
            self.assertTrue(removed)
            self.assertEqual(rel, ".swainiti/temp-task")
            self.assertFalse(os.path.exists(os.path.join(tmpdir, ".swainiti", "temp-task")))

            self.assertIsNotNone(orch.task_store.get_task_by_id(record["task_id"]))
            self.assertTrue(orch.task_store.delete_task(record["task_id"]))
            self.assertIsNone(orch.task_store.get_task_by_id(record["task_id"]))

    def test_format_resume_command(self):
        self.assertEqual(
            format_resume_command("abc123456789", os.getcwd()), "swainiti --resume abc123456789"
        )
        other_cmd = format_resume_command("abc123456789", "/tmp/some-other-repo")
        self.assertIn("--resume abc123456789", other_cmd)
        self.assertIn("--repo", other_cmd)


class TestInterruptPauseRefineStopWorkflow(unittest.TestCase):
    def setUp(self):
        self.old_researcher = config.RESEARCHER_MODE
        self.old_perm_env = os.environ.get(PERMISSIONS_FILE_ENV)
        config.RESEARCHER_MODE = "off"
        self._fake_ctx = patch_fake_llm()
        self._fake_ctx.__enter__()

    def tearDown(self):
        self._fake_ctx.__exit__(None, None, None)
        config.RESEARCHER_MODE = self.old_researcher
        if self.old_perm_env is None:
            os.environ.pop(PERMISSIONS_FILE_ENV, None)
        else:
            os.environ[PERMISSIONS_FILE_ENV] = self.old_perm_env

    def test_interrupt_continue_resumes_and_completes_without_replanning(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)
            orig_run_coder = orch.pipeline.coding_stage.run_coder_step
            interrupted_once = {"done": False}
            events_seen: List[str] = []

            def flaky_coder(*args: Any, **kwargs: Any):
                if not interrupted_once["done"]:
                    interrupted_once["done"] = True
                    raise KeyboardInterrupt()
                return orig_run_coder(*args, **kwargs)

            def handle_interrupt(event: str, payload: Dict[str, Any]) -> Any:
                events_seen.append(event)
                return InterruptDecision(action="continue")

            with (
                mock.patch.object(
                    orch.pipeline.coding_stage, "run_coder_step", side_effect=flaky_coder
                ),
                mock.patch.object(
                    orch.pipeline.planning_stage,
                    "plan_task",
                    wraps=orch.pipeline.planning_stage.plan_task,
                ) as plan_spy,
            ):
                result = orch.run_task(
                    "Create a simple greeting function in greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    interrupt_handler=handle_interrupt,
                )

            self.assertEqual(events_seen, ["menu"])
            self.assertEqual(result.status, "completed")
            self.assertTrue(result.is_approved)
            # plan_task ran only once before interrupt; resuming reused saved plan.md
            self.assertEqual(plan_spy.call_count, 1)

    def test_interrupt_stop_keep_work_saves_wip_and_allows_direct_id_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)

            with (
                mock.patch.object(
                    orch.pipeline.qa_stage, "run_qa_gate_step", side_effect=KeyboardInterrupt()
                ),
                mock.patch.object(
                    orch.display, "show_resume_hint", wraps=orch.display.show_resume_hint
                ) as hint_spy,
            ):
                result = orch.run_task(
                    "Create a simple greeting function in greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    interrupt_handler=lambda event, _payload: InterruptDecision(
                        action="stop", keep_work=True
                    ),
                )

            self.assertEqual(result.status, "paused")
            self.assertTrue(result.cancelled)
            self.assertTrue(result.task_id)
            hint_spy.assert_called_once()
            self.assertIn(result.task_id, hint_spy.call_args[0][0])

            # WIP staged files & TaskStore record are preserved
            saved = orch.task_store.get_task_by_id(result.task_id)
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved["status"], "paused")
            self.assertTrue(orch.workspace.list_staging_files(result.task_name))

            # Direct ID resume completes cleanly
            resumed = resume_task_by_id(orch, result.task_id, model_override="gemma")
            self.assertTrue(resumed)
            completed = orch.task_store.get_task_by_id(result.task_id)
            self.assertIsNotNone(completed)
            assert completed is not None
            self.assertEqual(completed["status"], "completed")

    def test_interrupt_stop_discard_cleans_up_wip_and_task_record(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)

            with mock.patch.object(
                orch.pipeline.qa_stage, "run_qa_gate_step", side_effect=KeyboardInterrupt()
            ):
                result = orch.run_task(
                    "Create a simple greeting function in greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    interrupt_handler=lambda event, _payload: InterruptDecision(
                        action="stop", keep_work=False
                    ),
                )

            self.assertEqual(result.status, "stopped_cleaned")
            self.assertTrue(result.cancelled)
            self.assertFalse(os.path.exists(os.path.join(tmpdir, ".swainiti", result.task_name)))
            self.assertEqual(orch.task_store.load_tasks(), [])
            # Target workspace was never modified
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "output_gemma.py")))

    def test_interrupt_refine_detects_delta_double_checks_and_applies_targeted_update(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)
            orig_qa = orch.pipeline.qa_stage.run_qa_gate_step
            interrupted_once = {"done": False}
            confirm_payloads: List[Dict[str, Any]] = []
            analyze_calls: List[Dict[str, Any]] = []

            def interrupt_on_first_qa(*args: Any, **kwargs: Any):
                if not interrupted_once["done"]:
                    interrupted_once["done"] = True
                    raise KeyboardInterrupt()
                return orig_qa(*args, **kwargs)

            def fake_analyze_delta(self_ref: Any, **kwargs: Any) -> TaskRefinementOutput:
                analyze_calls.append(dict(kwargs))
                if not kwargs.get("clarification_answers"):
                    return TaskRefinementOutput(
                        change_summary="Added farewell helper requirement to plan.md",
                        inferred_intent="Add a farewell() function alongside greet()",
                        change_scope="MINOR_ADJUSTMENT",
                        restart_from="coder",
                        affected_files=["output_gemma.py"],
                        obsolete_files=[],
                        updated_task_description="Create greeting and farewell functions in greet.py",
                        coder_delta_instructions="Add farewell(name) to output_gemma.py while preserving greet()",
                        needs_confirmation=True,
                        clarifying_questions=["Should farewell() return 'Goodbye, <name>!'?"],
                        confidence="MEDIUM",
                    )
                return TaskRefinementOutput(
                    change_summary="Added farewell(name) returning 'Goodbye, <name>!'",
                    inferred_intent="Add farewell(name) returning 'Goodbye, <name>!' alongside greet()",
                    change_scope="MINOR_ADJUSTMENT",
                    restart_from="coder",
                    affected_files=["output_gemma.py"],
                    obsolete_files=[],
                    updated_task_description="Create greeting and farewell functions in greet.py",
                    coder_delta_instructions="Add farewell(name) returning 'Goodbye, <name>!' to output_gemma.py",
                    needs_confirmation=False,
                    clarifying_questions=[],
                    confidence="HIGH",
                )

            confirm_round = {"n": 0}

            def handle_interrupt(event: str, payload: Dict[str, Any]) -> Any:
                if event == "menu":
                    # Simulate user editing plan.md on disk while paused
                    plan_path = payload["plan_path"]
                    assert plan_path is not None
                    current_plan = orch.workspace.read_file(plan_path)
                    return InterruptDecision(
                        action="refine",
                        edited_plan=current_plan + "\n3. Add farewell(name) helper\n",
                        user_instructions="Also add a farewell helper",
                    )
                if event == "confirm_refinement":
                    confirm_payloads.append(payload)
                    confirm_round["n"] += 1
                    if confirm_round["n"] == 1:
                        # Answer the clarifying question
                        return "Yes, return 'Goodbye, <name>!'"
                    return "y"
                return "y"

            with (
                mock.patch.object(
                    orch.pipeline.qa_stage, "run_qa_gate_step", side_effect=interrupt_on_first_qa
                ),
                mock.patch.object(
                    TaskRefinerAgent, "analyze_delta", autospec=True, side_effect=fake_analyze_delta
                ),
                mock.patch.object(
                    orch.pipeline.coding_stage,
                    "nudge_coder",
                    wraps=orch.pipeline.coding_stage.nudge_coder,
                ) as nudge_spy,
            ):
                result = orch.run_task(
                    "Create a simple greeting function in greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    interrupt_handler=handle_interrupt,
                )

            self.assertEqual(result.status, "completed")
            self.assertTrue(result.is_approved)
            # Analyzer ran twice: initial delta + after user answered clarifying question
            self.assertEqual(len(analyze_calls), 2)
            self.assertIn("+3. Add farewell(name) helper", analyze_calls[0]["plan_diff"])
            self.assertIn("Goodbye", analyze_calls[1]["clarification_answers"])
            # Double-check confirmation fired with needs_double_check=True on round 1
            self.assertEqual(len(confirm_payloads), 2)
            self.assertTrue(confirm_payloads[0]["needs_double_check"])
            # Targeted refinement applied via nudge_coder on top of staged files
            self.assertGreaterEqual(nudge_spy.call_count, 1)
            self.assertEqual(len(result.refinements), 1)
            self.assertIn("farewell", result.refinements[0]["inferred_intent"])

    def test_interrupt_refine_major_rewrite_clears_staging_and_replans(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)
            orig_qa = orch.pipeline.qa_stage.run_qa_gate_step
            interrupted_once = {"done": False}

            def interrupt_on_first_qa(*args: Any, **kwargs: Any):
                if not interrupted_once["done"]:
                    interrupted_once["done"] = True
                    raise KeyboardInterrupt()
                return orig_qa(*args, **kwargs)

            def fake_major_rewrite(self_ref: Any, **kwargs: Any) -> TaskRefinementOutput:
                return TaskRefinementOutput(
                    change_summary="Complete pivot to calculator utility",
                    inferred_intent="Build a calculator module instead of greeting helper",
                    change_scope="MAJOR_REWRITE",
                    restart_from="plan",
                    affected_files=["calc.py"],
                    obsolete_files=["output_gemma.py"],
                    updated_task_description="Create a simple calculator in calc.py",
                    needs_confirmation=True,
                    confidence="HIGH",
                )

            with (
                mock.patch.object(
                    orch.pipeline.qa_stage, "run_qa_gate_step", side_effect=interrupt_on_first_qa
                ),
                mock.patch.object(
                    TaskRefinerAgent, "analyze_delta", autospec=True, side_effect=fake_major_rewrite
                ),
                mock.patch.object(
                    orch.pipeline.planning_stage,
                    "plan_task",
                    wraps=orch.pipeline.planning_stage.plan_task,
                ) as plan_spy,
            ):
                result = orch.run_task(
                    "Create a simple greeting function in greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    interrupt_handler=lambda ev, _p: (
                        InterruptDecision(
                            action="refine", user_instructions="Build a calculator instead"
                        )
                        if ev == "menu"
                        else "y"
                    ),
                )

            self.assertEqual(result.status, "completed")
            # plan_task ran twice: initial + replan after MAJOR_REWRITE
            self.assertEqual(plan_spy.call_count, 2)

    def test_interrupt_non_interactive_pauses_and_prints_resume_command(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)

            with (
                mock.patch.object(
                    orch.pipeline.qa_stage, "run_qa_gate_step", side_effect=KeyboardInterrupt()
                ),
                mock.patch.object(
                    orch.display, "show_resume_hint", wraps=orch.display.show_resume_hint
                ) as hint_spy,
            ):
                result = orch.run_task(
                    "Create a simple greeting function in greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=False,
                )

            self.assertEqual(result.status, "paused")
            self.assertTrue(result.cancelled)
            self.assertTrue(result.task_id)
            hint_spy.assert_called_once()

    def test_default_console_interrupt_handler_menu_and_confirmation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(repo_path=tmpdir)
            cp = WorkflowCheckpoint(
                task_id="abc123456789",
                task_name="demo",
                task_description="Demo task",
                stage="coded",
                generated_files={"app.py": "x = 1\n"},
            )
            payload = {
                "checkpoint": cp,
                "plan_path": ".swainiti/demo/plan.md",
                "spec_path": ".swainiti/demo/spec.md",
                "staged_files": ["app.py"],
                "display": orch.display,
            }

            # Stop + discard (n)
            with mock.patch("swainiti.orchestrator.Prompt.ask", side_effect=["stop", "n"]):
                dec = default_console_interrupt_handler("menu", payload)
            self.assertEqual(dec.action, "stop")
            self.assertFalse(dec.keep_work)

            # Refine with instructions
            with mock.patch(
                "swainiti.orchestrator.Prompt.ask", side_effect=["refine", "Add logging to app.py"]
            ):
                dec = default_console_interrupt_handler("menu", payload)
            self.assertEqual(dec.action, "refine")
            self.assertEqual(dec.user_instructions, "Add logging to app.py")

            # Confirm refinement when double-check required
            analysis = TaskRefinementOutput(
                change_summary="Add logging",
                inferred_intent="Add structured logging",
                change_scope="MINOR_ADJUSTMENT",
                restart_from="coder",
                needs_confirmation=True,
                confidence="MEDIUM",
            )
            with mock.patch("swainiti.orchestrator.Prompt.ask", return_value="y"):
                reply = default_console_interrupt_handler(
                    "confirm_refinement",
                    {
                        "analysis": analysis,
                        "plan_diff": "",
                        "spec_diff": "+add logging",
                        "needs_double_check": True,
                        "display": orch.display,
                    },
                )
            self.assertEqual(reply, "y")

    def test_interrupt_refine_removes_obsolete_staged_files_during_spec_update(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)
            interrupted_once = {"done": False}

            def fake_qa_step(*args: Any, **kwargs: Any):
                if not interrupted_once["done"]:
                    interrupted_once["done"] = True
                    # Seed an extra staged file before interrupt
                    gen_files = kwargs["generated_files"]
                    gen_files["obsolete_helper.py"] = "def unused(): pass\n"
                    orch.workspace.flush_to_staging(kwargs["task_context"].task_name, gen_files)
                    raise KeyboardInterrupt()
                return (
                    "passed",
                    BuildTestResult(
                        compiled=True, built=True, tests_passed=True, tests_run=1, summary="OK"
                    ),
                    None,
                    {},
                )

            def fake_analyze(self_ref: Any, **kwargs: Any) -> TaskRefinementOutput:
                return TaskRefinementOutput(
                    change_summary="Removed obsolete_helper.py from plan",
                    inferred_intent="Drop obsolete_helper.py and keep main implementation",
                    change_scope="SPEC_UPDATE",
                    restart_from="coder",
                    affected_files=["output_gemma.py"],
                    obsolete_files=["obsolete_helper.py"],
                    updated_task_description="Create greeting function without obsolete helper",
                    coder_delta_instructions="Ensure obsolete_helper.py is not imported",
                    needs_confirmation=False,
                    confidence="HIGH",
                )

            with (
                mock.patch.object(
                    orch.pipeline.qa_stage, "run_qa_gate_step", side_effect=fake_qa_step
                ),
                mock.patch.object(
                    TaskRefinerAgent, "analyze_delta", autospec=True, side_effect=fake_analyze
                ),
            ):
                result = orch.run_task(
                    "Create a simple greeting function in greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    interrupt_handler=lambda ev, _p: (
                        InterruptDecision(
                            action="refine", user_instructions="Drop obsolete_helper.py"
                        )
                        if ev == "menu"
                        else "y"
                    ),
                )

            self.assertEqual(result.status, "completed")
            self.assertNotIn("obsolete_helper.py", result.generated_files)
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "obsolete_helper.py")))

    def test_interrupt_refine_plan_pivot_regenerates_spec_on_medium_task(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)
            orig_coder = orch.pipeline.coding_stage.run_coder_step
            interrupted_once = {"done": False}

            def interrupt_on_first_coder(*args: Any, **kwargs: Any):
                if not interrupted_once["done"]:
                    interrupted_once["done"] = True
                    raise KeyboardInterrupt()
                return orig_coder(*args, **kwargs)

            def fake_plan_pivot(self_ref: Any, **kwargs: Any) -> TaskRefinementOutput:
                return TaskRefinementOutput(
                    change_summary="Plan updated to add caching layer",
                    inferred_intent="Add an in-memory TTL cache to the REST API",
                    change_scope="PLAN_PIVOT",
                    restart_from="spec",
                    affected_files=["app.py", "cache.py"],
                    obsolete_files=[],
                    updated_task_description="Build Flask REST API with TTL cache in app.py",
                    spec_update_guidance="Include cache module and cache unit tests in spec.md",
                    needs_confirmation=True,
                    confidence="HIGH",
                )

            with (
                mock.patch.object(
                    orch.pipeline.coding_stage,
                    "run_coder_step",
                    side_effect=interrupt_on_first_coder,
                ),
                mock.patch.object(
                    TaskRefinerAgent, "analyze_delta", autospec=True, side_effect=fake_plan_pivot
                ),
                mock.patch.object(
                    orch.pipeline.planning_stage,
                    "generate_spec",
                    wraps=orch.pipeline.planning_stage.generate_spec,
                ) as spec_spy,
            ):
                result = orch.run_task(
                    "Build a Flask REST API with SQL database integration in app.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    auto_approve_spec=True,
                    interrupt_handler=lambda ev, p: (
                        InterruptDecision(
                            action="refine",
                            edited_plan=orch.workspace.read_file(p["plan_path"])
                            + "\n4. Add TTL cache module\n",
                        )
                        if ev == "menu"
                        else "y"
                    ),
                )

            self.assertEqual(result.status, "completed")
            # generate_spec ran twice: initial + regenerated after PLAN_PIVOT
            self.assertEqual(spec_spy.call_count, 2)


if __name__ == "__main__":
    unittest.main()
