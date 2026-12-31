"""Unit tests for progress reporting modes, tracker, rationale, and CLI integration (#153)."""

from __future__ import annotations

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from swainiti import main as swainiti_main
from swainiti.display import OrchestratorDisplay
from swainiti.orchestrator import Orchestrator
from swainiti.progress import (
    DEFAULT_PROGRESS_MODE,
    PROGRESS_MODE_SUMMARIZED,
    PROGRESS_MODE_VERBOSE,
    TaskProgressTracker,
    parse_progress_mode,
)
from tests.fake_llm import patch_fake_llm


def _rendered_prints(mock_console: mock.MagicMock) -> str:
    parts = []
    for call in mock_console.print.call_args_list:
        for arg in call.args:
            renderable = getattr(arg, "renderable", None)
            parts.append(str(renderable) if renderable is not None else str(arg))
    return "\n".join(parts)


class TestProgressModeAndTracker(unittest.TestCase):
    def test_parse_progress_mode_aliases_defaults_and_strict(self):
        self.assertEqual(parse_progress_mode(None), DEFAULT_PROGRESS_MODE)
        self.assertEqual(parse_progress_mode(""), DEFAULT_PROGRESS_MODE)
        self.assertEqual(parse_progress_mode("summary"), PROGRESS_MODE_SUMMARIZED)
        self.assertEqual(parse_progress_mode("SUMMARIZED"), PROGRESS_MODE_SUMMARIZED)
        self.assertEqual(parse_progress_mode("concise"), PROGRESS_MODE_SUMMARIZED)
        self.assertEqual(parse_progress_mode("verbose"), PROGRESS_MODE_VERBOSE)
        self.assertEqual(parse_progress_mode("detailed"), PROGRESS_MODE_VERBOSE)
        self.assertEqual(parse_progress_mode("unknown"), DEFAULT_PROGRESS_MODE)
        with self.assertRaises(ValueError):
            parse_progress_mode("unknown", strict=True)

    def test_tracker_deduplicates_and_protects_failed_stage(self):
        tracker = TaskProgressTracker()
        self.assertTrue(tracker.mark_stage("intake", "in_progress", "Classifying task"))
        # Identical consecutive update is suppressed (no duplicative noise).
        self.assertFalse(tracker.mark_stage("intake", "in_progress", "Classifying task"))
        self.assertTrue(tracker.mark_stage("intake", "completed", "SIMPLE -> LOCAL"))
        self.assertTrue(tracker.mark_stage("qa", "failed", "2 tests failed"))
        # Cannot silently overwrite a failed stage with completed without retrying.
        self.assertFalse(tracker.mark_stage("qa", "completed", "All green"))
        self.assertEqual(tracker.stage_status["qa"], "failed")
        # Explicit retry via in_progress allows subsequent completion.
        self.assertTrue(tracker.mark_stage("qa", "in_progress", "Retrying QA"))
        self.assertTrue(tracker.mark_stage("qa", "completed", "All green"))

    def test_completion_summary_separates_completed_skipped_and_blocked(self):
        tracker = TaskProgressTracker()
        tracker.mark_stage("intake", "completed", "COMPLEX")
        tracker.mark_stage("clarify", "skipped", "Reused resume context")
        tracker.mark_stage("qa", "failed", "Build failed")
        tracker.record_decision("Routing", "COMPLEX -> CLAUDE", "Multi-module API task")
        tracker.record_event("blocker", "QA Failed", "Compile error", impact="Promotion blocked")

        summary = tracker.build_completion_summary(
            final_status="qa_failed",
            artifacts={"plan": ".swainiti/t/plan.md", "test_report": ".swainiti/t/test_report.md"},
            files=["src/app.py"],
            execution_stats={
                "total_wall_duration_seconds": 12.5,
                "total_model_calls": 4,
                "total_tokens": 1200,
            },
        )
        self.assertEqual(summary["final_status"], "qa_failed")
        self.assertTrue(any("Intake & Routing" in x for x in summary["completed"]))
        self.assertTrue(any("Clarification & Discovery" in x for x in summary["skipped"]))
        self.assertTrue(any("QA Build & Test Gate" in x for x in summary["blocked_or_failed"]))
        self.assertEqual(summary["artifacts"]["plan"], ".swainiti/t/plan.md")
        self.assertEqual(summary["totals"]["total_tokens"], 1200)


class TestDisplayModes(unittest.TestCase):
    def test_summarized_mode_is_concise_and_deduplicates_updates(self):
        con = mock.MagicMock()
        display = OrchestratorDisplay(con, progress_mode="summarized")
        self.assertTrue(display.is_summarized)

        display.show_task_header("Add feature", "/repo", ".")
        display.show_plan("# Plan\n" + "\n".join(f"- step {i}" for i in range(40)), "plan.md")
        display.show_spec("# Spec\n" + "\n".join(f"- detail {i}" for i in range(40)), "spec.md")
        display.show_review_report("Long review report\n\nAPPROVED", attempt=1)
        display.show_qa_report(
            SimpleNamespace(passed=True, tests_run=5, failures=0, errors=0, duration_seconds=1.2),
            attempt=1,
        )
        display.show_execution_summary(
            {
                "total_model_calls": 3,
                "total_tokens": 500,
                "total_wall_duration_seconds": 2.3,
                "stage_summary": {"stage_1_planning": {"label": "Stage 1"}},
                "agent_summary": {"Planner": {"calls": 1}},
            }
        )
        out = _rendered_prints(con)
        self.assertIn("Plan saved", out)
        self.assertIn("(41 lines)", out)
        self.assertIn("Spec saved", out)
        self.assertIn("APPROVED", out)
        self.assertIn("QA Gate (Attempt 1): PASSED", out)
        self.assertIn("Totals: 2.30s wall", out)
        self.assertNotIn("step 39", out)
        self.assertNotIn("detail 39", out)

        # Duplicate consecutive progress updates emit only once
        con.reset_mock()
        display.show_progress_update(
            "Coding & Verification", "in_progress", "Generating code", step_index=4, total_steps=6
        )
        display.show_progress_update(
            "Coding & Verification", "in_progress", "Generating code", step_index=4, total_steps=6
        )
        self.assertEqual(con.print.call_count, 1)

        display.show_decision_rationale("Routing", "SIMPLE -> LOCAL", "Single file change")
        display.show_progress_event(
            "retry",
            "QA Retry",
            "AssertionError",
            impact="Sending fix to Coder",
            attempt=1,
            max_attempts=3,
        )
        display.show_completion_summary(
            {
                "final_status": "completed",
                "completed": ["Intake & Routing"],
                "skipped": ["Clarification & Discovery"],
                "blocked_or_failed": [],
                "files": ["a.py"],
                "artifacts": {"plan": ".swainiti/t/plan.md"},
                "totals": {"wall_duration_seconds": 2.3},
            }
        )
        rendered = _rendered_prints(con)
        self.assertIn("Decision — Routing", rendered)
        self.assertIn("RETRY (attempt 1/3) — QA Retry", rendered)
        self.assertIn("Summary [COMPLETED]", rendered)
        self.assertIn("skipped=1", rendered)
        self.assertIn("plan=.swainiti/t/plan.md", rendered)

    def test_verbose_mode_renders_rich_panels_and_switches_live(self):
        con = mock.MagicMock()
        display = OrchestratorDisplay(con, progress_mode="verbose")
        self.assertFalse(display.is_summarized)

        display.show_progress_update(
            "Planning & Specification",
            "completed",
            "Plan approved",
            step_index=3,
            total_steps=6,
            completed_steps=["Intake & Routing"],
            next_steps=["Coding & Verification"],
            rationale="Direct execution",
        )
        display.show_decision_rationale(
            "Spec Step", "Skipped", "SIMPLE task", constraints=["single-file"]
        )
        display.show_progress_event("blocker", "QA Failed", "Compile error", impact="Not promoted")
        display.show_completion_summary(
            {
                "final_status": "qa_failed",
                "completed": ["Intake & Routing"],
                "skipped": ["Code Review & Promotion"],
                "blocked_or_failed": ["QA Build & Test Gate: Compile error"],
                "artifacts": {"test_report": ".swainiti/t/test_report.md"},
                "totals": {
                    "wall_duration_seconds": 4.0,
                    "total_model_calls": 2,
                    "total_tokens": 350,
                },
            }
        )
        rendered = _rendered_prints(con)
        self.assertIn("Completed:", rendered)
        self.assertIn("Next:", rendered)
        self.assertIn("Constraints:", rendered)
        self.assertIn("Impact:", rendered)
        self.assertIn("Blocked / Failed:", rendered)
        self.assertIn("test_report", rendered)

        self.assertEqual(display.set_progress_mode("summarized"), "summarized")
        self.assertTrue(display.is_summarized)
        with self.assertRaises(ValueError):
            display.set_progress_mode("invalid")


class TestProgressCliAndEndToEnd(unittest.TestCase):
    def test_cli_flags_and_slash_command(self):
        parser = swainiti_main._build_arg_parser()
        self.assertEqual(parser.parse_args(["--progress", "summarized"]).progress, "summarized")
        self.assertEqual(parser.parse_args(["--progress", "verbose"]).progress, "verbose")
        self.assertEqual(parser.parse_args(["--summarized"]).progress, "summarized")
        self.assertEqual(parser.parse_args(["--verbose"]).progress, "verbose")
        self.assertIsNone(parser.parse_args([]).progress)

        orch = Orchestrator(repo_path=".", progress_mode="verbose")
        should_exit, _ = swainiti_main._handle_slash_command("/progress summarized", orch, None)
        self.assertFalse(should_exit)
        self.assertEqual(orch.display.progress_mode, "summarized")
        swainiti_main._handle_slash_command("/progress verbose", orch, None)
        self.assertEqual(orch.display.progress_mode, "verbose")

    def test_orchestrator_run_task_summarized_mode_emits_progress_and_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            perm_env = os.path.join(tmpdir, ".swainiti", "perms.json")
            with (
                patch_fake_llm(),
                mock.patch.dict(os.environ, {"SWAINITI_PERMISSIONS_FILE": perm_env}),
                mock.patch(
                    "swainiti.display.OrchestratorDisplay.show_completion_summary"
                ) as mock_sum,
                mock.patch(
                    "swainiti.display.OrchestratorDisplay.show_decision_rationale"
                ) as mock_dec,
            ):
                orch = Orchestrator(repo_path=tmpdir, progress_mode="summarized")
                result = orch.run_task(
                    "Create a simple greet helper in greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=False,
                    auto_approve_spec=True,
                )
            self.assertEqual(result.status, "completed")
            mock_dec.assert_called()
            mock_sum.assert_called_once()
            summary = mock_sum.call_args.args[0]
            self.assertEqual(summary["final_status"], "completed")
            self.assertTrue(summary["completed"])
            self.assertIn("plan", summary["artifacts"])


if __name__ == "__main__":
    unittest.main()
