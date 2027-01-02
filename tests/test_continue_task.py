import json
import os
import tempfile
import unittest
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.intent import INTENT_CONTINUE, INTENT_NEW_TASK, IntentClassifier
from swainiti.main import (
    _build_arg_parser,
    _execute_task_prompt,
    handle_continue_intent,
    parse_interactive_command,
    resume_task_by_id,
)
from swainiti.orchestrator import Orchestrator
from swainiti.task_refiner import TaskTerminatedInterrupt
from swainiti.task_store import TaskStore
from swainiti.test_runner import BuildTestResult
from tests.fake_llm import cloud_models_offline, patch_fake_llm


class ContinueTaskTests(unittest.TestCase):
    def test_intent_classifier_identifies_continue_prompts(self):
        classifier = IntentClassifier()
        for prompt in [
            "continue",
            "Continue",
            "  CONTINUE. ",
            "resume",
            "continue task",
            "continue previous task",
            "resume where we left off!",
        ]:
            self.assertEqual(classifier.identify(prompt), INTENT_CONTINUE, msg=prompt)

    def test_intent_classifier_does_not_misclassify_coding_prompts(self):
        classifier = IntentClassifier()
        for prompt in [
            "",
            "   ",
            "add a continue button to app.js",
            "write a python loop that uses continue",
            "continue building the REST API in server.py",
        ]:
            self.assertEqual(classifier.identify(prompt), INTENT_NEW_TASK, msg=prompt)

    def test_task_store_isolates_tasks_per_working_directory(self):
        with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
            store_a = TaskStore(dir_a)
            store_b = TaskStore(dir_b)

            store_a.create_task(
                "Task in A", task_name="task-in-a", complexity="MEDIUM", now_ts=1000.0
            )
            store_b.create_task(
                "Task in B", task_name="task-in-b", complexity="COMPLEX", now_ts=1005.0
            )

            tasks_a = TaskStore(dir_a).load_tasks()
            tasks_b = TaskStore(dir_b).load_tasks()

            self.assertEqual(len(tasks_a), 1)
            self.assertEqual(tasks_a[0]["task_description"], "Task in A")
            self.assertEqual(len(tasks_b), 1)
            self.assertEqual(tasks_b[0]["task_description"], "Task in B")

    def test_task_store_recent_candidates_within_and_outside_window(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = TaskStore(tmpdir)
            store.create_task("Old task", complexity="SIMPLE", now_ts=1000.0)
            store.create_task("Recent task 1", complexity="MEDIUM", now_ts=2000.0)
            store.create_task("Recent task 2", complexity="COMPLEX", now_ts=2120.0)

            candidates = store.get_recent_candidates(window_minutes=5.0)
            self.assertEqual(len(candidates), 2)
            self.assertEqual(candidates[0]["task_description"], "Recent task 2")
            self.assertEqual(candidates[1]["task_description"], "Recent task 1")

            narrow_candidates = store.get_recent_candidates(window_minutes=1.0)
            self.assertEqual(len(narrow_candidates), 1)
            self.assertEqual(narrow_candidates[0]["task_description"], "Recent task 2")

    def test_task_store_read_only_sandbox_keeps_tasks_in_memory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old_read_only = config.SANDBOX_READ_ONLY
            config.SANDBOX_READ_ONLY = True
            try:
                store = TaskStore(tmpdir)
                created = store.create_task("Read-only task", complexity="SIMPLE", now_ts=1000.0)
                self.assertFalse(os.path.exists(store.store_path))
                self.assertEqual(len(store.load_tasks()), 1)
                self.assertEqual(store.load_tasks()[0]["task_id"], created["task_id"])
            finally:
                config.SANDBOX_READ_ONLY = old_read_only

    def test_handle_continue_intent_no_tasks(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            with (
                mock.patch.object(orch, "resume_task") as resume_mock,
                mock.patch.object(orch.evaluator, "evaluate") as eval_mock,
            ):
                resumed = handle_continue_intent(orch)

            self.assertFalse(resumed)
            resume_mock.assert_not_called()
            eval_mock.assert_not_called()

    def test_intent_classifier_extracts_direct_conversation_ids(self):
        classifier = IntentClassifier()
        for prompt, expected_id in [
            ("continue abc123def456", "abc123def456"),
            ("resume 9f8e7d6c", "9f8e7d6c"),
            ("continue task abc123def456", "abc123def456"),
            ("resume session conv-42", "conv-42"),
            ("continue conversation task_01", "task_01"),
            ("resume id deadbeef", "deadbeef"),
        ]:
            out = classifier.identify_structured(prompt)
            self.assertEqual(out.intent, INTENT_CONTINUE, msg=prompt)
            self.assertEqual(out.target, expected_id, msg=prompt)
            self.assertEqual(classifier.extract_continue_task_id(prompt), expected_id, msg=prompt)

        for plain_continue in ["continue", "resume", "continue task", "resume previous task"]:
            self.assertIsNone(
                classifier.extract_continue_task_id(plain_continue), msg=plain_continue
            )

    def test_task_store_list_tasks_page_reverse_chronological(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = TaskStore(tmpdir)
            for idx in range(1, 26):
                # Spread tasks hours apart (much older than 5 minutes)
                store.create_task(f"Task {idx}", complexity="SIMPLE", now_ts=1000.0 + idx * 3600.0)

            p1, total, total_pages = store.list_tasks_page(page=1, page_size=10)
            self.assertEqual(total, 25)
            self.assertEqual(total_pages, 3)
            self.assertEqual(len(p1), 10)
            self.assertEqual(p1[0]["task_description"], "Task 25")
            self.assertEqual(p1[-1]["task_description"], "Task 16")

            p2, _, _ = store.list_tasks_page(page=2, page_size=10)
            self.assertEqual(len(p2), 10)
            self.assertEqual(p2[0]["task_description"], "Task 15")
            self.assertEqual(p2[-1]["task_description"], "Task 6")

            p3, _, _ = store.list_tasks_page(page=3, page_size=10)
            self.assertEqual(len(p3), 5)
            self.assertEqual(p3[0]["task_description"], "Task 5")
            self.assertEqual(p3[-1]["task_description"], "Task 1")

    def test_handle_continue_intent_lists_sessions_older_than_five_minutes_and_selects(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            older = orch.task_store.create_task("Older task", complexity="SIMPLE", now_ts=1000.0)
            latest = orch.task_store.create_task(
                "Latest task", complexity="MEDIUM", now_ts=1000.0 + 7200.0
            )

            # Newest-first: 1 -> Latest task, 2 -> Older task (2 hours older, still selectable!)
            with (
                mock.patch("swainiti.main.Prompt.ask", return_value="1"),
                mock.patch.object(orch, "resume_task") as resume_mock,
                mock.patch.object(orch.evaluator, "evaluate") as eval_mock,
            ):
                resumed = handle_continue_intent(orch, model_override="gemini")

            self.assertTrue(resumed)
            resume_mock.assert_called_once()
            self.assertEqual(resume_mock.call_args[0][0]["task_id"], latest["task_id"])
            self.assertEqual(resume_mock.call_args[1]["model_override"], "gemini")
            eval_mock.assert_not_called()

            # Select the 2-hour-old session directly (#2)
            with (
                mock.patch("swainiti.main.Prompt.ask", return_value="2"),
                mock.patch.object(orch, "resume_task") as resume_mock,
            ):
                resumed_older = handle_continue_intent(orch)

            self.assertTrue(resumed_older)
            self.assertEqual(resume_mock.call_args[0][0]["task_id"], older["task_id"])

            with (
                mock.patch("swainiti.main.Prompt.ask", return_value="cancel"),
                mock.patch.object(orch, "resume_task") as resume_mock,
            ):
                resumed_cancelled = handle_continue_intent(orch)

            self.assertFalse(resumed_cancelled)
            resume_mock.assert_not_called()

    def test_handle_continue_intent_pagination_ten_per_page_and_direct_id_selection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            created = []
            for idx in range(1, 24):
                created.append(
                    orch.task_store.create_task(
                        f"Conversation {idx}",
                        complexity="MEDIUM",
                        now_ts=1000.0 + idx * 600.0,
                    )
                )
            # Reverse chronological order: #1 = Conversation 23, #12 = Conversation 12, #23 = Conversation 1
            expected_12th = created[11]  # Conversation 12
            oldest_conv = created[0]  # Conversation 1 (on page 3)

            # Navigate page 1 -> next (page 2) -> prev (page 1) -> next (page 2) -> pick "12"
            with (
                mock.patch(
                    "swainiti.main.Prompt.ask", side_effect=["n", "p", "next", "12"]
                ) as ask_mock,
                mock.patch.object(orch, "resume_task") as resume_mock,
            ):
                resumed = handle_continue_intent(orch)

            self.assertTrue(resumed)
            self.assertEqual(ask_mock.call_count, 4)
            resume_mock.assert_called_once()
            self.assertEqual(resume_mock.call_args[0][0]["task_id"], expected_12th["task_id"])

            # User can also type a conversation ID from page 3 directly at page 1 prompt
            with (
                mock.patch("swainiti.main.Prompt.ask", return_value=oldest_conv["task_id"]),
                mock.patch.object(orch, "resume_task") as resume_mock,
            ):
                resumed_by_typed_id = handle_continue_intent(orch)

            self.assertTrue(resumed_by_typed_id)
            self.assertEqual(resume_mock.call_args[0][0]["task_id"], oldest_conv["task_id"])

    def test_direct_conversation_id_argument_resumes_without_prompt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            target = orch.task_store.create_task("Old session", complexity="MEDIUM", now_ts=1000.0)
            orch.task_store.create_task("Newest session", complexity="SIMPLE", now_ts=90000.0)

            with (
                mock.patch(
                    "swainiti.main.Prompt.ask", side_effect=AssertionError("should not prompt")
                ),
                mock.patch.object(orch, "resume_task") as resume_mock,
            ):
                _execute_task_prompt(
                    orch,
                    IntentClassifier(),
                    f"continue {target['task_id']}",
                    model_override="claude",
                )

            resume_mock.assert_called_once()
            self.assertEqual(resume_mock.call_args[0][0]["task_id"], target["task_id"])
            self.assertEqual(resume_mock.call_args[1]["model_override"], "claude")

            # Unknown ID returns False cleanly
            self.assertFalse(resume_task_by_id(orch, "nonexistent99"))

            # CLI parser supports both `swainiti --resume <id>` and `swainiti continue <id>`
            parser = _build_arg_parser()
            args_flag = parser.parse_args(["--resume", target["task_id"]])
            self.assertEqual(args_flag.resume, target["task_id"])

            args_pos = parser.parse_args(["continue", target["task_id"]])
            self.assertEqual(" ".join(args_pos.task), f"continue {target['task_id']}")

            # Pasting printed `swainiti --resume <id>` into REPL works
            sub_task, _, is_cmd = parse_interactive_command(
                f"swainiti --resume {target['task_id']}", parser
            )
            self.assertTrue(is_cmd)
            self.assertEqual(sub_task, f"resume {target['task_id']}")

    def test_task_termination_signal_and_crash_print_resume_command(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            old_researcher = config.RESEARCHER_MODE
            config.RESEARCHER_MODE = "off"
            try:
                with patch_fake_llm():
                    orch = Orchestrator(tmpdir)
                    with (
                        mock.patch.object(
                            orch.pipeline.qa_stage,
                            "run_qa_gate_step",
                            side_effect=TaskTerminatedInterrupt("SIGTERM"),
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
                        )

                    self.assertEqual(result.status, "terminated")
                    self.assertTrue(result.cancelled)
                    self.assertTrue(result.task_id)
                    hint_spy.assert_called_once()
                    self.assertIn(f"--resume {result.task_id}", hint_spy.call_args[0][0])

                    # Unhandled crash also prints resume command before re-raising
                    with (
                        mock.patch.object(
                            orch.pipeline.qa_stage,
                            "run_qa_gate_step",
                            side_effect=RuntimeError("boom"),
                        ),
                        mock.patch.object(
                            orch.display, "show_resume_hint", wraps=orch.display.show_resume_hint
                        ) as crash_hint_spy,
                    ):
                        with self.assertRaises(RuntimeError):
                            orch.run_task(
                                "Create another helper in helper.py",
                                model_override="gemma",
                                skip_permission_gate=True,
                                interactive=False,
                            )
                    crash_hint_spy.assert_called_once()
                    self.assertIn("--resume ", crash_hint_spy.call_args[0][0])
            finally:
                config.RESEARCHER_MODE = old_researcher

    def test_handle_continue_intent_multiple_recent_tasks_disambiguation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            first = orch.task_store.create_task("Task A", complexity="MEDIUM", now_ts=2000.0)
            orch.task_store.create_task("Task B", complexity="COMPLEX", now_ts=2120.0)

            # Newest-first order: 1 -> Task B, 2 -> Task A. User picks "2".
            with (
                mock.patch("swainiti.main.Prompt.ask", return_value="2") as prompt_mock,
                mock.patch.object(orch, "resume_task") as resume_mock,
                mock.patch.object(orch.evaluator, "evaluate") as eval_mock,
            ):
                resumed = handle_continue_intent(orch)

            self.assertTrue(resumed)
            prompt_mock.assert_called_once()
            resume_mock.assert_called_once()
            self.assertEqual(resume_mock.call_args[0][0]["task_id"], first["task_id"])
            eval_mock.assert_not_called()

            # User chooses cancel
            with (
                mock.patch("swainiti.main.Prompt.ask", return_value="cancel"),
                mock.patch.object(orch, "resume_task") as resume_mock,
            ):
                resumed_cancel = handle_continue_intent(orch)

            self.assertFalse(resumed_cancel)
            resume_mock.assert_not_called()

    @cloud_models_offline()
    def test_orchestrator_pause_at_spec_and_resume_skips_complexity_planner_and_spec(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)

            # First run: user cancels at Spec review prompt -> task saved as paused/spec_ready
            with (
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(orch.evaluator, "evaluate", return_value="MEDIUM"),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch.object(orch.pipeline.planning_stage, "clarify_task", return_value=None),
                mock.patch("swainiti.orchestrator.PlannerAgent") as mock_planner_cls,
                mock.patch("swainiti.orchestrator.SpecAgent") as mock_spec_cls,
                mock.patch("swainiti.orchestrator.Prompt.ask", return_value="/cancel"),
            ):
                planner_inst = mock_planner_cls.return_value
                planner_inst.list_files.return_value = []
                planner_inst.run.return_value = "1. Build app.py"

                spec_inst = mock_spec_cls.return_value
                spec_inst.run.return_value = "Spec for app.py"

                orch.run_task("Build app.py")

            saved_tasks = orch.task_store.load_tasks()
            self.assertEqual(len(saved_tasks), 1)
            paused_task = saved_tasks[0]
            self.assertEqual(paused_task["status"], "paused")
            self.assertEqual(paused_task["stage"], "spec_ready")
            self.assertTrue(os.path.exists(os.path.join(tmpdir, paused_task["plan_file"])))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, paused_task["spec_file"])))

            # Resume: classify_task, plan_task, and spec_task must NOT be called
            with (
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(
                    orch.pipeline.planning_stage,
                    "classify_task",
                    side_effect=AssertionError("should not classify on continue"),
                ),
                mock.patch.object(
                    orch.pipeline.planning_stage,
                    "plan_task",
                    side_effect=AssertionError("should reuse saved plan"),
                ),
                mock.patch.object(
                    orch.pipeline.planning_stage,
                    "spec_task",
                    side_effect=AssertionError("should reuse saved spec"),
                ),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch("swainiti.orchestrator.SpecCoderAgent") as mock_coder_cls,
                mock.patch("swainiti.orchestrator.QAEngineerAgent") as mock_qa_cls,
                mock.patch("swainiti.orchestrator.ReviewerAgent") as mock_reviewer_cls,
                mock.patch.object(orch, "_is_coder_done", return_value=(True, "Done")),
            ):
                qa_inst = mock_qa_cls.return_value
                qa_inst.generate_tests.return_value = ({"test_app.py": "pass"}, None, "ok")
                qa_inst.run_tests.return_value = BuildTestResult(
                    compiled=True, built=True, tests_passed=True, tests_run=1, summary="OK"
                )
                coder_inst = mock_coder_cls.return_value
                coder_inst.run.return_value = "[FILE: app.py]\nprint('hello')\n"
                coder_inst.parse_files.return_value = {"app.py": "print('hello')\n"}

                reviewer_inst = mock_reviewer_cls.return_value
                reviewer_inst.run.return_value = "APPROVED"
                reviewer_inst.parse_files.return_value = {}
                reviewer_inst.is_approved.return_value = True

                orch.resume_task(paused_task)

                coder_inst.run.assert_called_once()
                reviewer_inst.run.assert_called_once()

            updated_tasks = orch.task_store.load_tasks()
            self.assertEqual(updated_tasks[0]["status"], "completed")
            self.assertEqual(updated_tasks[0]["stage"], "completed")
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "app.py")))

    def test_resume_after_coding_reloads_staged_files_and_skips_regeneration(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            task_desc = "Build a service with staged files"
            safe_name = "build-service-staged"
            task_dir = os.path.join(tmpdir, ".swainiti", safe_name)
            os.makedirs(task_dir, exist_ok=True)
            plan_rel = f".swainiti/{safe_name}/plan.md"
            spec_rel = f".swainiti/{safe_name}/spec.md"
            with open(os.path.join(tmpdir, plan_rel), "w", encoding="utf-8") as fh:
                fh.write("1. Create service.py\n")
            with open(os.path.join(tmpdir, spec_rel), "w", encoding="utf-8") as fh:
                fh.write("## Spec\n1. Create service.py\n")
            orch.workspace.flush_to_staging(
                safe_name,
                {
                    "service.py": "def run():\n    return 42\n",
                    "test_service.py": (
                        "import unittest\nfrom service import run\n"
                        "class T(unittest.TestCase):\n"
                        "    def test_run(self):\n        self.assertEqual(run(), 42)\n"
                    ),
                },
            )
            created = orch.task_store.create_task(
                task_desc,
                task_name=safe_name,
                complexity="MEDIUM",
            )
            paused_task = orch.task_store.update_task(
                created["task_id"],
                stage="qa_passed",
                status="in_progress",
                plan_file=plan_rel,
                spec_file=spec_rel,
            )

            with (
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch.object(
                    orch.pipeline.coding_stage,
                    "execute_subtask_dag",
                    side_effect=AssertionError(
                        "should reuse staged files instead of re-running DAG"
                    ),
                ),
                mock.patch.object(
                    orch.pipeline.coding_stage,
                    "run_coder_step",
                    side_effect=AssertionError(
                        "should reuse staged files instead of re-running coder"
                    ),
                ),
                mock.patch("swainiti.orchestrator.QAEngineerAgent") as mock_qa_cls,
                mock.patch("swainiti.orchestrator.ReviewerAgent") as mock_reviewer_cls,
                mock.patch.object(orch, "_is_coder_done", return_value=(True, "Done")),
            ):
                qa_inst = mock_qa_cls.return_value
                qa_inst.audit_test_coverage.return_value = ({}, None, "SCOPE_COMPLETE")
                qa_inst.run_tests.return_value = BuildTestResult(
                    compiled=True, built=True, tests_passed=True, tests_run=1, summary="OK"
                )
                reviewer_inst = mock_reviewer_cls.return_value
                reviewer_inst.run.return_value = "APPROVED"
                reviewer_inst.parse_files.return_value = {}
                reviewer_inst.is_approved.return_value = True

                orch.resume_task(paused_task)

            self.assertTrue(os.path.exists(os.path.join(tmpdir, "service.py")))

    def test_resume_after_qa_failed_reloads_staged_files_even_with_legacy_completed_stage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            task_desc = "Build API that failed QA previously"
            safe_name = "build-api-qa-failed"
            task_dir = os.path.join(tmpdir, ".swainiti", safe_name)
            os.makedirs(task_dir, exist_ok=True)
            plan_rel = f".swainiti/{safe_name}/plan.md"
            spec_rel = f".swainiti/{safe_name}/spec.md"
            with open(os.path.join(tmpdir, plan_rel), "w", encoding="utf-8") as fh:
                fh.write("1. Create api.py\n")
            with open(os.path.join(tmpdir, spec_rel), "w", encoding="utf-8") as fh:
                fh.write("## Spec\n1. Create api.py\n")
            orch.workspace.flush_to_staging(
                safe_name,
                {
                    "api.py": "def ping():\n    return 'pong'\n",
                    "test_api.py": (
                        "import unittest\nfrom api import ping\n"
                        "class T(unittest.TestCase):\n"
                        "    def test_ping(self):\n        self.assertEqual(ping(), 'pong')\n"
                    ),
                },
            )
            created = orch.task_store.create_task(
                task_desc,
                task_name=safe_name,
                complexity="COMPLEX",
            )
            failed_task = orch.task_store.update_task(
                created["task_id"],
                stage="completed",
                status="qa_failed",
                plan_file=plan_rel,
                spec_file=spec_rel,
            )

            with (
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch.object(
                    orch.pipeline.coding_stage,
                    "execute_subtask_dag",
                    side_effect=AssertionError("should reuse staged files after qa_failed"),
                ),
                mock.patch.object(
                    orch.pipeline.coding_stage,
                    "run_coder_step",
                    side_effect=AssertionError("should reuse staged files after qa_failed"),
                ),
                mock.patch("swainiti.orchestrator.QAEngineerAgent") as mock_qa_cls,
                mock.patch("swainiti.orchestrator.ReviewerAgent") as mock_reviewer_cls,
                mock.patch.object(orch, "_is_coder_done", return_value=(True, "Done")),
            ):
                qa_inst = mock_qa_cls.return_value
                qa_inst.audit_test_coverage.return_value = ({}, None, "SCOPE_COMPLETE")
                qa_inst.run_tests.return_value = BuildTestResult(
                    compiled=True, built=True, tests_passed=True, tests_run=1, summary="OK"
                )
                reviewer_inst = mock_reviewer_cls.return_value
                reviewer_inst.run.return_value = "APPROVED"
                reviewer_inst.parse_files.return_value = {}
                reviewer_inst.is_approved.return_value = True

                orch.resume_task(failed_task)

            self.assertTrue(os.path.exists(os.path.join(tmpdir, "api.py")))

    def test_is_transient_llm_error_classification(self):
        import urllib.error

        from swainiti.adk_runner import is_transient_llm_error

        # Transient errors
        self.assertTrue(is_transient_llm_error(TimeoutError("read timed out")))
        self.assertTrue(is_transient_llm_error(ConnectionResetError("reset by peer")))
        wrapped = RuntimeError("Agent Reviewer failed during generation: timed out")
        wrapped.__cause__ = TimeoutError("timed out")
        self.assertTrue(is_transient_llm_error(wrapped))
        self.assertTrue(
            is_transient_llm_error(
                RuntimeError(
                    "Agent Reviewer failed during generation: Ollama HTTP request timed out after 180s"
                )
            )
        )
        http_503 = urllib.error.HTTPError("http://x", 503, "Service Unavailable", None, None)
        http_429 = urllib.error.HTTPError("http://x", 429, "Too Many Requests", None, None)
        self.assertTrue(is_transient_llm_error(http_503))
        self.assertTrue(is_transient_llm_error(http_429))

        # Permanent / non-transient errors (fail fast)
        self.assertFalse(is_transient_llm_error(PermissionError("access denied")))
        self.assertFalse(is_transient_llm_error(ValueError("bad schema")))
        self.assertFalse(is_transient_llm_error(RuntimeError("Invalid API key provided")))
        self.assertFalse(is_transient_llm_error(RuntimeError("model not found")))
        http_401 = urllib.error.HTTPError("http://x", 401, "Unauthorized", None, None)
        http_404 = urllib.error.HTTPError("http://x", 404, "Not Found", None, None)
        self.assertFalse(is_transient_llm_error(http_401))
        self.assertFalse(is_transient_llm_error(http_404))

    def test_resume_from_qa_passed_jumps_directly_to_reviewer(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            task_desc = "Build a Rust API already past QA"
            safe_name = "build-rust-qa-passed"
            task_dir = os.path.join(tmpdir, ".swainiti", safe_name)
            os.makedirs(task_dir, exist_ok=True)
            plan_rel = f".swainiti/{safe_name}/plan.md"
            spec_rel = f".swainiti/{safe_name}/spec.md"
            with open(os.path.join(tmpdir, plan_rel), "w", encoding="utf-8") as fh:
                fh.write("1. Create lib.rs\n")
            with open(os.path.join(tmpdir, spec_rel), "w", encoding="utf-8") as fh:
                fh.write("## Spec\n1. Create lib.rs\n")
            orch.workspace.flush_to_staging(
                safe_name, {"src/lib.rs": "pub fn ok() -> bool { true }\n"}
            )
            created = orch.task_store.create_task(
                task_desc, task_name=safe_name, complexity="MEDIUM"
            )
            qa_passed_task = orch.task_store.update_task(
                created["task_id"],
                stage="qa_passed",
                status="in_progress",
                plan_file=plan_rel,
                spec_file=spec_rel,
                qa_report={"passed": True, "tests_run": 14, "summary": "All 14 test(s) passed."},
            )

            with (
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch.object(
                    orch,
                    "_is_coder_done",
                    side_effect=AssertionError("verify_completion should be skipped on qa_passed"),
                ),
                mock.patch("swainiti.orchestrator.QAEngineerAgent") as mock_qa_cls,
                mock.patch("swainiti.orchestrator.ReviewerAgent") as mock_reviewer_cls,
            ):
                qa_inst = mock_qa_cls.return_value
                qa_inst.audit_test_coverage.side_effect = AssertionError(
                    "QA coverage audit should be skipped on qa_passed resume"
                )
                qa_inst.run_tests.side_effect = AssertionError(
                    "QA test run should be skipped on qa_passed resume"
                )
                reviewer_inst = mock_reviewer_cls.return_value
                reviewer_inst.run.return_value = "APPROVED"
                reviewer_inst.parse_files.return_value = {}
                reviewer_inst.is_approved.return_value = True

                res = orch.resume_task(qa_passed_task)

            self.assertEqual(res.status, "completed")
            self.assertTrue(res.is_approved)
            reviewer_inst.run.assert_called_once()
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "src", "lib.rs")))

    def test_auto_recovery_on_transient_reviewer_timeout_succeeds_and_records_telemetry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            task_desc = "Build API with transient review timeout"
            safe_name = "build-api-transient-timeout"
            task_dir = os.path.join(tmpdir, ".swainiti", safe_name)
            os.makedirs(task_dir, exist_ok=True)
            plan_rel = f".swainiti/{safe_name}/plan.md"
            spec_rel = f".swainiti/{safe_name}/spec.md"
            with open(os.path.join(tmpdir, plan_rel), "w", encoding="utf-8") as fh:
                fh.write("1. Create app.py\n")
            with open(os.path.join(tmpdir, spec_rel), "w", encoding="utf-8") as fh:
                fh.write("## Spec\n1. Create app.py\n")
            orch.workspace.flush_to_staging(safe_name, {"app.py": "def ok():\n    return True\n"})
            created = orch.task_store.create_task(
                task_desc, task_name=safe_name, complexity="MEDIUM"
            )
            qa_passed_task = orch.task_store.update_task(
                created["task_id"],
                stage="qa_passed",
                status="in_progress",
                plan_file=plan_rel,
                spec_file=spec_rel,
            )

            seen_timeouts = []
            orig_timeout = config.OLLAMA_TIMEOUT_SECONDS
            orig_explicit = config.OLLAMA_TIMEOUT_EXPLICIT

            def _flaky_review(*args, **kwargs):
                seen_timeouts.append(config.OLLAMA_TIMEOUT_SECONDS)
                if len(seen_timeouts) == 1:
                    raise RuntimeError(
                        "Agent Reviewer failed during generation: Ollama HTTP request timed out after 180s"
                    )
                return "APPROVED"

            with (
                mock.patch.object(config, "AUTO_RESUME_MAX_RETRIES", 2),
                mock.patch.object(config, "AUTO_RESUME_BACKOFF_SECONDS", 0.0),
                mock.patch.object(config, "AUTO_RESUME_TIMEOUT_STEP_SECONDS", 60.0),
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch("swainiti.orchestrator.QAEngineerAgent") as mock_qa_cls,
                mock.patch("swainiti.orchestrator.ReviewerAgent") as mock_reviewer_cls,
            ):
                qa_inst = mock_qa_cls.return_value
                qa_inst.run_tests.side_effect = AssertionError("QA should not re-run on recovery")
                reviewer_inst = mock_reviewer_cls.return_value
                reviewer_inst.run.side_effect = _flaky_review
                reviewer_inst.parse_files.return_value = {}
                reviewer_inst.is_approved.return_value = True

                res = orch.resume_task(qa_passed_task)

            self.assertEqual(res.status, "completed")
            self.assertTrue(res.is_approved)
            self.assertEqual(len(seen_timeouts), 2)
            self.assertGreater(seen_timeouts[1], seen_timeouts[0])
            # Original timeout settings restored cleanly in finally
            self.assertEqual(config.OLLAMA_TIMEOUT_SECONDS, orig_timeout)
            self.assertEqual(config.OLLAMA_TIMEOUT_EXPLICIT, orig_explicit)
            self.assertEqual(len(res.auto_recoveries), 1)
            self.assertEqual(res.auto_recoveries[0]["attempt"], 1)
            self.assertEqual(res.auto_recoveries[0]["stage"], "staged")
            # Recorded in progress.md and task.json
            progress_md = os.path.join(task_dir, "progress.md")
            self.assertTrue(os.path.exists(progress_md))
            with open(progress_md, encoding="utf-8") as fh:
                self.assertIn("AUTO_RECOVERY", fh.read())
            task_json_path = os.path.join(task_dir, "task.json")
            self.assertTrue(os.path.exists(task_json_path))
            with open(task_json_path, encoding="utf-8") as fh:
                saved_meta = json.load(fh)
            self.assertIn("auto_recovery", saved_meta.get("stages") or {})
            self.assertEqual(saved_meta["stages"]["auto_recovery"]["attempt"], 1)
            self.assertEqual(
                len((res.state.get("task_context") or {}).get("auto_recoveries") or []), 1
            )

    def test_auto_recovery_exhaustion_and_non_transient_fail_fast(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            task_desc = "Build API timeout exhaustion"
            safe_name = "build-api-exhaustion"
            task_dir = os.path.join(tmpdir, ".swainiti", safe_name)
            os.makedirs(task_dir, exist_ok=True)
            plan_rel = f".swainiti/{safe_name}/plan.md"
            spec_rel = f".swainiti/{safe_name}/spec.md"
            with open(os.path.join(tmpdir, plan_rel), "w", encoding="utf-8") as fh:
                fh.write("1. Create app.py\n")
            with open(os.path.join(tmpdir, spec_rel), "w", encoding="utf-8") as fh:
                fh.write("## Spec\n1. Create app.py\n")
            orch.workspace.flush_to_staging(safe_name, {"app.py": "x = 1\n"})
            created = orch.task_store.create_task(
                task_desc, task_name=safe_name, complexity="MEDIUM"
            )
            qa_passed_task = orch.task_store.update_task(
                created["task_id"],
                stage="qa_passed",
                status="in_progress",
                plan_file=plan_rel,
                spec_file=spec_rel,
            )

            # 1) Exhausting transient retries stops after max_retries and persists checkpoint
            with (
                mock.patch.object(config, "AUTO_RESUME_MAX_RETRIES", 1),
                mock.patch.object(config, "AUTO_RESUME_BACKOFF_SECONDS", 0.0),
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch("swainiti.orchestrator.ReviewerAgent") as mock_reviewer_cls,
            ):
                reviewer_inst = mock_reviewer_cls.return_value
                reviewer_inst.run.side_effect = RuntimeError("Ollama HTTP request timed out")
                with self.assertRaises(RuntimeError):
                    orch.resume_task(qa_passed_task)
                # 1 initial call + 1 auto-recovery retry = 2 calls
                self.assertEqual(reviewer_inst.run.call_count, 2)

            saved = orch.task_store.load_tasks()[-1]
            self.assertEqual(saved["stage"], "staged")
            self.assertEqual(saved["status"], "paused")

            # 2) Non-transient error fails fast with 0 retries
            with (
                mock.patch.object(config, "AUTO_RESUME_MAX_RETRIES", 2),
                mock.patch.object(config, "AUTO_RESUME_BACKOFF_SECONDS", 0.0),
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch("swainiti.orchestrator.ReviewerAgent") as mock_reviewer_cls,
            ):
                reviewer_inst = mock_reviewer_cls.return_value
                reviewer_inst.run.side_effect = RuntimeError("Invalid API key")
                with self.assertRaises(RuntimeError):
                    orch.resume_task(qa_passed_task)
                self.assertEqual(reviewer_inst.run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
