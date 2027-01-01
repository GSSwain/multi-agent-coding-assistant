"""Unit and integration tests for Issue #58: QAEngineerAgent, isolated compile/build/test
runner, testability revision loop, failure-to-fix loop, and strict pre-Reviewer QA gate.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.adk_workflow import create_swainiti_workflow
from swainiti.agents.qa import QAEngineerAgent
from swainiti.orchestrator import Orchestrator
from swainiti.permissions import PERMISSIONS_FILE_ENV
from swainiti.test_runner import BuildTestResult, is_test_file_path, run_build_and_tests


class TestIsolatedTestRunner(unittest.TestCase):
    def test_valid_python_module_and_unittest_pass_in_isolation(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-pass-") as tmpdir:
            files = {
                "math_ops.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
                "test_math_ops.py": (
                    "import unittest\n"
                    "from math_ops import add\n\n"
                    "class TestMathOps(unittest.TestCase):\n"
                    "    def test_add(self):\n"
                    "        self.assertEqual(add(2, 3), 5)\n"
                ),
            }
            res = run_build_and_tests(tmpdir, files)
            self.assertTrue(res.passed)
            self.assertTrue(res.compiled)
            self.assertTrue(res.built)
            self.assertTrue(res.tests_passed)
            self.assertEqual(res.tests_run, 1)
            self.assertEqual(res.failures, 0)
            self.assertEqual(res.errors, 0)
            # Isolated sandbox must NEVER mutate target workspace root
            self.assertEqual(list(Path(tmpdir).iterdir()), [])

    def test_syntax_error_fails_compile_gate(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-syntax-") as tmpdir:
            res = run_build_and_tests(tmpdir, {"broken.py": "def broken(:\n    pass\n"})
            self.assertFalse(res.passed)
            self.assertFalse(res.compiled)
            self.assertNotEqual(res.exit_code, 0)

    def test_invalid_pyproject_fails_build_gate(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-toml-") as tmpdir:
            res = run_build_and_tests(
                tmpdir,
                {
                    "pyproject.toml": "[project\nname = broken",
                    "app.py": "x = 1\n",
                },
            )
            self.assertFalse(res.passed)
            self.assertTrue(res.compiled)
            self.assertFalse(res.built)

    def test_failing_unittest_reports_failure_count_and_stderr(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-fail-") as tmpdir:
            files = {
                "calc.py": "def double(x: int) -> int:\n    return x + 1\n",
                "test_calc.py": (
                    "import unittest\n"
                    "from calc import double\n\n"
                    "class TestCalc(unittest.TestCase):\n"
                    "    def test_double(self):\n"
                    "        self.assertEqual(double(4), 8)\n"
                ),
            }
            res = run_build_and_tests(tmpdir, files)
            self.assertFalse(res.passed)
            self.assertTrue(res.compiled)
            self.assertFalse(res.tests_passed)
            self.assertEqual(res.tests_run, 1)
            self.assertEqual(res.failures, 1)
            self.assertIn("AssertionError", res.stderr)

    def test_zero_tests_discovered_fails_when_tests_required(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-zero-") as tmpdir:
            res = run_build_and_tests(
                tmpdir,
                {"app.py": "def greet() -> str:\n    return 'hi'\n"},
                require_tests_run=True,
            )
            self.assertFalse(res.passed)
            self.assertFalse(res.tests_passed)
            self.assertEqual(res.tests_run, 0)
            self.assertIn("0 tests", res.summary)

    def test_suffix_test_file_in_namespace_subdir_is_discovered_and_run(self):
        """Regression test: `src/test/greet_test.py` (no `__init__.py`, `*_test.py` suffix)
        must be discovered and executed rather than failing with 0 tests."""
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-ns-") as tmpdir:
            files = {
                "src/main/python/greet.py": "def greet(name: str) -> str:\n    return f'Hello, {name}!'\n",
                "src/test/greet_test.py": (
                    "import unittest\n"
                    "from src.main.python.greet import greet\n\n"
                    "class TestGreet(unittest.TestCase):\n"
                    "    def test_greet(self):\n"
                    "        self.assertEqual(greet('Alice'), 'Hello, Alice!')\n"
                ),
            }
            res = run_build_and_tests(tmpdir, files, require_tests_run=True)
            self.assertTrue(res.passed, res.summary + "\n" + res.stderr)
            self.assertTrue(res.tests_passed)
            self.assertEqual(res.tests_run, 1)
            self.assertEqual(res.failures, 0)
            self.assertEqual(res.errors, 0)

    def test_nested_python_project_subdir_is_added_to_pythonpath(self):
        """Regression test: `my_python_project/greeting.py` + `my_python_project/tests/test_greeting.py`
        importing `from greeting import greet` must pass without ModuleNotFoundError."""
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-nested-") as tmpdir:
            files = {
                "my_python_project/greeting.py": "def greet(name: str) -> str:\n    return f'Hello, {name}'\n",
                "my_python_project/tests/test_greeting.py": (
                    "import unittest\n"
                    "from greeting import greet\n\n"
                    "class TestGreeting(unittest.TestCase):\n"
                    "    def test_greet(self):\n"
                    "        self.assertEqual(greet('Swainiti'), 'Hello, Swainiti')\n"
                ),
            }
            res = run_build_and_tests(tmpdir, files, require_tests_run=True)
            self.assertTrue(res.passed, res.summary + "\n" + res.stderr)
            self.assertEqual(res.tests_run, 1)
            self.assertEqual(res.errors, 0)

    def test_uses_pytest_project_detects_pytest_import_without_config_file(self):
        from swainiti.test_runner import _uses_pytest_project

        with tempfile.TemporaryDirectory(prefix="swainiti-pytest-import-") as tmpdir:
            tests_dir = Path(tmpdir) / "tests"
            tests_dir.mkdir()
            (tests_dir / "test_multiply.py").write_text(
                "import pytest\n\ndef test_mul():\n    assert 3 * 4 == 12\n",
                encoding="utf-8",
            )
            self.assertTrue(_uses_pytest_project(Path(tmpdir)))

    def test_verify_completion_exits_early_on_stagnant_identical_failures(self):
        from types import SimpleNamespace

        from swainiti.adk_workflow import verify_completion_node

        with tempfile.TemporaryDirectory(prefix="swainiti-stagnant-verify-") as tmpdir:
            orch = Orchestrator(repo_path=tmpdir)
            ctx = SimpleNamespace(state={})
            ctx.state["task"] = "Implement clamp"
            ctx.state["task_name"] = "implement-clamp"
            ctx.state["spec"] = "Implement clamp"
            ctx.state["generated_files"] = {"math_utils.py": "def clamp(v, lo, hi): return v\n"}
            ctx.state["max_nudge_attempts"] = 10
            ctx.state["verify_attempt"] = 0
            ctx.state["verify_last_sig"] = ""
            ctx.state["verify_stagnant_count"] = 0

            repeated_feedback = (
                "NO - Automated unit tests FAILED:\nAssertionError: assert -5 == -10"
            )
            with (
                mock.patch("swainiti.adk_workflow._get_or_create_runtime") as mock_rt,
                mock.patch(
                    "swainiti.adk_workflow._ensure_model_client",
                    return_value=("LOCAL", mock.MagicMock()),
                ),
                mock.patch("swainiti.adk_workflow._save_task_context"),
                mock.patch("swainiti.adk_workflow._sync_checkpoint"),
                mock.patch("swainiti.adk_workflow._update_store"),
                mock.patch("swainiti.adk_workflow._emit_stage_progress"),
            ):
                mock_rt.return_value.orchestrator = orch
                with mock.patch.object(
                    orch, "_is_coder_done", return_value=(False, repeated_feedback)
                ):
                    events = list(verify_completion_node._unwrapped_func(ctx))
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].actions.route, "done")
            self.assertEqual(events[0].output["stage"], "verify_max_reached")
            self.assertEqual(ctx.state["verify_stagnant_count"], 1)

            # Non-test verifier feedback keeps the 3-repeat threshold
            non_test_ctx = SimpleNamespace(
                state={
                    "task": "Implement clamp",
                    "task_name": "implement-clamp",
                    "spec": "Implement clamp",
                    "generated_files": {"math_utils.py": "def clamp(v, lo, hi): return v\n"},
                    "max_nudge_attempts": 10,
                    "verify_attempt": 1,
                    "verify_last_sig": "NO - missing docstring",
                    "verify_stagnant_count": 1,
                    "verify_seen_sigs": {"NO - missing docstring": 1},
                }
            )
            with (
                mock.patch("swainiti.adk_workflow._get_or_create_runtime") as mock_rt,
                mock.patch(
                    "swainiti.adk_workflow._ensure_model_client",
                    return_value=("LOCAL", mock.MagicMock()),
                ),
                mock.patch("swainiti.adk_workflow._save_task_context"),
                mock.patch("swainiti.adk_workflow._sync_checkpoint"),
                mock.patch("swainiti.adk_workflow._update_store"),
                mock.patch("swainiti.adk_workflow._emit_stage_progress"),
            ):
                mock_rt.return_value.orchestrator = orch
                with mock.patch.object(
                    orch, "_is_coder_done", return_value=(False, "NO - missing docstring")
                ):
                    nudge_events = list(verify_completion_node._unwrapped_func(non_test_ctx))
            self.assertEqual(nudge_events[0].actions.route, "nudge")
            self.assertEqual(non_test_ctx.state["verify_stagnant_count"], 2)

    def test_failure_output_signature_ignores_ephemeral_sandbox_paths(self):
        from swainiti.adk_workflow import _failure_output_signature

        trace_a = (
            'File "/tmp/swainiti-qa-sandbox-abc123/tests/test_billing.py", line 18, in test_x\n'
            "AssertionError: 55.0 != 63.0\n"
            "Ran 4 tests in 0.001s\n"
        )
        trace_b = (
            'File "/tmp/swainiti-qa-sandbox-xyz987/tests/test_billing.py", line 18, in test_x\n'
            "AssertionError: 55.0 != 63.0\n"
            "Ran 4 tests in 0.004s\n"
        )
        self.assertEqual(_failure_output_signature(trace_a), _failure_output_signature(trace_b))

    def test_verify_completion_exits_early_on_consecutive_noop_nudges(self):
        from types import SimpleNamespace

        from swainiti.adk_workflow import _generated_files_digest, verify_completion_node

        files = {"calc.py": "def multiply(a, b):\n    return a * b\n"}
        with tempfile.TemporaryDirectory(prefix="swainiti-noop-verify-") as tmpdir:
            orch = Orchestrator(repo_path=tmpdir)
            ctx = SimpleNamespace(state={})
            ctx.state["task"] = "Implement multiply"
            ctx.state["task_name"] = "implement-multiply"
            ctx.state["spec"] = "Implement multiply"
            ctx.state["generated_files"] = files
            ctx.state["max_nudge_attempts"] = 10
            ctx.state["verify_attempt"] = 2
            ctx.state["verify_last_files_hash"] = _generated_files_digest(files)
            ctx.state["verify_unchanged_files_count"] = 1

            with (
                mock.patch("swainiti.adk_workflow._get_or_create_runtime") as mock_rt,
                mock.patch(
                    "swainiti.adk_workflow._ensure_model_client",
                    return_value=("LOCAL", mock.MagicMock()),
                ),
                mock.patch("swainiti.adk_workflow._save_task_context"),
                mock.patch("swainiti.adk_workflow._sync_checkpoint"),
                mock.patch("swainiti.adk_workflow._update_store"),
                mock.patch("swainiti.adk_workflow._emit_stage_progress"),
            ):
                mock_rt.return_value.orchestrator = orch
                with mock.patch.object(
                    orch, "_is_coder_done", return_value=(False, "NO - slightly rephrased feedback")
                ):
                    events = list(verify_completion_node._unwrapped_func(ctx))
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].actions.route, "done")
            self.assertEqual(events[0].output["stage"], "verify_max_reached")
            self.assertEqual(ctx.state["verify_unchanged_files_count"], 2)

    def test_timeout_kills_hung_test_process_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-timeout-") as tmpdir:
            files = {
                "test_hang.py": (
                    "import time, unittest\n"
                    "class TestHang(unittest.TestCase):\n"
                    "    def test_sleep(self):\n"
                    "        time.sleep(30)\n"
                )
            }
            res = run_build_and_tests(tmpdir, files, timeout_seconds=1.5)
            self.assertFalse(res.passed)
            self.assertTrue(res.timed_out)
            self.assertEqual(res.exit_code, 124)

    def test_path_traversal_in_generated_files_is_ignored(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-escape-") as tmpdir:
            escape_target = Path(tmpdir).parent / "swainiti_should_not_exist.txt"
            if escape_target.exists():
                escape_target.unlink()
            run_build_and_tests(
                tmpdir,
                {"../swainiti_should_not_exist.txt": "pwned", "app.py": "x = 1\n"},
                require_tests_run=False,
            )
            self.assertFalse(escape_target.exists())

    def test_unrecognized_pytest_plugin_flag_recovers_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-runner-pytest-fallback-") as tmpdir:
            files = {
                "math_ops.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
                "test_math_ops.py": (
                    "import unittest\n"
                    "from math_ops import add\n\n"
                    "class TestMathOps(unittest.TestCase):\n"
                    "    def test_add(self):\n"
                    "        self.assertEqual(add(2, 3), 5)\n"
                ),
            }
            spec = "## Automated Testing Specification\n- Test command: `pytest --nonexistent-plugin-flag=auto -v`\n"
            res = run_build_and_tests(tmpdir, files, spec_text=spec)
            self.assertTrue(res.passed, msg=f"Expected fallback recovery, got: {res}")
            self.assertEqual(res.tests_run, 1)

    def test_is_test_file_path_patterns(self):
        self.assertTrue(is_test_file_path("test_queue.py"))
        self.assertTrue(is_test_file_path("tests/unit/storage.py"))
        self.assertTrue(is_test_file_path("src/test/java/AppTest.java"))
        self.assertTrue(is_test_file_path("pkg/limiter_test.go"))
        self.assertFalse(is_test_file_path("src/queue_engine.py"))


class TestQAEngineerAgentUnit(unittest.TestCase):
    def setUp(self):
        self.old_researcher = config.RESEARCHER_MODE
        config.RESEARCHER_MODE = "off"

    def tearDown(self):
        config.RESEARCHER_MODE = self.old_researcher

    def test_prepare_test_plan_consults_researcher_and_writes_todo(self):
        with tempfile.TemporaryDirectory(prefix="swainiti-qa-plan-") as tmpdir:
            client = mock.MagicMock()
            client.generate.return_value = (
                "## Automated Testing Specification\n"
                "- Test command: `python -m unittest discover -s . -v`\n"
                "- Keep SQLite `:memory:` connections persistent."
            )
            qa = QAEngineerAgent(client, repo_path=tmpdir)
            with mock.patch.object(qa, "consult_researcher", return_value=None) as mock_res:
                plan_section = qa.prepare_test_plan(
                    "Build job queue", "1. Build queue", "# Spec", task_name="job-queue"
                )
            mock_res.assert_called_once()
            self.assertEqual(mock_res.call_args.kwargs["stage"], "qa_test_plan")
            self.assertIn("Automated Testing Specification", plan_section)
            todo_path = Path(tmpdir) / ".swainiti" / "job-queue" / "qa.todo"
            self.assertTrue(todo_path.is_file())

    def test_generate_tests_parses_code_revision_and_protects_source_files(self):
        client = mock.MagicMock()
        client.generate.return_value = (
            "[NEEDS_CODE_REVISION: SQLiteJobStore must reuse a single connection for ':memory:' DBs]\n\n"
            "[FILE: storage.py]\n```python\n# should be ignored by QA\n```\n\n"
            "[FILE: test_storage.py]\n```python\nimport unittest\nclass T(unittest.TestCase):\n    def test_x(self): self.assertEqual(1, 1)\n```\n"
        )
        qa = QAEngineerAgent(client)
        test_files, code_rev, _ = qa.generate_tests(
            "Build storage",
            "# Spec",
            source_files={"storage.py": "class SQLiteJobStore: pass\n"},
        )
        self.assertIn("test_storage.py", test_files)
        self.assertNotIn("storage.py", test_files)
        self.assertIsNotNone(code_rev)
        assert code_rev is not None
        self.assertIn(":memory:", code_rev)

    def test_diagnose_failure_routes_compile_and_json_targets(self):
        client = mock.MagicMock()
        qa = QAEngineerAgent(client)

        # Compile failure in source fast-paths to CODER without LLM call
        comp_fail = BuildTestResult(
            compiled=False,
            built=False,
            tests_passed=False,
            compile_command="python -m py_compile",
            stderr='File "queue_engine.py", line 10: SyntaxError',
            summary="Compilation failed",
        )
        diag_comp = qa.diagnose_failure(
            "Task", "# Spec", {"queue_engine.py": "def x(:", "test_q.py": "pass"}, comp_fail
        )
        self.assertEqual(diag_comp["target"], "CODER")
        client.generate.assert_not_called()

        # Test failure uses LLM JSON diagnosis
        client.generate.return_value = json.dumps(
            {
                "target": "QA",
                "root_cause": "Float tolerance too tight for clock refill",
                "fix_instructions": "Use places=2 in assertAlmostEqual",
            }
        )
        test_fail = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            test_command="python -m unittest",
            exit_code=1,
            tests_run=3,
            failures=1,
            stderr="AssertionError: 1.000003 != 1.0",
            summary="Tests failed",
        )
        diag_qa = qa.diagnose_failure(
            "Task", "# Spec", {"limiter.py": "pass", "test_q.py": "pass"}, test_fail
        )
        self.assertEqual(diag_qa["target"], "QA")
        self.assertIn("places=2", diag_qa["fix_instructions"])


class TestQAWorkflowGateIntegration(unittest.TestCase):
    def setUp(self):
        from tests.fake_llm import patch_fake_llm

        self.old_perm_env = os.environ.get(PERMISSIONS_FILE_ENV)
        self.old_researcher = config.RESEARCHER_MODE
        self.old_max_qa = config.QA_MAX_ATTEMPTS
        config.RESEARCHER_MODE = "off"
        self._fake_ctx = patch_fake_llm()
        self._fake_ctx.__enter__()
        self.tmpdir = tempfile.TemporaryDirectory(prefix="swainiti-qa-wf-")
        self.repo = Path(self.tmpdir.name)
        os.environ[PERMISSIONS_FILE_ENV] = str(self.repo / ".swainiti" / "perms.json")

    def tearDown(self):
        self._fake_ctx.__exit__(None, None, None)
        config.RESEARCHER_MODE = self.old_researcher
        config.QA_MAX_ATTEMPTS = self.old_max_qa
        if self.old_perm_env is None:
            os.environ.pop(PERMISSIONS_FILE_ENV, None)
        else:
            os.environ[PERMISSIONS_FILE_ENV] = self.old_perm_env
        self.tmpdir.cleanup()

    def test_workflow_graph_contains_qa_gate_edges_before_reviewer(self):
        wf = create_swainiti_workflow()
        edges = {(e.from_node.name, e.to_node.name, e.route) for e in wf.edges}
        self.assertIn(("verify_completion", "qa_test", "done"), edges)
        self.assertIn(("qa_test", "coder_qa_fix", "fix_code"), edges)
        self.assertIn(("qa_test", "qa_fix_tests", "fix_tests"), edges)
        self.assertIn(("qa_test", "stage_pre_review", "passed"), edges)
        self.assertIn(("qa_test", "promote_and_finalize", "qa_failed"), edges)
        self.assertIn(("coder_revision", "qa_test", "qa"), edges)
        self.assertIn(("coder_revision", "review_dispute_hitl", "hitl"), edges)
        self.assertIn(("review_dispute_hitl", "qa_test", None), edges)

    def test_reviewer_never_engaged_when_qa_gate_fails(self):
        config.QA_MAX_ATTEMPTS = 2
        orch = Orchestrator(repo_path=str(self.repo))

        broken_coder_resp = "[FILE: broken.py]\n```python\ndef add(a, b):\n    return a - b\n```\n"
        real_test_resp = (
            "[FILE: test_broken.py]\n```python\n"
            "import unittest\nfrom broken import add\n\n"
            "class TestBroken(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n"
            "```\n"
        )

        with (
            mock.patch.object(orch.pipeline.review_stage, "run_reviewer_step") as mock_reviewer,
            mock.patch(
                "swainiti.agents.coder.SimpleCoderAgent.run", return_value=broken_coder_resp
            ),
            mock.patch(
                "swainiti.agents.qa.QAEngineerAgent.generate_tests",
                return_value=(
                    {"test_broken.py": real_test_resp.split("```python\n")[1].split("```")[0]},
                    None,
                    real_test_resp,
                ),
            ),
        ):
            result = orch.run_task(
                "Create add function in broken.py",
                model_override="gemma",
                skip_permission_gate=True,
                interactive=False,
            )

        self.assertEqual(result.status, "qa_failed")
        self.assertFalse(result.is_approved)
        # Strict gate: Reviewer MUST NOT be engaged when tests fail!
        mock_reviewer.assert_not_called()
        # No broken files promoted to workspace root
        non_swainiti = [p.name for p in self.repo.iterdir() if p.name != ".swainiti"]
        self.assertEqual(non_swainiti, [])
        # Test report recorded in .swainiti/<task>/test_report.md
        report_path = self.repo / ".swainiti" / result.task_name / "test_report.md"
        self.assertTrue(report_path.is_file())
        self.assertIn("FAILED", report_path.read_text(encoding="utf-8"))

    def test_failing_real_unittest_triggers_coder_fix_then_passes_to_reviewer(self):
        """Real subprocess unittest catches bug -> routes to Coder -> fix passes -> Reviewer approves."""
        config.QA_MAX_ATTEMPTS = 3
        orch = Orchestrator(repo_path=str(self.repo))

        coder_responses = [
            "[FILE: calc.py]\n```python\ndef add(a: int, b: int) -> int:\n    return a - b\n```\n",
            "[FILE: calc.py]\n```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\n",
        ]
        test_code = (
            "import unittest\n"
            "from calc import add\n\n"
            "class TestCalc(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n"
        )

        with (
            mock.patch("swainiti.agents.coder.SimpleCoderAgent.run", side_effect=coder_responses),
            mock.patch(
                "swainiti.agents.qa.QAEngineerAgent.generate_tests",
                return_value=({"test_calc.py": test_code}, None, "ok"),
            ),
            mock.patch(
                "swainiti.agents.qa.QAEngineerAgent.diagnose_failure",
                return_value={
                    "target": "CODER",
                    "root_cause": "add() subtracts instead of adding",
                    "fix_instructions": "Change return a - b to return a + b in calc.py",
                },
            ),
            mock.patch.object(orch, "_is_coder_done", return_value=(True, "Done")),
        ):
            result = orch.run_task(
                "Create add function in calc.py",
                model_override="gemma",
                skip_permission_gate=True,
                interactive=False,
            )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.is_approved)
        self.assertTrue((self.repo / "calc.py").is_file())
        self.assertTrue((self.repo / "test_calc.py").is_file())
        self.assertIn("return a + b", (self.repo / "calc.py").read_text(encoding="utf-8"))
        report = (self.repo / ".swainiti" / result.task_name / "test_report.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("PASSED", report)

    def test_qa_testability_revision_request_nudges_coder_before_pass(self):
        """QA flags source as not test-friendly -> Coder revises -> tests pass -> Reviewer approves."""
        config.QA_MAX_ATTEMPTS = 3
        orch = Orchestrator(repo_path=str(self.repo))

        coder_responses = [
            "[FILE: svc.py]\n```python\ndef get_val():\n    return 0\n```\n",
            "[FILE: svc.py]\n```python\ndef get_val(seed: int = 42) -> int:\n    return seed\n```\n",
        ]
        test_code = (
            "import unittest\n"
            "from svc import get_val\n\n"
            "class TestSvc(unittest.TestCase):\n"
            "    def test_injectable_seed(self):\n"
            "        self.assertEqual(get_val(99), 99)\n"
        )
        qa_gen_calls = [
            ({"test_svc.py": test_code}, "Accept injectable seed parameter in get_val()", "rev"),
            ({"test_svc.py": test_code}, None, "ok"),
        ]

        with (
            mock.patch(
                "swainiti.agents.coder.SimpleCoderAgent.run", side_effect=coder_responses
            ) as mock_coder,
            mock.patch(
                "swainiti.agents.qa.QAEngineerAgent.generate_tests", side_effect=qa_gen_calls
            ),
            mock.patch.object(orch, "_is_coder_done", return_value=(True, "Done")),
        ):
            result = orch.run_task(
                "Create svc.py",
                model_override="gemma",
                skip_permission_gate=True,
                interactive=False,
            )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.is_approved)
        self.assertEqual(mock_coder.call_count, 2)
        self.assertIn("seed: int = 42", (self.repo / "svc.py").read_text(encoding="utf-8"))

    def test_completion_verifier_uses_manifest_and_summaries_for_large_codebase(self):
        """CodeCompletionVerifier emits full manifest + compact summaries for large multi-file outputs."""
        from swainiti.agents.code_completion_verifier import CodeCompletionVerifierAgent

        client = mock.MagicMock()
        verifier = CodeCompletionVerifierAgent(client, repo_path=str(self.repo))

        big_body = "\n".join(f"        value_{i} = {i} * 2" for i in range(300))
        files = {
            "pkg/a.py": f"class Alpha:\n    def run_a(self):\n{big_body}\n",
            "pkg/rate_limiter.py": f"class TokenBucket:\n    def acquire(self):\n{big_body}\n",
            "pkg/z.py": f"class Zeta:\n    def run_z(self):\n{big_body}\n",
        }
        prompt = verifier._build_prompt("Build job queue", "## Spec\nImplement TokenBucket", files)

        self.assertIn("Generated Files Manifest (3 files):", prompt)
        self.assertIn("- pkg/rate_limiter.py", prompt)
        self.assertIn("Generated File Structural Summaries", prompt)
        self.assertIn("class TokenBucket", prompt)
        self.assertIn("def acquire", prompt)
        self.assertLess(len(prompt), 8000)

    def test_qa_fix_updates_existing_tests_in_place_and_parses_multiline_json(self):
        """QA fix turns reuse existing test paths and parse unescaped multiline JSON cleanly."""
        client = mock.MagicMock()
        client.generate.return_value = (
            "[FILE: tests/test_core.py]\n```python\nimport unittest\n```\n\n"
            "[FILE: tests/test_core_duplicate.py]\n```python\nimport unittest\n```\n"
        )
        qa = QAEngineerAgent(client, repo_path=str(self.repo))
        updated, _, _ = qa.generate_tests(
            task_description="Fix tests",
            spec="Spec",
            source_files={"pkg/core.py": "def f(): return 1\n"},
            existing_tests={"tests/test_core.py": "import unittest\n"},
            failure_feedback="Fix assertion in tests/test_core.py",
        )
        self.assertEqual(list(updated.keys()), ["tests/test_core.py"])

        raw_multiline = (
            '{"target": "CODER", "root_cause": "bug", "fix_instructions": "line1\nline2"}'
        )
        parsed = QAEngineerAgent._parse_diagnosis_json(raw_multiline)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["target"], "CODER")
        self.assertIn("line2", parsed["fix_instructions"])

    def test_qa_regression_guard_reverts_worse_coder_edit_and_protects_tests(self):
        """A destructive Coder fix attempt is reverted to the best snapshot and cannot overwrite tests."""
        config.QA_MAX_ATTEMPTS = 4
        orch = Orchestrator(repo_path=str(self.repo))

        # Attempt 1: 1/2 tests pass (mul works, add buggy)
        # Attempt 2 (Coder regression): breaks BOTH add & mul AND tries to overwrite test_math.py!
        # Attempt 3 (after rollback to Attempt 1): fixes add cleanly -> 2/2 pass -> Reviewer approves!
        coder_responses = [
            "[FILE: mathmod.py]\n```python\ndef add(a, b): return a - b\ndef mul(a, b): return a * b\n```\n",
            (
                "[FILE: mathmod.py]\n```python\ndef add(a, b): return 0\ndef mul(a, b): return 0\n```\n"
                "[FILE: test_math.py]\n```python\n# coder tried to sabotage test\n```\n"
            ),
            "[FILE: mathmod.py]\n```python\ndef add(a, b): return a + b\ndef mul(a, b): return a * b\n```\n",
        ]
        test_code = (
            "import unittest\n"
            "from mathmod import add, mul\n\n"
            "class TestMath(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(add(2, 3), 5)\n"
            "    def test_mul(self):\n"
            "        self.assertEqual(mul(2, 3), 6)\n"
        )
        with (
            mock.patch(
                "swainiti.agents.coder.SimpleCoderAgent.run", side_effect=coder_responses
            ) as mock_coder,
            mock.patch(
                "swainiti.agents.qa.QAEngineerAgent.generate_tests",
                return_value=({"test_math.py": test_code}, None, "ok"),
            ),
            mock.patch(
                "swainiti.agents.qa.QAEngineerAgent.diagnose_failure",
                return_value={
                    "target": "CODER",
                    "root_cause": "add returns a - b",
                    "fix_instructions": "Fix add() in mathmod.py to return a + b",
                },
            ),
            mock.patch.object(orch, "_is_coder_done", return_value=(True, "Done")),
        ):
            result = orch.run_task(
                "Create mathmod.py with add and mul",
                model_override="gemma",
                skip_permission_gate=True,
                interactive=False,
            )

        self.assertEqual(result.status, "completed")
        self.assertTrue(result.is_approved)
        self.assertEqual(mock_coder.call_count, 3)
        # Third Coder call must receive REGRESSION WARNING from rollback
        third_call_kwargs = mock_coder.call_args_list[2].kwargs
        self.assertIn("REGRESSION WARNING", third_call_kwargs.get("nudge", ""))
        # Test file was NOT overwritten by Coder's sabotage attempt
        self.assertIn("self.assertEqual(add(2, 3), 5)", (self.repo / "test_math.py").read_text())

    def test_qa_generates_tests_per_module_for_multi_module_projects(self):
        """Multi-module source trees author one focused test file per module to avoid monolithic timeouts."""
        client = mock.MagicMock()
        client.generate.side_effect = [
            "[FILE: tests/test_db.py]\n```python\nimport unittest\n```\n",
            "[FILE: tests/test_limiter.py]\n```python\nimport unittest\n```\n",
        ]
        qa = QAEngineerAgent(client, repo_path=str(self.repo))
        pad = "\n".join(f"    # line {i}" for i in range(120))
        sources = {
            "src/pkg/__init__.py": "from .db import DB\n",
            "src/pkg/db.py": f"class DB:\n    def save(self): pass\n{pad}\n",
            "src/pkg/limiter.py": f"class Limiter:\n    def allow(self): return True\n{pad}\n",
        }
        old_mode = config.RESEARCHER_MODE
        config.RESEARCHER_MODE = "off"
        try:
            tests, rev, _ = qa.generate_tests("Build pkg", "Spec", sources)
        finally:
            config.RESEARCHER_MODE = old_mode

        self.assertIsNone(rev)
        self.assertEqual(sorted(tests.keys()), ["tests/test_db.py", "tests/test_limiter.py"])
        self.assertEqual(client.generate.call_count, 2)


class TestNodeNpmEaccesFallbackAndQaRoutingGuardrails(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmpdir.name)
        self.old_researcher = config.RESEARCHER_MODE
        self.old_sandbox = config.SANDBOX_READ_ONLY
        config.RESEARCHER_MODE = "off"
        config.SANDBOX_READ_ONLY = False

    def tearDown(self):
        config.RESEARCHER_MODE = self.old_researcher
        config.SANDBOX_READ_ONLY = self.old_sandbox
        self.tmpdir.cleanup()

    def test_npm_install_uses_default_cache_without_setting_npm_config_cache(self):
        from swainiti import test_runner

        sandbox = self.repo / "sandbox"
        sandbox.mkdir()
        (sandbox / "package.json").write_text(
            '{"name": "demo", "dependencies": {"zod": "^3.0.0"}}', encoding="utf-8"
        )
        calls: list[dict[str, object]] = []

        def _fake_run(cmd, *, cwd, timeout_seconds=60.0, extra_env=None):
            calls.append({"cmd": list(cmd), "extra_env": extra_env})
            return (0, "added 1 package", "", False)

        with (
            mock.patch.object(
                test_runner, "_select_node_install_command", return_value=["npm", "install"]
            ),
            mock.patch.object(test_runner, "_run_isolated_command", side_effect=_fake_run),
            mock.patch.dict(os.environ, {"NPM_CONFIG_CACHE": ""}, clear=False),
        ):
            _, build_cmd, fail_res = test_runner._run_node_build_gate(sandbox, "", 60.0, 0.0)

        self.assertIsNone(fail_res)
        self.assertEqual(build_cmd, "npm install")
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0]["extra_env"])

    def test_npm_install_eacces_non_tty_ci_auto_retries_with_isolated_cache(self):
        from swainiti import test_runner

        sandbox = self.repo / "sandbox"
        sandbox.mkdir()
        (sandbox / "package.json").write_text(
            '{"name": "demo", "dependencies": {"zod": "^3.0.0"}}', encoding="utf-8"
        )
        calls: list[dict[str, object]] = []

        def _fake_run(cmd, *, cwd, timeout_seconds=60.0, extra_env=None):
            calls.append({"cmd": list(cmd), "cwd": cwd, "extra_env": extra_env})
            if len(calls) == 1:
                return (
                    243,
                    "",
                    "npm error code EACCES\nnpm error path /Users/me/.npm/_cacache/index-v5",
                    False,
                )
            return (0, "added 1 package", "", False)

        with (
            mock.patch.object(
                test_runner, "_select_node_install_command", return_value=["npm", "install"]
            ),
            mock.patch.object(test_runner, "_run_isolated_command", side_effect=_fake_run),
            mock.patch.object(test_runner.Prompt, "ask") as mock_prompt,
            mock.patch.dict(os.environ, {"NPM_CONFIG_CACHE": "", "CI": "true"}, clear=False),
            self.assertLogs("swainiti.test_runner", level="WARNING") as logs,
        ):
            _, build_cmd, fail_res = test_runner._run_node_build_gate(sandbox, "", 60.0, 0.0)

        mock_prompt.assert_not_called()
        self.assertIsNone(fail_res)
        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[0]["extra_env"])
        retry_env = calls[1]["extra_env"]
        self.assertIsInstance(retry_env, dict)
        assert isinstance(retry_env, dict)
        self.assertIn("NPM_CONFIG_CACHE", retry_env)
        self.assertTrue(str(retry_env["NPM_CONFIG_CACHE"]).startswith(str(sandbox)))
        self.assertIn("isolated NPM_CONFIG_CACHE", build_cmd)
        joined_logs = "\n".join(logs.output)
        self.assertIn('sudo chown -R $(id -u):$(id -g) "$HOME/.npm"', joined_logs)

    def test_npm_install_eacces_tty_retry_uses_default_cache(self):
        from swainiti import test_runner

        sandbox = self.repo / "sandbox"
        sandbox.mkdir()
        (sandbox / "package.json").write_text(
            '{"name": "demo", "dependencies": {"zod": "^3.0.0"}}', encoding="utf-8"
        )
        calls: list[dict[str, object]] = []

        def _fake_run(cmd, *, cwd, timeout_seconds=60.0, extra_env=None):
            calls.append({"cmd": list(cmd), "extra_env": extra_env})
            if len(calls) == 1:
                return (
                    243,
                    "",
                    "npm error code EACCES\nnpm error path /Users/me/.npm/_cacache",
                    False,
                )
            return (0, "added 1 package", "", False)

        with (
            mock.patch.object(
                test_runner, "_select_node_install_command", return_value=["npm", "install"]
            ),
            mock.patch.object(test_runner, "_run_isolated_command", side_effect=_fake_run),
            mock.patch.object(test_runner, "_is_interactive_tty", return_value=True),
            mock.patch.object(test_runner.Prompt, "ask", return_value="retry") as mock_prompt,
            mock.patch.dict(os.environ, {"NPM_CONFIG_CACHE": ""}, clear=False),
            self.assertLogs("swainiti.test_runner", level="WARNING"),
        ):
            _, build_cmd, fail_res = test_runner._run_node_build_gate(sandbox, "", 60.0, 0.0)

        mock_prompt.assert_called_once()
        self.assertIsNone(fail_res)
        self.assertEqual(len(calls), 2)
        self.assertIsNone(calls[0]["extra_env"])
        self.assertIsNone(calls[1]["extra_env"])
        self.assertNotIn("isolated NPM_CONFIG_CACHE", build_cmd)

    def test_npm_install_eacces_tty_temp_and_eof_use_isolated_cache(self):
        from swainiti import test_runner

        for prompt_effect in ("temp", EOFError()):
            with self.subTest(prompt_effect=prompt_effect):
                sandbox = self.repo / f"sandbox-{type(prompt_effect).__name__}"
                sandbox.mkdir(exist_ok=True)
                (sandbox / "package.json").write_text(
                    '{"name": "demo", "dependencies": {"zod": "^3.0.0"}}', encoding="utf-8"
                )
                calls: list[dict[str, object]] = []

                def _fake_run(cmd, *, cwd, timeout_seconds=60.0, extra_env=None):
                    calls.append({"cmd": list(cmd), "extra_env": extra_env})
                    if len(calls) == 1:
                        return (
                            243,
                            "",
                            "npm error code EACCES\nnpm error path /Users/me/.npm/_cacache",
                            False,
                        )
                    return (0, "added 1 package", "", False)

                prompt_kwargs = (
                    {"side_effect": prompt_effect}
                    if isinstance(prompt_effect, BaseException)
                    else {"return_value": prompt_effect}
                )
                with (
                    mock.patch.object(
                        test_runner, "_select_node_install_command", return_value=["npm", "install"]
                    ),
                    mock.patch.object(test_runner, "_run_isolated_command", side_effect=_fake_run),
                    mock.patch.object(test_runner, "_is_interactive_tty", return_value=True),
                    mock.patch.object(test_runner.Prompt, "ask", **prompt_kwargs),
                    mock.patch.dict(os.environ, {"NPM_CONFIG_CACHE": ""}, clear=False),
                    self.assertLogs("swainiti.test_runner", level="WARNING"),
                ):
                    _, build_cmd, fail_res = test_runner._run_node_build_gate(
                        sandbox, "", 60.0, 0.0
                    )

                self.assertIsNone(fail_res)
                self.assertEqual(len(calls), 2)
                retry_env = calls[1]["extra_env"]
                self.assertIsInstance(retry_env, dict)
                assert isinstance(retry_env, dict)
                self.assertTrue(str(retry_env["NPM_CONFIG_CACHE"]).startswith(str(sandbox)))
                self.assertIn("isolated NPM_CONFIG_CACHE", build_cmd)

    def test_npm_install_eacces_tty_abort_fails_without_retry_with_chown_hint(self):
        from swainiti import test_runner

        sandbox = self.repo / "sandbox-abort"
        sandbox.mkdir()
        (sandbox / "package.json").write_text(
            '{"name": "demo", "dependencies": {"zod": "^3.0.0"}}', encoding="utf-8"
        )
        calls: list[dict[str, object]] = []

        def _fake_run(cmd, *, cwd, timeout_seconds=60.0, extra_env=None):
            calls.append({"cmd": list(cmd), "extra_env": extra_env})
            return (
                243,
                "",
                "npm error code EACCES\nnpm error path /Users/me/.npm/_cacache",
                False,
            )

        with (
            mock.patch.object(
                test_runner, "_select_node_install_command", return_value=["npm", "install"]
            ),
            mock.patch.object(test_runner, "_run_isolated_command", side_effect=_fake_run),
            mock.patch.object(test_runner, "_is_interactive_tty", return_value=True),
            mock.patch.object(test_runner.Prompt, "ask", return_value="abort") as mock_prompt,
            mock.patch.dict(os.environ, {"NPM_CONFIG_CACHE": ""}, clear=False),
            self.assertLogs("swainiti.test_runner", level="WARNING"),
        ):
            _, _, fail_res = test_runner._run_node_build_gate(sandbox, "", 60.0, 0.0)

        mock_prompt.assert_called_once()
        self.assertEqual(len(calls), 1)
        self.assertIsNotNone(fail_res)
        assert fail_res is not None
        self.assertFalse(fail_res.built)
        self.assertIn('sudo chown -R $(id -u):$(id -g) "$HOME/.npm"', fail_res.stderr)
        self.assertIn('sudo chown -R $(id -u):$(id -g) "$HOME/.npm"', fail_res.summary)

    def test_npm_install_non_eacces_error_does_not_trigger_cache_fallback(self):
        from swainiti import test_runner

        sandbox = self.repo / "sandbox"
        sandbox.mkdir()
        (sandbox / "package.json").write_text(
            '{"name": "demo", "dependencies": {"vitest": "^99.99.99"}}', encoding="utf-8"
        )
        calls: list[dict[str, object]] = []

        def _fake_run(cmd, *, cwd, timeout_seconds=60.0, extra_env=None):
            calls.append({"cmd": list(cmd), "extra_env": extra_env})
            return (
                1,
                "",
                "npm error code ETARGET\nnpm error notarget No matching version found",
                False,
            )

        with (
            mock.patch.object(
                test_runner, "_select_node_install_command", return_value=["npm", "install"]
            ),
            mock.patch.object(test_runner, "_run_isolated_command", side_effect=_fake_run),
            mock.patch.dict(os.environ, {"NPM_CONFIG_CACHE": ""}, clear=False),
        ):
            _, _, fail_res = test_runner._run_node_build_gate(sandbox, "", 60.0, 0.0)

        self.assertIsNotNone(fail_res)
        assert fail_res is not None
        self.assertFalse(fail_res.built)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("chown", fail_res.stderr)

    def _run_qa_stage_with_failure(
        self,
        *,
        generated_files: dict[str, str],
        stderr: str,
        summary: str = "1 test failed",
        prior_attempts: list[dict[str, object]] | None = None,
    ):
        from swainiti.context import TaskContext
        from swainiti.stages.qa import QAStage

        orch = Orchestrator(repo_path=str(self.repo))
        stage = QAStage(orch)
        tc = TaskContext(task="Build CLI", task_name="qa-guard-test", repo_path=str(self.repo))
        fake_result = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            tests_run=1,
            errors=1,
            stderr=stderr,
            summary=summary,
        )
        fake_client = mock.MagicMock()
        with (
            mock.patch.object(QAEngineerAgent, "run_tests", return_value=fake_result),
            mock.patch.object(
                QAEngineerAgent,
                "diagnose_failure",
                return_value={
                    "target": "QA",
                    "root_cause": "test failed",
                    "fix_instructions": "Adjust test imports.",
                },
            ),
        ):
            return stage.run_qa_gate_step(
                task_description="Build CLI",
                spec="Spec",
                generated_files=dict(generated_files),
                client=fake_client,
                task_context=tc,
                attempt=2,
                prior_attempts=prior_attempts,
            )

    def test_qa_guardrail_overrides_fix_tests_to_fix_code_on_source_nameerror(self):
        tb = (
            "Traceback (most recent call last):\n"
            '  File "/tmp/swainiti-qa-sandbox-abc/tests/test_cli.py", line 12, in test_run\n'
            '    cli.main(["--json"])\n'
            '  File "/tmp/swainiti-qa-sandbox-abc/cli.py", line 27, in main\n'
            "    return json.dumps(result)\n"
            "NameError: name 'json' is not defined\n"
        )
        verdict, _, diagnosis, _ = self._run_qa_stage_with_failure(
            generated_files={
                "cli.py": "def main(args): return json.dumps(args)\n",
                "tests/test_cli.py": "import unittest\n",
            },
            stderr=tb,
        )
        self.assertEqual(verdict, "fix_code")
        assert diagnosis is not None
        self.assertEqual(diagnosis["target"], "CODER")
        self.assertIn("SOURCE-TRACEBACK GUARDRAIL", diagnosis["fix_instructions"])
        self.assertIn("cli.py", diagnosis["fix_instructions"])

    def test_qa_guardrail_overrides_fix_tests_to_fix_code_on_source_importerror(self):
        tb = (
            "Traceback (most recent call last):\n"
            '  File "/tmp/swainiti-qa-sandbox-xyz/tests/test_cli.py", line 3, in <module>\n'
            "    import src.cli\n"
            '  File "/tmp/swainiti-qa-sandbox-xyz/src/cli.py", line 2, in <module>\n'
            "    from .models import Expense\n"
            "ImportError: attempted relative import with no known parent package\n"
        )
        verdict, _, diagnosis, _ = self._run_qa_stage_with_failure(
            generated_files={
                "src/cli.py": "from .models import Expense\n",
                "tests/test_cli.py": "import unittest\n",
            },
            stderr=tb,
        )
        self.assertEqual(verdict, "fix_code")
        assert diagnosis is not None
        self.assertEqual(diagnosis["target"], "CODER")
        self.assertIn("src/cli.py", diagnosis["fix_instructions"])

    def test_qa_guardrail_overrides_fix_tests_to_fix_code_on_repeated_fix_tests_stagnation(self):
        from swainiti.stages.qa import build_qa_failure_signature

        err = "FAIL: test_total (tests.test_calc.TestCalc)\nAssertionError: 10 != 12\n"
        prior = [
            {
                "attempt": 1,
                "target": "QA",
                "summary": "1 test failed",
                "failure_excerpt": build_qa_failure_signature(err)[:500],
            }
        ]
        verdict, _, diagnosis, _ = self._run_qa_stage_with_failure(
            generated_files={
                "calc.py": "def total(): return 10\n",
                "tests/test_calc.py": "import unittest\n",
            },
            stderr=err,
            summary="Tests failed: FAIL: test_total (error: assertion mismatch)",
            prior_attempts=prior,
        )
        self.assertEqual(verdict, "fix_code")
        assert diagnosis is not None
        self.assertEqual(diagnosis["target"], "CODER")
        self.assertIn("STAGNANT FIX_TESTS GUARDRAIL", diagnosis["fix_instructions"])

        # Also verify fallback branch (stderr without signature tokens) matches stdout+stderr signature
        plain_err = "custom runner failure line 1\ncustom runner failure line 2\n"
        prior_plain = [
            {
                "attempt": 1,
                "target": "QA",
                "summary": "Tests failed: custom error: 1",
                "failure_excerpt": build_qa_failure_signature(plain_err)[:500],
            }
        ]
        verdict2, _, diag2, _ = self._run_qa_stage_with_failure(
            generated_files={
                "calc.py": "def total(): return 10\n",
                "tests/test_calc.py": "import unittest\n",
            },
            stderr=plain_err,
            summary="Tests failed: custom error: 1",
            prior_attempts=prior_plain,
        )
        self.assertEqual(verdict2, "fix_code")
        assert diag2 is not None
        self.assertEqual(diag2["target"], "CODER")
        self.assertIn("STAGNANT FIX_TESTS GUARDRAIL", diag2["fix_instructions"])

    def test_qa_guardrail_preserves_fix_tests_for_legitimate_test_file_failures(self):
        # 1. AssertionError on first attempt stays fix_tests
        verdict_assert, _, diag_assert, _ = self._run_qa_stage_with_failure(
            generated_files={
                "calc.py": "def total(): return 10\n",
                "tests/test_calc.py": "import unittest\n",
            },
            stderr=(
                "Traceback (most recent call last):\n"
                '  File "/tmp/swainiti-qa-sandbox-1/tests/test_calc.py", line 8, in test_total\n'
                "    self.assertEqual(total(), 12)\n"
                "AssertionError: 10 != 12\n"
            ),
        )
        self.assertEqual(verdict_assert, "fix_tests")
        assert diag_assert is not None
        self.assertEqual(diag_assert["target"], "QA")

        # 2. NameError originating inside tests/test_calc.py itself stays fix_tests
        verdict_test_err, _, diag_test_err, _ = self._run_qa_stage_with_failure(
            generated_files={
                "calc.py": "def total(): return 10\n",
                "tests/test_calc.py": "import unittest\n",
            },
            stderr=(
                "Traceback (most recent call last):\n"
                '  File "/tmp/swainiti-qa-sandbox-2/tests/test_calc.py", line 4, in test_total\n'
                "    self.assertEqual(missing_helper(), 10)\n"
                "NameError: name 'missing_helper' is not defined\n"
            ),
        )
        self.assertEqual(verdict_test_err, "fix_tests")
        assert diag_test_err is not None
        self.assertEqual(diag_test_err["target"], "QA")


class TestQaPipelineStabilityFixes(unittest.TestCase):
    """Tests for QA coverage-audit gating, catastrophic-only revert, and COMPLEX budget."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmpdir.name)
        self.old_researcher = config.RESEARCHER_MODE
        self.old_sandbox = config.SANDBOX_READ_ONLY
        self.old_max_qa = config.QA_MAX_ATTEMPTS
        self.old_complex_max_qa = config.QA_COMPLEX_MAX_ATTEMPTS
        config.RESEARCHER_MODE = "off"
        config.SANDBOX_READ_ONLY = False

    def tearDown(self):
        config.RESEARCHER_MODE = self.old_researcher
        config.SANDBOX_READ_ONLY = self.old_sandbox
        config.QA_MAX_ATTEMPTS = self.old_max_qa
        config.QA_COMPLEX_MAX_ATTEMPTS = self.old_complex_max_qa
        self.tmpdir.cleanup()

    def _make_stub_client(self):
        class _StubClient:
            model = "local-stub"

            def generate(self, *args, **kwargs):
                return ""

        return _StubClient()

    def test_attempt1_skips_audit_when_existing_tests_or_build_fail(self):
        """QA Attempt 1 must NOT author brand-new tests when existing tests or build fail."""
        from swainiti.context import TaskContext
        from swainiti.stages.qa import QAStage

        for label, failed_result in (
            (
                "existing_tests_fail",
                BuildTestResult(
                    compiled=True,
                    built=True,
                    tests_passed=False,
                    tests_run=20,
                    failures=4,
                    errors=7,
                    stderr="FAIL: test_create_task\nAssertionError: 500 != 201\n",
                    summary="Tests failed (4 failures, 7 errors)",
                ),
            ),
            (
                "compile_failed",
                BuildTestResult(
                    compiled=False,
                    built=False,
                    tests_passed=False,
                    tests_run=0,
                    errors=1,
                    stderr="SyntaxError: invalid syntax\n",
                    summary="Compilation failed",
                ),
            ),
        ):
            with self.subTest(case=label):
                orch = Orchestrator(repo_path=str(self.repo))
                stage = QAStage(orch)
                tc = TaskContext(
                    task="Build API", task_name=f"qa-skip-{label}", repo_path=str(self.repo)
                )
                files = {
                    "app.py": "def run(): return 1\n",
                    "tests/test_app.py": "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): pass\n",
                }
                with (
                    mock.patch.object(
                        QAEngineerAgent, "run_tests", return_value=failed_result
                    ) as mock_run,
                    mock.patch.object(QAEngineerAgent, "audit_test_coverage") as mock_audit,
                    mock.patch.object(QAEngineerAgent, "generate_tests") as mock_gen,
                    mock.patch.object(
                        QAEngineerAgent,
                        "diagnose_failure",
                        return_value={
                            "target": "CODER",
                            "root_cause": "handler error",
                            "fix_instructions": "Fix app.py",
                        },
                    ),
                ):
                    verdict, result, _, updated = stage.run_qa_gate_step(
                        task_description="Build API",
                        spec="Spec",
                        generated_files=dict(files),
                        client=self._make_stub_client(),
                        task_context=tc,
                        attempt=1,
                    )

                self.assertEqual(verdict, "fix_code")
                self.assertIsNotNone(result)
                self.assertEqual(updated, {})
                mock_run.assert_called_once()
                mock_audit.assert_not_called()
                mock_gen.assert_not_called()

    def test_attempt1_runs_audit_when_existing_tests_pass_or_zero_run_with_valid_build(self):
        """QA Attempt 1 invokes audit_test_coverage when existing tests pass or tests_run == 0."""
        from swainiti.context import TaskContext
        from swainiti.stages.qa import QAStage

        passing_result = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=True,
            tests_run=5,
            summary="5 tests passed",
        )
        zero_tests_result = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            tests_run=0,
            summary="No tests executed",
        )

        # Case 1: existing tests pass -> audit adds extra test -> re-runs tests to verify
        orch = Orchestrator(repo_path=str(self.repo))
        stage = QAStage(orch)
        tc = TaskContext(task="Build API", task_name="qa-audit-pass", repo_path=str(self.repo))
        files = {
            "app.py": "def run(): return 1\n",
            "tests/test_app.py": "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): pass\n",
        }
        extra_test = {
            "tests/test_edge.py": "import unittest\nclass E(unittest.TestCase):\n    def test_e(self): pass\n"
        }
        with (
            mock.patch.object(
                QAEngineerAgent, "run_tests", side_effect=[passing_result, passing_result]
            ) as mock_run,
            mock.patch.object(
                QAEngineerAgent, "audit_test_coverage", return_value=(extra_test, None, "ok")
            ) as mock_audit,
        ):
            verdict, _, _, updated = stage.run_qa_gate_step(
                task_description="Build API",
                spec="Spec",
                generated_files=dict(files),
                client=self._make_stub_client(),
                task_context=tc,
                attempt=1,
            )

        self.assertEqual(verdict, "passed")
        self.assertEqual(list(updated.keys()), ["tests/test_edge.py"])
        mock_audit.assert_called_once()
        self.assertEqual(mock_run.call_count, 2)

        # Case 2: compile/build pass with tests_run == 0 -> audit still runs to supply runnable tests
        tc2 = TaskContext(task="Build API", task_name="qa-audit-zero", repo_path=str(self.repo))
        with (
            mock.patch.object(
                QAEngineerAgent, "run_tests", side_effect=[zero_tests_result, passing_result]
            ) as mock_run2,
            mock.patch.object(
                QAEngineerAgent, "audit_test_coverage", return_value=(extra_test, None, "ok")
            ) as mock_audit2,
        ):
            verdict2, _, _, updated2 = stage.run_qa_gate_step(
                task_description="Build API",
                spec="Spec",
                generated_files=dict(files),
                client=self._make_stub_client(),
                task_context=tc2,
                attempt=1,
            )

        self.assertEqual(verdict2, "passed")
        self.assertEqual(list(updated2.keys()), ["tests/test_edge.py"])
        mock_audit2.assert_called_once()
        self.assertEqual(mock_run2.call_count, 2)

    def test_catastrophic_qa_regression_preserves_forward_progress_and_reverts_catastrophes(self):
        """Non-catastrophic downstream errors keep forward progress; catastrophes still revert."""
        # End-to-end check on _apply_qa_regression_guard: forward progress is NOT reverted
        from swainiti.adk_workflow import _apply_qa_regression_guard, _is_catastrophic_qa_regression
        from swainiti.context import TaskContext

        # 1. Exact #124 scenario: sqlite3 fixed -> failures 4->1, errors 7->11, passed stays 11, sig changes
        self.assertFalse(
            _is_catastrophic_qa_regression(
                best_score=(1, 1, 11, -11),
                best_tests_run=22,
                cur_score=(1, 1, 11, -12),
                cur_tests_run=23,
                prev_sig="ProgrammingError: sqlite3 same thread",
                cur_sig="AttributeError: DummySocket has no attribute sendall",
            )
        )
        # 2. Moderate pass dip (>=50% still pass) with NEW failure signature keeps forward progress
        self.assertFalse(
            _is_catastrophic_qa_regression(
                best_score=(1, 1, 10, -2),
                best_tests_run=12,
                cur_score=(1, 1, 6, -6),
                cur_tests_run=12,
                prev_sig="FAIL: test_a",
                cur_sig="FAIL: test_b",
            )
        )
        # 3. Compile/build regression reverts
        self.assertTrue(
            _is_catastrophic_qa_regression(
                best_score=(1, 1, 10, -2),
                best_tests_run=12,
                cur_score=(0, 0, 0, -1),
                cur_tests_run=0,
                prev_sig="FAIL: test_a",
                cur_sig="SyntaxError: bad syntax",
            )
        )
        # 4. Test discovery drop (best_tests_run > 0 -> cur_tests_run == 0) reverts
        self.assertTrue(
            _is_catastrophic_qa_regression(
                best_score=(1, 1, 0, -5),
                best_tests_run=5,
                cur_score=(1, 1, 0, -1),
                cur_tests_run=0,
                prev_sig="FAIL: test_a",
                cur_sig="ImportError: broken discovery",
            )
        )
        # 5. cur_passed < best_passed with UNCHANGED failure signature reverts
        self.assertTrue(
            _is_catastrophic_qa_regression(
                best_score=(1, 1, 10, -2),
                best_tests_run=12,
                cur_score=(1, 1, 8, -4),
                cur_tests_run=12,
                prev_sig="FAIL: test_a",
                cur_sig="FAIL: test_a",
            )
        )
        # 6. Lost >50% of passing tests reverts even if signature changed
        self.assertTrue(
            _is_catastrophic_qa_regression(
                best_score=(1, 1, 10, -2),
                best_tests_run=12,
                cur_score=(1, 1, 4, -8),
                cur_tests_run=12,
                prev_sig="FAIL: test_a",
                cur_sig="FAIL: test_b",
            )
        )

        # End-to-end check on _apply_qa_regression_guard: forward progress is NOT reverted
        orch = Orchestrator(repo_path=str(self.repo))
        rt = mock.MagicMock(orchestrator=orch)
        tc = TaskContext(task="Build API", task_name="qa-progress-keep", repo_path=str(self.repo))
        ctx = mock.MagicMock()
        ctx.state = {
            "qa_best_score": [1, 1, 11, -11],
            "qa_best_tests_run": 22,
            "qa_best_files": {"db.py": "# old broken sqlite"},
            "qa_best_diagnosis": {"target": "CODER", "fix_instructions": "Fix sqlite"},
            "qa_best_output": "ERROR: test_db\nsqlite3.ProgrammingError: same thread\n",
        }
        cur_files = {"db.py": "# fixed check_same_thread=False"}
        cur_res = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            tests_run=23,
            failures=1,
            errors=11,
            summary="11 passed, 1 failed, 11 errors",
        )
        diag, _, verdict = _apply_qa_regression_guard(
            ctx,
            rt,
            tc,
            test_result=cur_res,
            generated_files=cur_files,
            repo_files_content={},
            diagnosis={"target": "QA", "fix_instructions": "Fix DummySocket.sendall in tests"},
            current_output="ERROR: test_handler\nAttributeError: 'DummySocket' has no attribute 'sendall'\n",
            verdict="fix_tests",
        )
        self.assertEqual(verdict, "fix_tests")
        assert diag is not None
        self.assertNotIn("REGRESSION WARNING", str(diag.get("fix_instructions", "")))
        self.assertEqual(cur_files["db.py"], "# fixed check_same_thread=False")
        self.assertEqual(ctx.state["qa_best_files"]["db.py"], "# fixed check_same_thread=False")

    def test_complex_tasks_receive_seven_qa_attempts_while_simple_and_medium_keep_five(self):
        """COMPLEX tasks get 7 QA attempts by default; SIMPLE/MEDIUM keep 5; overrides respected."""
        from swainiti.adk_workflow import _resolve_max_qa_attempts

        config.QA_MAX_ATTEMPTS = 5
        config.QA_COMPLEX_MAX_ATTEMPTS = 7

        def _ctx_with(state: dict[str, object]):
            c = mock.MagicMock()
            c.state = dict(state)
            return c

        with mock.patch.dict(os.environ, {"SWAINITI_QA_MAX_ATTEMPTS": ""}, clear=False):
            self.assertEqual(_resolve_max_qa_attempts(_ctx_with({"complexity": "SIMPLE"})), 5)
            self.assertEqual(_resolve_max_qa_attempts(_ctx_with({"complexity": "MEDIUM"})), 5)
            self.assertEqual(_resolve_max_qa_attempts(_ctx_with({"complexity": "COMPLEX"})), 7)
            # Explicit state override wins
            self.assertEqual(
                _resolve_max_qa_attempts(
                    _ctx_with({"complexity": "COMPLEX", "max_qa_attempts": 4})
                ),
                4,
            )

        # Explicit env override wins even for COMPLEX
        config.QA_MAX_ATTEMPTS = 3
        with mock.patch.dict(os.environ, {"SWAINITI_QA_MAX_ATTEMPTS": "3"}, clear=False):
            self.assertEqual(_resolve_max_qa_attempts(_ctx_with({"complexity": "COMPLEX"})), 3)

    def test_head_tail_truncation_preserves_early_error_tracebacks_and_trailing_summary(self):
        """Long stderr with 14 early ERROR tracebacks + trailing FAIL summary preserves BOTH."""
        from swainiti.adk_workflow import _format_qa_feedback
        from swainiti.stages.common import build_qa_code_fix_nudge
        from swainiti.test_runner import extract_concise_failure_output, truncate_head_tail

        error_blocks = [
            (
                "======================================================================\n"
                f"ERROR: test_endpoint_{i:02d} (tests.test_api.TestAPI)\n"
                "----------------------------------------------------------------------\n"
                "Traceback (most recent call last):\n"
                f'  File "/tmp/sandbox/api/database.py", line 18, in get_conn\n'
                "    self.conn.execute(sql)\n"
                "sqlite3.ProgrammingError: SQLite objects created in a thread can only be used in that same thread.\n"
            )
            for i in range(1, 15)
        ]
        fail_blocks = [
            (
                "======================================================================\n"
                f"FAIL: test_validation_{i:02d} (tests.test_api.TestAPI)\n"
                "----------------------------------------------------------------------\n"
                "Traceback (most recent call last):\n"
                '  File "/tmp/sandbox/tests/test_api.py", line 120, in test_validation\n'
                "    self.assertEqual(resp.status, 400)\n"
                "AssertionError: 500 != 400\n"
            )
            for i in range(1, 9)
        ]
        trailing_summary = (
            "----------------------------------------------------------------------\n"
            "Ran 51 tests in 0.842s\n\n"
            "FAILED (failures=8, errors=14)\n"
        )
        long_stderr = "\n".join(error_blocks + fail_blocks) + "\n" + trailing_summary
        self.assertGreater(len(long_stderr), 5500)

        # 1. truncate_head_tail helper
        truncated = truncate_head_tail(long_stderr, 4000)
        self.assertLessEqual(len(truncated), 4000)
        self.assertIn("ERROR: test_endpoint_01", truncated)
        self.assertIn("sqlite3.ProgrammingError", truncated)
        self.assertIn("... [truncated ", truncated)
        self.assertIn("FAILED (failures=8, errors=14)", truncated)

        # 2. test_report.md (BuildTestResult.to_markdown)
        res = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            tests_run=51,
            failures=8,
            errors=14,
            stderr=long_stderr,
            summary="51 tests ran (8 failures, 14 errors)",
        )
        report_md = res.to_markdown(attempt=2)
        self.assertIn("ERROR: test_endpoint_01", report_md)
        self.assertIn("sqlite3.ProgrammingError", report_md)
        self.assertIn("FAILED (failures=8, errors=14)", report_md)

        # 3. extract_concise_failure_output & QAEngineerAgent.diagnose_failure prompt
        concise = extract_concise_failure_output("", long_stderr, max_chars=4000)
        self.assertIn("ERROR: test_endpoint_01", concise)
        self.assertIn("sqlite3.ProgrammingError", concise)
        self.assertIn("FAILED (failures=8, errors=14)", concise)

        captured_prompts: list[str] = []

        def _fake_generate(prompt, *args, **kwargs):
            captured_prompts.append(prompt)
            return '{"target": "CODER", "root_cause": "sqlite thread", "fix_instructions": "set check_same_thread=False"}'

        client = mock.MagicMock()
        client.generate.side_effect = _fake_generate
        qa = QAEngineerAgent(client, repo_path=str(self.repo))
        qa.diagnose_failure(
            task_description="Build Tasks API",
            spec="Spec",
            generated_files={
                "api/database.py": "import sqlite3\n",
                "tests/test_api.py": "import unittest\n",
            },
            test_result=res,
            attempt=2,
            prior_attempts=[{"attempt": 1, "target": "CODER", "failures": 8, "errors": 14}],
        )
        self.assertTrue(captured_prompts)
        self.assertIn("ERROR: test_endpoint_01", captured_prompts[0])
        self.assertIn("sqlite3.ProgrammingError", captured_prompts[0])
        self.assertIn("FAILED (failures=8, errors=14)", captured_prompts[0])

        # 4. Coder nudge and QA feedback helpers also preserve head + tail
        nudge = build_qa_code_fix_nudge(
            {"root_cause": "fail", "fix_instructions": "fix"}, long_stderr
        )
        self.assertIn("ERROR: test_endpoint_01", nudge)
        self.assertIn("FAILED (failures=8, errors=14)", nudge)

        qa_fb = _format_qa_feedback("Fix tests", long_stderr)
        self.assertIn("ERROR: test_endpoint_01", qa_fb)
        self.assertIn("FAILED (failures=8, errors=14)", qa_fb)

    def test_repeated_http_500_and_identical_counts_trigger_diagnostic_hint(self):
        """HTTP 500 mismatches and identical (failures, errors) counts emit underlying-exception hint."""
        from swainiti.agents.qa import build_repeated_500_diagnostic_hint
        from swainiti.context import TaskContext
        from swainiti.stages.qa import QAStage

        # 1. HTTP 500 assertion mismatch (500 != 400 / 404) triggers hint
        res_500 = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            tests_run=10,
            failures=3,
            errors=0,
            stderr="FAIL: test_bad_request\nAssertionError: 500 != 400\n",
            summary="3 failures",
        )
        hint_500 = build_repeated_500_diagnostic_hint(res_500.stderr, res_500, prior_attempts=[])
        self.assertIn("HTTP 500 / REPEATED FAILURE DIAGNOSTIC HINT", hint_500)
        self.assertIn("check_same_thread=False", hint_500)
        self.assertIn("except Exception", hint_500)

        # 2. Identical (failures, errors) counts across 2+ attempts triggers hint even without 500 text
        res_stagnant = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            tests_run=20,
            failures=8,
            errors=14,
            stderr="FAIL: test_create\nAssertionError: expected dict\n",
            summary="8 failures, 14 errors",
        )
        hint_counts = build_repeated_500_diagnostic_hint(
            res_stagnant.stderr,
            res_stagnant,
            prior_attempts=[{"attempt": 1, "target": "CODER", "failures": 8, "errors": 14}],
        )
        self.assertIn("Identical failure/error counts (8 failures, 14 errors)", hint_counts)
        self.assertIn("check_same_thread=False", hint_counts)

        # 3. Single non-500 failure with no matching prior counts does NOT trigger hint
        hint_none = build_repeated_500_diagnostic_hint(
            "FAIL: test_math\nAssertionError: 4 != 5\n",
            BuildTestResult(
                compiled=True, built=True, tests_passed=False, tests_run=2, failures=1, errors=0
            ),
            prior_attempts=[{"attempt": 1, "target": "CODER", "failures": 2, "errors": 0}],
        )
        self.assertEqual(hint_none, "")

        # 4. QAStage appends the diagnostic hint into diagnosis["fix_instructions"] for SpecCoder
        orch = Orchestrator(repo_path=str(self.repo))
        stage = QAStage(orch)
        tc = TaskContext(task="Build API", task_name="qa-500-hint", repo_path=str(self.repo))
        with (
            mock.patch.object(QAEngineerAgent, "run_tests", return_value=res_500),
            mock.patch.object(
                QAEngineerAgent,
                "diagnose_failure",
                return_value={
                    "target": "CODER",
                    "root_cause": "status mismatch",
                    "fix_instructions": "Check server handler",
                },
            ),
        ):
            verdict, _, diagnosis, _ = stage.run_qa_gate_step(
                task_description="Build API",
                spec="Spec",
                generated_files={
                    "api/server.py": "def handle(): pass\n",
                    "tests/test_api.py": "import unittest\n",
                },
                client=mock.MagicMock(),
                task_context=tc,
                attempt=2,
                prior_attempts=[{"attempt": 1, "target": "CODER", "failures": 3, "errors": 0}],
            )

        self.assertEqual(verdict, "fix_code")
        assert diagnosis is not None
        self.assertIn("HTTP 500 / REPEATED FAILURE DIAGNOSTIC HINT", diagnosis["fix_instructions"])
        self.assertIn("check_same_thread=False", diagnosis["fix_instructions"])


if __name__ == "__main__":
    unittest.main()
