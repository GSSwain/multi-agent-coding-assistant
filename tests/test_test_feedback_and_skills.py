"""Unit tests for improved test failure feedback (Go parsing, same-package delta context,
prior QA attempt history, stagnation handoff) and modular dynamic tech_skills loading.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from swainiti.agents.code_completion_verifier import CodeCompletionVerifierAgent
from swainiti.agents.coder import SpecCoderAgent
from swainiti.agents.planner import PlannerAgent
from swainiti.agents.qa import QAEngineerAgent
from swainiti.agents.reviewer import ReviewerAgent
from swainiti.agents.spec import SpecAgent
from swainiti.context import TaskContext, bind_task_context
from swainiti.delta_context import build_delta_file_context
from swainiti.test_runner import (
    BuildTestResult,
    _parse_test_counts,
    extract_concise_failure_output,
    find_unannotated_test_files,
    resolve_test_command,
)


class TestGoTestRunnerAndFeedback(unittest.TestCase):
    def test_resolve_test_command_adds_verbose_flag_for_go_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "go.mod").write_text("module example.com/tasks\n\ngo 1.27\n", encoding="utf-8")
            with mock.patch(
                "swainiti.test_runner.shutil.which", return_value="/usr/local/go/bin/go"
            ):
                cmd_auto = resolve_test_command(root)
                cmd_spec = resolve_test_command(root, spec_text="Test command: `go test ./...`")
                cmd_already_v = resolve_test_command(
                    root, spec_text="Test command: `go test -v -race ./...`"
                )

        self.assertEqual(cmd_auto, ["go", "test", "-v", "./..."])
        self.assertEqual(cmd_spec, ["go", "test", "-v", "./..."])
        self.assertEqual(cmd_already_v, ["go", "test", "-v", "-race", "./..."])

    def test_parse_test_counts_parses_go_verbose_leaf_tests_without_double_counting(self):
        go_output = """=== RUN   TestValidateTask
--- PASS: TestValidateTask (0.00s)
=== RUN   TestHandlers
=== RUN   TestHandlers/HandleHealth
=== RUN   TestHandlers/HandleGetTask_NotFound
    main_test.go:166: Expected 404, got 400
=== RUN   TestHandlers/HandleGetTask_Success
    main_test.go:180: Expected 200, got 400
=== RUN   TestHandlers/HandleSkipped
--- PASS: TestHandlers/HandleHealth (0.00s)
--- FAIL: TestHandlers/HandleGetTask_NotFound (0.00s)
--- FAIL: TestHandlers/HandleGetTask_Success (0.00s)
--- SKIP: TestHandlers/HandleSkipped (0.00s)
--- FAIL: TestHandlers (0.00s)
FAIL
FAIL\tgithub.com/example/task-manager\t0.456s
"""
        ran, failures, errors, skipped = _parse_test_counts(go_output)
        # Leaf tests: TestValidateTask (PASS), HandleHealth (PASS),
        # HandleGetTask_NotFound (FAIL), HandleGetTask_Success (FAIL), HandleSkipped (SKIP)
        self.assertEqual(ran, 5)
        self.assertEqual(failures, 2)
        self.assertEqual(errors, 0)
        self.assertEqual(skipped, 1)

    def test_parse_test_counts_handles_non_verbose_go_package_summary(self):
        ok_out = "ok  \tgithub.com/example/task-manager\t0.589s\n"
        ran, failures, errors, skipped = _parse_test_counts(ok_out)
        self.assertGreaterEqual(ran, 1)
        self.assertEqual(failures, 0)
        self.assertEqual(errors, 0)
        self.assertEqual(skipped, 0)

    def test_extract_concise_failure_output_preserves_go_failures_from_verbose_logs(self):
        filler = "\n".join(
            f"=== RUN   TestPass{i}\n--- PASS: TestPass{i} (0.00s)" for i in range(80)
        )
        fail_block = (
            "--- FAIL: TestHandlers/HandleGetTask_NotFound (0.00s)\n"
            "    main_test.go:166: Expected 404, got 400\n"
        )
        concise = extract_concise_failure_output(fail_block + "\n" + filler, "", max_chars=800)
        self.assertIn("HandleGetTask_NotFound", concise)
        self.assertIn("main_test.go:166: Expected 404, got 400", concise)

    def test_find_unannotated_test_files_detects_empty_go_test_file(self):
        flagged = find_unannotated_test_files(
            {
                "main_test.go": "package main\n\nfunc helper() {}\n",
                "good_test.go": 'package main\n\nimport "testing"\n\nfunc TestOk(t *testing.T) {}\n',
            }
        )
        self.assertEqual(flagged, ["main_test.go"])


class TestSamePackageDeltaContext(unittest.TestCase):
    def test_go_failing_test_pulls_in_same_package_sibling_source_files(self):
        generated = {
            "handlers.go": 'package main\n\nfunc HandleGetTask() { id := r.PathValue("id") }\n',
            "store.go": "package main\n\ntype TaskStore struct{}\n",
            "main.go": "package main\n\nfunc main() {}\n",
            "main_test.go": "package main\n\nfunc TestHandlers() { h.HandleGetTask(rr, req) }\n",
            "otherpkg/helper.go": "package otherpkg\n\nfunc Helper() {}\n",
        }
        feedback = (
            "--- FAIL: TestHandlers/HandleGetTask_NotFound (0.00s)\n"
            "    main_test.go:166: Expected 404, got 400\n"
        )
        delta = build_delta_file_context({}, generated, feedback)
        self.assertEqual(delta["main_test.go"], generated["main_test.go"])
        self.assertEqual(delta["handlers.go"], generated["handlers.go"])
        self.assertEqual(delta["store.go"], generated["store.go"])
        self.assertEqual(delta["main.go"], generated["main.go"])
        # Unrelated other package stays summarized
        self.assertIn("UNCHANGED SUMMARY", delta["otherpkg/helper.go"])

    def test_java_failing_test_pulls_in_same_package_source_class(self):
        generated = {
            "src/main/java/com/example/TaskController.java": "package com.example;\npublic class TaskController {}\n",
            "src/test/java/com/example/TaskControllerTest.java": "package com.example;\npublic class TaskControllerTest {}\n",
            "src/main/java/com/other/Unrelated.java": "package com.other;\npublic class Unrelated {}\n",
        }
        feedback = "TaskControllerTest.java:42: expected 200 but was 400"
        delta = build_delta_file_context({}, generated, feedback)
        self.assertEqual(
            delta["src/main/java/com/example/TaskController.java"],
            generated["src/main/java/com/example/TaskController.java"],
        )
        self.assertIn("UNCHANGED SUMMARY", delta["src/main/java/com/other/Unrelated.java"])

    def test_python_failing_test_pulls_in_implicit_pytest_conftest(self):
        generated = {
            "tests/conftest.py": "import pytest\n@pytest.fixture\ndef client(): pass\n",
            "tests/unit/test_tasks.py": "def test_list(client):\n    assert client is not None\n",
            "src/app/models.py": "class Task:\n    pass\n",
        }
        feedback = (
            "FAILED tests/unit/test_tasks.py::test_list - OperationalError: no such table: tasks"
        )
        delta = build_delta_file_context({}, generated, feedback)
        self.assertEqual(delta["tests/unit/test_tasks.py"], generated["tests/unit/test_tasks.py"])
        self.assertEqual(delta["tests/conftest.py"], generated["tests/conftest.py"])
        self.assertIn("UNCHANGED SUMMARY", delta["src/app/models.py"])


class TestQADiagnosisHistoryAndStagnationGuard(unittest.TestCase):
    def test_diagnose_failure_includes_prior_attempts_and_sibling_source_files(self):
        captured_prompts: list[str] = []

        class CapturingClient:
            model = "fake-gemma"

            def generate(self, prompt: str, system_instruction: str = "", **kwargs: Any) -> str:
                captured_prompts.append(prompt)
                return (
                    '{"target": "QA", "root_cause": "main_test.go calls handler without SetPathValue", '
                    '"fix_instructions": "Use req.SetPathValue in main_test.go"}'
                )

        qa = QAEngineerAgent(CapturingClient())
        generated = {
            "handlers.go": 'package main\nfunc HandleGetTask() { id := r.PathValue("id") }\n',
            "main_test.go": "package main\nfunc TestHandlers() { h.HandleGetTask(rr, req) }\n",
        }
        result = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            test_command="go test -v ./...",
            exit_code=1,
            tests_run=4,
            failures=4,
            stdout="--- FAIL: TestHandlers/HandleGetTask_NotFound\n    main_test.go:166: Expected 404, got 400\n",
            summary="Tests failed (exit=1, run=4, failures=4, errors=0).",
        )
        prior = [
            {
                "attempt": 1,
                "target": "CODER",
                "root_cause": "Handlers missing PathValue",
                "summary": "Tests failed (exit=1, run=4, failures=4, errors=0).",
                "failure_excerpt": "main_test.go:166: Expected 404, got 400",
            }
        ]
        tc = TaskContext(
            task="Create a Go REST API",
            task_name="go-api",
            repo_path=".",
            tech_context={"language": "Go", "framework": "net/http", "build_tool": "go"},
        )
        with bind_task_context(tc):
            diag = qa.diagnose_failure(
                "Create a Go REST API",
                "spec",
                generated,
                result,
                attempt=2,
                prior_attempts=prior,
            )

        self.assertEqual(diag["target"], "QA")
        self.assertEqual(len(captured_prompts), 1)
        prompt = captured_prompts[0]
        self.assertIn("Previous QA Attempts", prompt)
        self.assertIn("Handlers missing PathValue", prompt)
        # Sibling Go handler MUST be visible in full so QA doesn't guess blindly
        self.assertIn('r.PathValue("id")', prompt)

    def test_stagnant_repeated_coder_failures_auto_handoff_to_qa(self):
        from swainiti.adk_workflow import _apply_qa_regression_guard

        class FakeCtx:
            def __init__(self) -> None:
                self.state: dict[str, Any] = {}

        ctx = FakeCtx()
        rt = mock.MagicMock()
        tc = TaskContext(task="Go API", task_name="go-api", repo_path=".")
        gen_files = {"handlers.go": "package main\n", "main_test.go": "package main\n"}
        res = BuildTestResult(
            compiled=True,
            built=True,
            tests_passed=False,
            exit_code=1,
            tests_run=4,
            failures=4,
            stdout="--- FAIL: TestHandlers/HandleGetTask_NotFound\n    main_test.go:166: Expected 404, got 400\n",
            summary="Tests failed (exit=1, run=4, failures=4, errors=0).",
        )
        diag = {
            "target": "CODER",
            "root_cause": "Handlers missing PathValue",
            "fix_instructions": "Update handlers.go",
        }
        out = res.stdout

        # Attempt 1: stays fix_code
        d1, _, v1 = _apply_qa_regression_guard(
            ctx,
            rt,
            tc,
            test_result=res,
            generated_files=dict(gen_files),
            repo_files_content={},
            diagnosis=dict(diag),
            current_output=out,
            verdict="fix_code",
        )
        self.assertEqual(v1, "fix_code")
        assert d1 is not None
        self.assertEqual(d1["target"], "CODER")

        # Attempt 2: identical failure repeats with zero progress -> hands off to QA
        d2, _, v2 = _apply_qa_regression_guard(
            ctx,
            rt,
            tc,
            test_result=res,
            generated_files=dict(gen_files),
            repo_files_content={},
            diagnosis=dict(diag),
            current_output=out,
            verdict="fix_code",
        )
        self.assertEqual(v2, "fix_tests")
        assert d2 is not None
        self.assertEqual(d2["target"], "QA")
        self.assertIn("STAGNATION HANDOFF", d2["fix_instructions"])


class TestModularTechSkills(unittest.TestCase):
    def test_detect_and_render_skills_loads_only_matching_stack(self):
        from swainiti.tech_skills import detect_tech_skills, render_skill_instructions

        go_skills = detect_tech_skills(
            tech_context={"language": "Go", "framework": "net/http", "build_tool": "go"}
        )
        self.assertEqual([s.skill_id for s in go_skills], ["go"])
        go_qa_inst = render_skill_instructions(
            "qa_diagnose",
            tech_context={"language": "Go", "framework": "net/http", "build_tool": "go"},
        )
        self.assertIn("PathValue", go_qa_inst)
        self.assertIn("SetPathValue", go_qa_inst)
        self.assertNotIn("gradlew", go_qa_inst)
        self.assertNotIn("pytest", go_qa_inst)

        spring_skills = detect_tech_skills(
            tech_context={"language": "Java", "framework": "Spring Boot", "build_tool": "Gradle"}
        )
        self.assertIn("jvm", [s.skill_id for s in spring_skills])
        self.assertIn("spring_boot", [s.skill_id for s in spring_skills])
        spring_coder_inst = render_skill_instructions(
            "coder",
            tech_context={"language": "Java", "framework": "Spring Boot", "build_tool": "Gradle"},
        )
        self.assertIn("gradlew", spring_coder_inst)
        self.assertIn("@SpringBootApplication", spring_coder_inst)
        self.assertNotIn("SetPathValue", spring_coder_inst)
        self.assertNotIn("pyproject.toml", spring_coder_inst)

        py_skills = detect_tech_skills(files=["pyproject.toml", "src/app/main.py"])
        self.assertEqual([s.skill_id for s in py_skills], ["python"])
        py_coder_inst = render_skill_instructions(
            "coder", files=["pyproject.toml", "src/app/main.py"]
        )
        self.assertIn("__init__.py", py_coder_inst)
        self.assertNotIn("gradlew", py_coder_inst)

    def test_agents_dynamically_inject_detected_stack_guidance_into_system_instructions(self):
        mock_client = mock.MagicMock()
        planner = PlannerAgent(mock_client)
        spec_agent = SpecAgent(mock_client)
        coder = SpecCoderAgent("SpecCoder", mock_client)
        verifier = CodeCompletionVerifierAgent(mock_client)
        qa = QAEngineerAgent(mock_client)
        reviewer = ReviewerAgent(mock_client)

        # Without a bound tech context, base prompts stay language-agnostic (no Gradle/Go clutter)
        base_coder = coder._build_system_instruction()
        self.assertNotIn("gradlew", base_coder)
        self.assertNotIn("SetPathValue", base_coder)

        # With Go bound, agents receive Go guidance and NOT Java/Gradle guidance
        go_tc = TaskContext(
            task="Create a Go REST API",
            task_name="go-api",
            repo_path=".",
            tech_context={"language": "Go", "framework": "net/http", "build_tool": "go"},
        )
        with bind_task_context(go_tc):
            self.assertIn("go.mod", planner._build_system_instruction())
            self.assertNotIn("gradlew", planner._build_system_instruction())
            self.assertIn("PathValue", coder._build_system_instruction())
            self.assertNotIn("JAVA FILE RULE", coder._build_system_instruction())
            self.assertIn("SetPathValue", qa._build_test_gen_system_instruction())
            self.assertIn("SetPathValue", qa._build_diagnosis_system_instruction())
            self.assertIn("go.mod", verifier._build_system_instruction())
            self.assertIn("go.mod", reviewer._build_system_instruction())

        # With Java + Spring Boot bound, agents receive JVM/Spring Boot guidance
        java_tc = TaskContext(
            task="Create a Spring Boot API",
            task_name="spring-api",
            repo_path=".",
            tech_context={"language": "Java", "framework": "Spring Boot", "build_tool": "Gradle"},
        )
        with bind_task_context(java_tc):
            self.assertIn("gradlew", planner._build_system_instruction())
            self.assertIn("@SpringBootApplication", spec_agent._build_system_instruction())
            self.assertIn(".java", coder._build_system_instruction())
            self.assertNotIn("SetPathValue", coder._build_system_instruction())
            self.assertIn("junit-platform-launcher", qa._build_test_gen_system_instruction())

    def test_cargo_test_count_parsing_and_rustup_hint_and_ca_propagation(self):
        import os
        import tempfile
        from pathlib import Path

        from swainiti.test_runner import (
            _parse_test_counts,
            _run_isolated_command,
            _run_language_build_gate,
        )

        cargo_out = (
            "running 3 tests\n"
            "test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out\n\n"
            "running 5 tests\n"
            "test result: FAILED. 4 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n"
        )
        self.assertEqual(_parse_test_counts(cargo_out), (9, 1, 0, 1))

        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            ca_file = sandbox / "proxy-ca.pem"
            ca_file.write_text("DUMMY CA", encoding="utf-8")
            (sandbox / "Cargo.toml").write_text('[package]\nname = "demo"\n', encoding="utf-8")
            (sandbox / "rust-toolchain.toml").write_text(
                '[toolchain]\nchannel = "1.100.1"\n', encoding="utf-8"
            )

            captured_env: dict[str, str] = {}

            class _FakeProc:
                returncode = 0

                def communicate(self, timeout=None):
                    return "ok", ""

            def _fake_popen(cmd, **kwargs):
                captured_env.update(kwargs.get("env") or {})
                return _FakeProc()

            with (
                mock.patch.dict(os.environ, {"SSL_CERT_FILE": str(ca_file)}, clear=False),
                mock.patch("swainiti.test_runner.subprocess.Popen", side_effect=_fake_popen),
            ):
                os.environ.pop("CARGO_HTTP_CAINFO", None)
                os.environ.pop("RUSTUP_USE_CURL", None)
                _run_isolated_command(["cargo", "check"], cwd=sandbox, timeout_seconds=10.0)
            self.assertEqual(captured_env.get("CARGO_HTTP_CAINFO"), str(ca_file))
            self.assertEqual(captured_env.get("RUSTUP_USE_CURL"), "1")

            with (
                mock.patch("swainiti.test_runner.shutil.which", return_value="/usr/bin/cargo"),
                mock.patch(
                    "swainiti.test_runner._run_isolated_command",
                    return_value=(1, "", "info: syncing channel updates for 1.100.1", False),
                ),
            ):
                _cmd, failure = _run_language_build_gate(sandbox, "", 30.0, 0.0)
            self.assertIsNotNone(failure)
            assert failure is not None
            self.assertIn("[Rustup Toolchain Hint]", failure.stderr)

    def test_extract_concise_failure_output_preserves_rust_test_panics_over_cargo_noise(self):
        from swainiti.test_runner import extract_concise_failure_output

        rust_stdout = (
            "running 2 tests\n"
            "test test_health ... ok\n"
            "test test_create_task ... FAILED\n\n"
            "failures:\n\n"
            "---- test_create_task stdout ----\n"
            "thread 'test_create_task' panicked at tests/integration_tests.rs:42:9:\n"
            "assertion `left == right` failed\n"
            "  left: 400\n"
            " right: 201\n\n"
            "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n"
        )
        noisy_stderr = (
            "\n".join(f"   Compiling dep_{i} v1.0.{i}" for i in range(120))
            + "\n"
            + "\n".join(f"warning: unused import `Foo{i}` in src/main.rs:{i}" for i in range(60))
            + "\nerror: test failed, to rerun pass `--test integration_tests`\n"
        )
        concise = extract_concise_failure_output(rust_stdout, noisy_stderr, max_chars=1500)
        self.assertNotIn("Compiling dep_50", concise)
        self.assertIn("test_create_task", concise)
        self.assertIn("panicked at tests/integration_tests.rs:42:9", concise)
        self.assertIn("left: 400", concise)
        self.assertIn("right: 201", concise)

    def test_all_agents_inject_anti_hallucination_and_ask_for_help_policy(self):
        from swainiti.agents.base import ANTI_HALLUCINATION_DIRECTIVE, apply_grounding_policy
        from swainiti.agents.clarifier import ClarifierAgent
        from swainiti.agents.coder import SimpleCoderAgent
        from swainiti.agents.researcher import ResearcherAgent
        from swainiti.tech_discovery import TechDiscoveryAgent

        mock_client = mock.MagicMock()
        agents = [
            ClarifierAgent(mock_client),
            PlannerAgent(mock_client),
            SpecAgent(mock_client),
            SimpleCoderAgent("SimpleCoder", mock_client),
            SpecCoderAgent("SpecCoder", mock_client),
            CodeCompletionVerifierAgent(mock_client),
            QAEngineerAgent(mock_client),
            ReviewerAgent(mock_client),
            ResearcherAgent(mock_client),
            TechDiscoveryAgent(mock_client),
        ]
        for agent in agents:
            sys_inst = agent._build_system_instruction()
            self.assertIn(
                "STRICT GROUNDING & HONESTY POLICY:",
                sys_inst,
                f"{type(agent).__name__} missing grounding policy",
            )
            self.assertIn("NEVER hallucinate", sys_inst)
            self.assertIn("ask the user for clarification or help", sys_inst)

        # Idempotent when applied twice
        sample = agents[0]._build_system_instruction()
        self.assertEqual(
            apply_grounding_policy(sample).count("STRICT GROUNDING & HONESTY POLICY:"),
            1,
        )
        self.assertIn("NEVER hallucinate", ANTI_HALLUCINATION_DIRECTIVE)


class TestNodeSandboxAndMultiModuleJUnit(unittest.TestCase):
    def test_parse_test_counts_vitest_jest_and_node_test(self):
        vitest_ansi = (
            " \x1b[32m✓\x1b[39m tests/api.test.ts (15 tests) 42ms\n"
            " \x1b[2mTest Files \x1b[22m \x1b[1m\x1b[32m2 passed\x1b[39m\x1b[22m (2)\n"
            " \x1b[2m     Tests \x1b[22m \x1b[1m\x1b[32m15 passed\x1b[39m\x1b[22m (15)\n"
        )
        self.assertEqual(_parse_test_counts(vitest_ansi), (15, 0, 0, 0))

        jest_out = "Test Suites: 1 failed, 1 passed, 2 total\nTests:       2 failed, 10 passed, 1 skipped, 13 total\n"
        self.assertEqual(_parse_test_counts(jest_out), (13, 2, 0, 1))

        node_out = "# tests 8\n# pass 7\n# fail 1\n# skipped 0\n"
        self.assertEqual(_parse_test_counts(node_out), (8, 1, 0, 0))

    def test_node_sandbox_runs_npm_install_and_tsc_noemit(self):
        import os

        from swainiti.test_runner import _run_node_build_gate

        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            (sandbox / "package.json").write_text(
                '{"name": "demo", "devDependencies": {"vitest": "^3.0.0", "typescript": "^5.0.0"}}',
                encoding="utf-8",
            )
            (sandbox / "tsconfig.json").write_text(
                '{"compilerOptions": {"strict": true}}',
                encoding="utf-8",
            )

            seen_cmds: list[list[str]] = []

            def fake_run(cmd, *, cwd, timeout_seconds=60.0):
                seen_cmds.append(list(cmd))
                if cmd[0] == "npm":
                    bin_dir = cwd / "node_modules" / ".bin"
                    bin_dir.mkdir(parents=True, exist_ok=True)
                    tsc_name = "tsc.cmd" if os.name == "nt" else "tsc"
                    (bin_dir / tsc_name).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
                    return 0, "added 10 packages", "", False
                return 0, "", "", False

            with (
                mock.patch(
                    "swainiti.test_runner.shutil.which",
                    side_effect=lambda name: f"/usr/bin/{name}" if name == "npm" else None,
                ),
                mock.patch("swainiti.test_runner._run_isolated_command", side_effect=fake_run),
            ):
                compile_cmd, build_cmd, failure = _run_node_build_gate(sandbox, "", 60.0, 0.0)

            self.assertIsNone(failure)
            self.assertEqual(compile_cmd, "tsc --noEmit")
            self.assertIn("npm install --no-audit --no-fund --prefer-offline", build_cmd)
            self.assertIn("tsc --noEmit", build_cmd)
            self.assertEqual(len(seen_cmds), 2)
            self.assertEqual(seen_cmds[0][:2], ["npm", "install"])
            self.assertTrue(seen_cmds[1][0].endswith(("tsc", "tsc.cmd")))
            self.assertEqual(seen_cmds[1][1], "--noEmit")

    def test_node_sandbox_symlinks_unchanged_brownfield_node_modules(self):
        from swainiti.test_runner import _run_node_build_gate

        with tempfile.TemporaryDirectory() as repo_tmp, tempfile.TemporaryDirectory() as sb_tmp:
            repo_root = Path(repo_tmp)
            sandbox = Path(sb_tmp)
            pkg = '{"name": "bf", "dependencies": {"express": "^5.0.0"}}'
            (repo_root / "package.json").write_text(pkg, encoding="utf-8")
            (repo_root / "node_modules" / "express").mkdir(parents=True)
            (sandbox / "package.json").write_text(pkg, encoding="utf-8")

            with mock.patch("swainiti.test_runner._run_isolated_command") as mock_run:
                _, build_cmd, failure = _run_node_build_gate(
                    sandbox, "", 60.0, 0.0, repo_path=str(repo_root)
                )

            self.assertIsNone(failure)
            self.assertIn("symlink(node_modules)", build_cmd)
            self.assertTrue((sandbox / "node_modules" / "express").is_dir())
            mock_run.assert_not_called()

    def test_node_sandbox_surfaces_npm_install_and_tsc_failures(self):
        from swainiti.test_runner import _run_node_build_gate

        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            (sandbox / "package.json").write_text(
                '{"name": "bad", "dependencies": {"zod": "^99.0.0"}}',
                encoding="utf-8",
            )
            with (
                mock.patch("swainiti.test_runner.shutil.which", return_value="/usr/bin/npm"),
                mock.patch(
                    "swainiti.test_runner._run_isolated_command",
                    return_value=(
                        1,
                        "",
                        "npm error ETARGET No matching version found for zod@^99.0.0",
                        False,
                    ),
                ),
            ):
                _, _, failure = _run_node_build_gate(sandbox, "", 60.0, 0.0)

            assert failure is not None
            self.assertFalse(failure.built)
            self.assertFalse(failure.tests_passed)
            self.assertIn("ETARGET", failure.stderr)

    def test_multi_module_junit_xml_reports_and_failures(self):
        from swainiti.test_runner import _extract_junit_xml_failures, _parse_junit_xml_reports

        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp)
            mod_a = sandbox / "core" / "target" / "surefire-reports"
            mod_b = sandbox / "web" / "target" / "surefire-reports"
            mod_a.mkdir(parents=True)
            mod_b.mkdir(parents=True)
            (mod_a / "TEST-example.CoreTest.xml").write_text(
                '<testsuite tests="4" failures="0" errors="0" skipped="1"></testsuite>',
                encoding="utf-8",
            )
            (mod_b / "TEST-example.WebTest.xml").write_text(
                '<testsuite tests="3" failures="1" errors="0" skipped="0">'
                '<testcase classname="example.WebTest" name="testGuest">'
                '<failure message="expected 200 but got 500">AssertionError</failure>'
                "</testcase></testsuite>",
                encoding="utf-8",
            )

            self.assertEqual(_parse_junit_xml_reports(sandbox), (7, 1, 0, 1))
            failures_text = _extract_junit_xml_failures(sandbox)
            self.assertIn("WebTest > testGuest", failures_text)
            self.assertIn("expected 200 but got 500", failures_text)


if __name__ == "__main__":
    unittest.main()
