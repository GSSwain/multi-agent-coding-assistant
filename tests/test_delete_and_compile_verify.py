"""Unit tests for sandboxed [DELETE: ...] directives, Maven/Gradle test parsing,
CodeCompletionVerifier compile+test gate, QA scope audit, and Option 1 retry research.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from maca import maca_config as config
from maca.agents.code_completion_verifier import CodeCompletionVerifierAgent
from maca.agents.coder import SimpleCoderAgent
from maca.agents.qa import QAEngineerAgent
from maca.context import TaskContext
from maca.model_knowledge import get_build_system_requirements
from maca.orchestrator import Orchestrator
from maca.test_runner import (
    BuildTestResult,
    _extract_junit_xml_failures,
    _is_jvm_compile_failure,
    _parse_junit_xml_reports,
    _parse_test_counts,
    extract_concise_failure_output,
    run_build_and_tests,
)
from maca.workspace import WorkspaceManager


class TestDeleteDirectiveAndSandbox(unittest.TestCase):
    def test_parse_whole_file_and_inline_content_deletions(self):
        coder = SimpleCoderAgent("SimpleCoder", mock.MagicMock())
        response = (
            "[DELETE: src/old_helper.py]\n\n"
            "[DELETE: src/service.py]\n"
            "```python\n"
            "def deprecated_fn():\n"
            "    return 0\n"
            "```\n\n"
            "[FILE: src/new_helper.py]\n"
            "```python\n"
            "def fresh():\n"
            "    return 1\n"
            "```\n"
        )
        file_dels, content_dels = coder.parse_deletions(response)
        files = coder.parse_files(response)

        self.assertEqual(file_dels, ["src/old_helper.py"])
        self.assertEqual(list(content_dels.keys()), ["src/service.py"])
        self.assertIn("def deprecated_fn():", content_dels["src/service.py"][0])
        # parse_files must NOT capture the fenced snippet under [DELETE: ...]
        self.assertEqual(list(files.keys()), ["src/new_helper.py"])

    def test_workspace_blocks_unsafe_and_protected_deletions(self):
        with tempfile.TemporaryDirectory(prefix="maca-del-safe-") as tmpdir:
            repo = Path(tmpdir)
            (repo / ".git").mkdir()
            (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
            (repo / ".maca").mkdir()
            (repo / ".maca" / "tasks.json").write_text("[]", encoding="utf-8")
            (repo / "src").mkdir()
            (repo / "src" / "ok.py").write_text("x = 1\n", encoding="utf-8")
            (repo / "other.py").write_text("y = 2\n", encoding="utf-8")

            ws = WorkspaceManager(str(repo), allowed_directory="src")
            self.assertTrue(ws.is_path_deletable("src/ok.py"))
            self.assertFalse(ws.is_path_deletable("other.py"))  # outside allowed_directory
            self.assertFalse(ws.is_path_deletable("../outside.py"))
            self.assertFalse(ws.is_path_deletable(".git/HEAD"))
            self.assertFalse(ws.is_path_deletable(".maca/tasks.json"))
            self.assertFalse(ws.is_path_deletable("/etc/passwd"))
            self.assertFalse(ws.is_path_deletable("\\\\server\\share\\x.py"))

            count, records = ws.apply_deletions(
                ["src/ok.py", "other.py", ".git/HEAD", ".maca/tasks.json"],
                sandbox_read_only=False,
            )
            self.assertEqual(count, 1)
            self.assertFalse((repo / "src" / "ok.py").exists())
            self.assertTrue((repo / "other.py").exists())
            self.assertTrue((repo / ".git" / "HEAD").exists())
            self.assertTrue((repo / ".maca" / "tasks.json").exists())
            blocked = [r for r in records if not r["safe"]]
            self.assertEqual(len(blocked), 3)

    def test_apply_content_deletion_and_test_file_protection(self):
        with tempfile.TemporaryDirectory(prefix="maca-del-stage-") as tmpdir:
            orch = Orchestrator(repo_path=tmpdir)
            tc = TaskContext(task="Clean up service", task_name="clean-svc", repo_path=tmpdir)
            generated = {
                "src/service.py": "class Service:\n    pass\n\nclass Duplicate:\n    pass\n",
                "src/obsolete.py": "old = 1\n",
                "tests/test_service.py": "import unittest\n",
            }
            orch.workspace.flush_to_staging(tc.task_name, generated)
            deleted_files: list[str] = []
            updated: dict[str, str] = {}

            response = (
                "[DELETE: src/obsolete.py]\n"
                "[DELETE: tests/test_service.py]\n"
                "[DELETE: src/service.py]\n"
                "```python\n"
                "class Duplicate:\n"
                "    pass\n"
                "```\n"
            )
            applied = orch.pipeline.coding_stage.apply_deletions_from_response(
                response_text=response,
                updated_files=updated,
                generated_files=generated,
                repo_files_content={},
                task_context=tc,
                deleted_files=deleted_files,
                exclude_test_files=True,
            )
            self.assertEqual(applied, ["src/obsolete.py"])
            self.assertEqual(deleted_files, ["src/obsolete.py"])
            self.assertNotIn("src/obsolete.py", generated)
            # Test file MUST remain protected when exclude_test_files=True
            self.assertIn("tests/test_service.py", generated)
            # Inline duplicate class removed from src/service.py
            self.assertIn("src/service.py", updated)
            self.assertIn("class Service:", updated["src/service.py"])
            self.assertNotIn("class Duplicate:", updated["src/service.py"])


class TestMavenGradleParsingAndSandboxDeletions(unittest.TestCase):
    def test_surefire_and_gradle_counts_and_compile_errors(self):
        surefire_out = (
            "[INFO] Tests run: 4, Failures: 0, Errors: 0, Skipped: 0 - in OrderBookTest\n"
            "[INFO] Results:\n"
            "[INFO] Tests run: 18, Failures: 1, Errors: 0, Skipped: 2\n"
        )
        self.assertEqual(_parse_test_counts(surefire_out), (18, 1, 0, 2))

        gradle_out = "> Task :test\n12 tests completed, 1 failed, 1 skipped\n"
        self.assertEqual(_parse_test_counts(gradle_out), (12, 1, 0, 1))

        compile_err = (
            "[ERROR] COMPILATION ERROR :\n"
            "[INFO] 3 errors\n"
            "[ERROR] Failed to execute goal org.apache.maven.plugins:maven-compiler-plugin:3.11.0:compile\n"
        )
        self.assertTrue(_is_jvm_compile_failure(compile_err))
        # Must NOT misparse "[INFO] 3 errors" as pytest test count
        self.assertEqual(_parse_test_counts(compile_err), (0, 0, 0, 0))

        noisy_maven = (
            "[INFO] Running com.engine.OrderBookTest\n"
            "[ERROR] Java heap space\n"
            + "\n".join(
                f"[ERROR] \tat org.apache.maven.lifecycle.internal.MojoExecutor.execute(MojoExecutor.java:{i})"
                for i in range(60)
            )
        )
        concise = extract_concise_failure_output(noisy_maven, "", max_chars=400)
        self.assertIn("Java heap space", concise)
        self.assertNotIn("MojoExecutor", concise)

    def test_parse_junit_xml_reports_for_maven_and_gradle(self):
        with tempfile.TemporaryDirectory(prefix="maca-junit-xml-") as tmpdir:
            root = Path(tmpdir)
            gradle_dir = root / "build" / "test-results" / "test"
            gradle_dir.mkdir(parents=True)
            (gradle_dir / "TEST-AppTest.xml").write_text(
                '<?xml version="1.0"?><testsuite name="AppTest" tests="7" skipped="1" failures="0" errors="0"></testsuite>',
                encoding="utf-8",
            )
            self.assertEqual(_parse_junit_xml_reports(root), (7, 0, 0, 1))

    def test_isolated_sandbox_honors_deleted_files(self):
        with tempfile.TemporaryDirectory(prefix="maca-del-sbx-") as tmpdir:
            repo = Path(tmpdir)
            (repo / "broken_old.py").write_text("def broken(:\n", encoding="utf-8")
            files = {
                "app.py": "def ok():\n    return 42\n",
                "test_app.py": (
                    "import unittest\nfrom app import ok\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_ok(self): self.assertEqual(ok(), 42)\n"
                ),
            }
            res = run_build_and_tests(
                tmpdir, files, require_tests_run=True, deleted_files=["broken_old.py"]
            )
            self.assertTrue(res.passed, res.summary + "\n" + res.stderr)
            # Original workspace file stays untouched until atomic promotion
            self.assertTrue((repo / "broken_old.py").exists())


class TestCodeCompletionVerifierBuildGate(unittest.TestCase):
    def setUp(self):
        self.old_mock = config.MOCK_GEMMA_FALLBACK
        config.MOCK_GEMMA_FALLBACK = False

    def tearDown(self):
        config.MOCK_GEMMA_FALLBACK = self.old_mock

    def test_verifier_rejects_uncompilable_code_before_llm(self):
        with tempfile.TemporaryDirectory(prefix="maca-ver-compile-") as tmpdir:
            client = mock.MagicMock()
            client.api_key = "test"
            verifier = CodeCompletionVerifierAgent(client, repo_path=tmpdir)
            is_done, feedback = verifier.validate(
                "Create app.py",
                "# Spec",
                {"app.py": "def broken(:\n    pass\n"},
            )
            self.assertFalse(is_done)
            self.assertIn("Compilation/Build FAILED", feedback)
            client.generate.assert_not_called()

    def test_verifier_rejects_failing_coder_unit_tests_before_llm(self):
        with tempfile.TemporaryDirectory(prefix="maca-ver-tests-") as tmpdir:
            client = mock.MagicMock()
            client.api_key = "test"
            verifier = CodeCompletionVerifierAgent(client, repo_path=tmpdir)
            files = {
                "calc.py": "def add(a, b): return a - b\n",
                "test_calc.py": (
                    "import unittest\nfrom calc import add\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_add(self): self.assertEqual(add(2, 3), 5)\n"
                ),
            }
            is_done, feedback = verifier.validate("Create calc.py", "# Spec", files)
            self.assertFalse(is_done)
            self.assertIn("Automated unit tests FAILED", feedback)
            client.generate.assert_not_called()

    def test_verifier_passes_when_code_compiles_tests_pass_and_llm_confirms(self):
        with tempfile.TemporaryDirectory(prefix="maca-ver-pass-") as tmpdir:
            client = mock.MagicMock()
            client.api_key = "test"
            client.generate.return_value = "YES - all steps complete."
            verifier = CodeCompletionVerifierAgent(client, repo_path=tmpdir)
            files = {
                "calc.py": "def add(a, b): return a + b\n",
                "test_calc.py": (
                    "import unittest\nfrom calc import add\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_add(self): self.assertEqual(add(2, 3), 5)\n"
                ),
            }
            is_done, feedback = verifier.validate("Create calc.py", "# Spec", files)
            self.assertTrue(is_done, feedback)
            client.generate.assert_called_once()


class TestQAScopeAuditAndRetryResearch(unittest.TestCase):
    def test_java_test_path_and_module_filtering(self):
        self.assertEqual(
            QAEngineerAgent._suggested_test_path(
                "src/main/java/com/example/tracker/service/BudgetService.java"
            ),
            "src/test/java/com/example/tracker/service/BudgetServiceTest.java",
        )
        selected = QAEngineerAgent._select_testable_modules(
            {
                "src/main/java/com/example/tracker/dto/BudgetRequest.java": "public record BudgetRequest(String name) {}\n",
                "src/main/java/com/example/tracker/repository/BudgetRepository.java": "public interface BudgetRepository {}\n",
                "src/main/java/com/example/tracker/service/BudgetService.java": "public class BudgetService {\n    public void save() {}\n}\n",
                "src/main/java/com/example/tracker/controller/BudgetController.java": "public class BudgetController {\n    public void list() {}\n}\n",
            }
        )
        self.assertEqual(
            selected,
            [
                "src/main/java/com/example/tracker/controller/BudgetController.java",
                "src/main/java/com/example/tracker/service/BudgetService.java",
            ],
        )

    def test_qa_scope_audit_returns_complete_without_rewriting(self):
        with tempfile.TemporaryDirectory(prefix="maca-qa-scope-") as tmpdir:
            client = mock.MagicMock()
            client.generate.return_value = "SCOPE_COMPLETE"
            qa = QAEngineerAgent(client, repo_path=tmpdir)
            added, rev, raw = qa.audit_test_coverage(
                "Build calc",
                "## Automated Testing Specification\nTest add()",
                {"calc.py": "def add(a, b): return a + b\n"},
                {"tests/test_calc.py": "import unittest\n"},
            )
            self.assertEqual(added, {})
            self.assertIsNone(rev)
            self.assertEqual(raw, "SCOPE_COMPLETE")

    def test_option1_error_driven_research_triggers_on_retry_attempt_2(self):
        with tempfile.TemporaryDirectory(prefix="maca-retry-res-") as tmpdir:
            client = mock.MagicMock()
            client.generate.return_value = "[FILE: app.py]\n```python\nx = 1\n```\n"
            coder = SimpleCoderAgent("SimpleCoder", client, repo_path=tmpdir)

            with mock.patch.object(coder, "consult_researcher", return_value=None) as mock_res:
                # Attempt 1 nudge: fast path (no research)
                coder.run(
                    "Build app",
                    plan="# Plan",
                    nudge="Fix error in app.py",
                    skip_research=False,
                    attempt=1,
                )
                mock_res.assert_not_called()

                # Attempt 2 nudge: Option 1 triggers error-driven Researcher lookup
                coder.run(
                    "Build app",
                    plan="# Plan",
                    nudge="COMPILATION ERROR: cannot infer type arguments",
                    skip_research=False,
                    attempt=2,
                )
                mock_res.assert_called_once()
                self.assertEqual(mock_res.call_args.kwargs["stage"], "coding_fix_retry")

            qa_client = mock.MagicMock()
            qa_client.generate.return_value = (
                '{"target": "CODER", "root_cause": "x", "fix_instructions": "y"}'
            )
            qa = QAEngineerAgent(qa_client, repo_path=tmpdir)
            fail_res = BuildTestResult(
                compiled=True,
                built=True,
                tests_passed=False,
                exit_code=1,
                tests_run=1,
                failures=1,
                stderr="AssertionError: expected 5",
                summary="Tests failed",
            )
            with mock.patch.object(qa, "consult_researcher", return_value=None) as mock_qa_res:
                qa.diagnose_failure("Build app", "# Spec", {"app.py": "x=1"}, fail_res, attempt=1)
                mock_qa_res.assert_not_called()
                qa.diagnose_failure("Build app", "# Spec", {"app.py": "x=1"}, fail_res, attempt=2)
                mock_qa_res.assert_called_once()
                self.assertEqual(mock_qa_res.call_args.kwargs["stage"], "qa_diagnose_retry")

    def test_maven_test_command_includes_it_classes_when_present(self):
        from maca.test_runner import resolve_test_command

        with tempfile.TemporaryDirectory(prefix="maca-mvn-it-") as tmpdir:
            root = Path(tmpdir)
            (root / "pom.xml").write_text("<project/>", encoding="utf-8")
            with mock.patch("shutil.which", return_value="/usr/bin/mvn"):
                plain = resolve_test_command(root)
                self.assertEqual(plain, ["mvn", "test"])

                it_file = root / "src" / "test" / "java" / "com" / "ex" / "ApiIT.java"
                it_file.parent.mkdir(parents=True, exist_ok=True)
                it_file.write_text("class ApiIT {}", encoding="utf-8")
                with_it = resolve_test_command(root)
                self.assertEqual(
                    with_it,
                    ["mvn", "test", "-Dtest=*Test,*Tests,*IT,*ITCase", "-DfailIfNoTests=false"],
                )

    def test_detects_stripped_junit_test_annotations_and_preserves_sql_root_cause(self):
        from maca.test_runner import extract_concise_failure_output, find_unannotated_test_files

        stripped = find_unannotated_test_files(
            {
                "src/test/java/com/ex/BudgetControllerIT.java": (
                    "@SpringBootTest\nclass BudgetControllerIT {\n"
                    '    @DisplayName("creates budget")\n    void createBudget() {}\n}\n'
                ),
                "src/test/java/com/ex/BudgetServiceTest.java": (
                    "class BudgetServiceTest {\n    @Test\n    void saves() {}\n}\n"
                ),
            }
        )
        self.assertEqual(stripped, ["src/test/java/com/ex/BudgetControllerIT.java"])

        verbose_stdout = (
            'Body = {"error":"Internal Server Error","message":"Syntax error in SQL statement b1_0.[*]limit"}\n'
            + ("noise line\n" * 400)
            + "[ERROR] BudgetControllerIT.createBudget:35 Status expected:<201> but was:<500>\n"
        )
        concise = extract_concise_failure_output(verbose_stdout, "", max_chars=800)
        self.assertIn("Syntax error in SQL statement", concise)
        self.assertIn("Status expected:<201> but was:<500>", concise)

    def test_extracts_junit_xml_failures_and_preserves_them_over_verbose_stdout(self):
        with tempfile.TemporaryDirectory(prefix="maca-junit-xml-") as tmpdir:
            root = Path(tmpdir)
            xml_dir = root / "build" / "test-results" / "test"
            xml_dir.mkdir(parents=True, exist_ok=True)
            (xml_dir / "TEST-com.example.tracker.model.ModelTests.xml").write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<testsuite name="com.example.tracker.model.ModelTests" tests="2" failures="1" errors="0">\n'
                '  <testcase name="relationship test" classname="com.example.tracker.model.ModelTests" time="0.01">\n'
                '    <failure message="org.opentest4j.AssertionFailedError: expected: &lt;Description 1&gt; but was: &lt;Task 1&gt;" '
                'type="org.opentest4j.AssertionFailedError">org.opentest4j.AssertionFailedError: expected: &lt;Description 1&gt; but was: &lt;Task 1&gt;\n'
                "\tat app//org.junit.jupiter.api.Assertions.assertEquals(Assertions.java:1145)\n"
                "\tat app//com.example.tracker.model.ModelTests.testRel(ModelTests.java:29)\n"
                "\tat java.base@21.0.9/java.lang.reflect.Method.invoke(Method.java:580)\n"
                "</failure>\n"
                "  </testcase>\n"
                '  <testcase name="passing test" classname="com.example.tracker.model.ModelTests" time="0.0"/>\n'
                "</testsuite>\n",
                encoding="utf-8",
            )
            xml_block = _extract_junit_xml_failures(root)
            self.assertIn("[JUnit XML Failure Details]", xml_block)
            self.assertIn("ModelTests > relationship test:", xml_block)
            self.assertIn("expected: <Description 1> but was: <Task 1>", xml_block)
            self.assertIn("ModelTests.java:29", xml_block)
            self.assertNotIn("org.junit.jupiter.api.Assertions", xml_block)
            self.assertNotIn("passing test", xml_block)

            noisy_stdout = (
                "Hibernate: select t1_0.id from tasks t1_0\n" * 400
            ) + "30 tests completed, 1 failed\n"
            concise = extract_concise_failure_output(noisy_stdout, xml_block, max_chars=900)
            self.assertIn("expected: <Description 1> but was: <Task 1>", concise)
            self.assertIn("ModelTests.java:29", concise)

            res = BuildTestResult(
                compiled=True,
                built=True,
                tests_passed=False,
                exit_code=1,
                tests_run=2,
                failures=1,
                stderr=f"{xml_block}\n\n" + ("trailing stderr noise\n" * 250),
                summary="Tests failed",
            )
            md = res.to_markdown(attempt=1)
            self.assertIn("expected: <Description 1> but was: <Task 1>", md)

    def test_gradle_9_junit_platform_hint_and_scaffolding_requirement(self):
        gradle_err = (
            "> Task :test FAILED\n"
            "Could not start Gradle Test Executor 1: Failed to load JUnit Platform.\n"
        )
        concise = extract_concise_failure_output("", gradle_err, max_chars=1200)
        self.assertIn("junit-platform-launcher", concise)

        req = get_build_system_requirements(build_tool="Gradle", language="Java")
        joined_reqs = "\n".join(req.get("requirements", []))
        self.assertIn("junit-platform-launcher", joined_reqs)

    def test_flush_to_staging_prune_stale_prevents_promoting_old_run_files(self):
        with tempfile.TemporaryDirectory(prefix="maca-prune-staging-") as tmpdir:
            wm = WorkspaceManager(tmpdir)
            wm.flush_to_staging(
                "task-api",
                {
                    "src/main/java/TrackerApplication.java": "class TrackerApplication {}\n",
                    "src/main/java/App.java": "class App {}\n",
                },
            )
            # Full-snapshot flush with only App.java must prune stale TrackerApplication.java
            wm.flush_to_staging(
                "task-api",
                {"src/main/java/App.java": "class App { int v = 2; }\n"},
                prune_stale=True,
            )
            self.assertEqual(wm.list_staging_files("task-api"), ["src/main/java/App.java"])
            wm.promote_staging_files("task-api")
            self.assertTrue((Path(tmpdir) / "src/main/java/App.java").is_file())
            self.assertFalse((Path(tmpdir) / "src/main/java/TrackerApplication.java").exists())

    def test_verifier_prompt_includes_passed_build_summary_and_summary_caveat(self):
        with tempfile.TemporaryDirectory(prefix="maca-ver-summary-") as tmpdir:
            client = mock.MagicMock()
            client.api_key = "test"
            client.generate.return_value = "YES"
            verifier = CodeCompletionVerifierAgent(client, repo_path=tmpdir)
            files = {
                "calc.py": "def add(a, b): return a + b\n" + ("# padding\n" * 1500),
                "test_calc.py": (
                    "import unittest\nfrom calc import add\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_add(self): self.assertEqual(add(2, 3), 5)\n"
                ),
            }
            is_done, _ = verifier.validate("Create calc.py", "# Spec", files)
            self.assertTrue(is_done)
            prompt_sent = client.generate.call_args.args[0]
            sys_sent = (
                client.generate.call_args.args[1]
                if len(client.generate.call_args.args) > 1
                else client.generate.call_args.kwargs.get("system_instruction", "")
            )
            self.assertIn("Automated Compile/Build/Test Gate Result: PASSED", prompt_sent)
            self.assertIn(
                "method bodies, annotations, and record fields are intentionally omitted",
                prompt_sent,
            )
            self.assertIn("NEVER claim a summarized file is empty or stubbed", sys_sent)

    def test_qa_diagnoses_test_import_error_deterministically_with_exact_python_hints(self):
        with tempfile.TemporaryDirectory(prefix="maca-qa-imp-") as tmpdir:
            qa_client = mock.MagicMock()
            qa = QAEngineerAgent(qa_client, repo_path=tmpdir)
            fail_res = BuildTestResult(
                compiled=True,
                built=True,
                tests_passed=False,
                exit_code=1,
                tests_run=1,
                errors=1,
                stderr=(
                    "ERROR: test_greet (unittest.loader._FailedTest.test_greet)\n"
                    'File "tests/test_greet.py", line 2, in <module>\n'
                    "  from src.greet import greet\n"
                    "ModuleNotFoundError: No module named 'src'\n"
                ),
                summary="Tests failed (exit=1, run=1, failures=0, errors=1).",
            )
            diag = qa.diagnose_failure(
                "Create greet.py",
                "# Spec",
                {
                    "greet.py": "def greet(name): return f'Hello, {name}!'\n",
                    "tests/test_greet.py": "from src.greet import greet\n",
                },
                fail_res,
                attempt=1,
            )
            self.assertEqual(diag["target"], "QA")
            self.assertIn("from greet import", diag["fix_instructions"])
            qa_client.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
