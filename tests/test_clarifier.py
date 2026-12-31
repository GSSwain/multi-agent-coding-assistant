import unittest
from unittest.mock import MagicMock

from swainiti.agents.clarifier import ClarifierAgent
from swainiti.clarifier import FrameworkBootstrapClarifier

_SAMPLE_SPRING_RESEARCH = {
    "versions": {
        "spring-boot": {"version": "3.5.0", "release_date": "2025-05-22"},
        "java": {"version": "25", "lts_version": "25", "release_date": "2025-09-16"},
        "gradle": {"version": "8.14", "release_date": "2025-04-25"},
        "maven": {"version": "3.9.9", "release_date": "2024-08-18"},
    },
    "recommended_defaults": {
        "java": {"supported_versions": ["25", "21", "17"]},
    },
}


class TestFrameworkBootstrapClarifier(unittest.TestCase):
    def test_detect_framework(self):
        self.assertEqual(
            FrameworkBootstrapClarifier.detect_framework("Creating a hello world spring boot app"),
            "spring_boot",
        )
        self.assertEqual(
            FrameworkBootstrapClarifier.detect_framework(
                "Build a Spring microservice with REST API"
            ),
            "spring_boot",
        )
        self.assertEqual(
            FrameworkBootstrapClarifier.detect_framework("Configure a Spring MVC web application"),
            "spring_framework",
        )
        self.assertEqual(
            FrameworkBootstrapClarifier.detect_framework("Setup a Spring Framework XML project"),
            "spring_framework",
        )
        self.assertEqual(
            FrameworkBootstrapClarifier.detect_framework(
                "Initialize a new Next.js web application"
            ),
            "nextjs",
        )
        self.assertEqual(
            FrameworkBootstrapClarifier.detect_framework("Bootstrap a create-react-app project"),
            "react",
        )
        self.assertEqual(
            FrameworkBootstrapClarifier.detect_framework("Build a modern React app"),
            "react",
        )
        self.assertIsNone(
            FrameworkBootstrapClarifier.detect_framework("Fix a bug in database queries")
        )
        # Code-level artifacts (class, endpoint, route, script) must NOT trigger project bootstrap
        self.assertIsNone(
            FrameworkBootstrapClarifier.detect_framework(
                "Create a new Spring Boot controller class"
            )
        )
        self.assertIsNone(
            FrameworkBootstrapClarifier.detect_framework(
                "Create a new Next.js API route for /users"
            )
        )
        self.assertIsNone(
            FrameworkBootstrapClarifier.detect_framework("Create a new class UserService")
        )
        self.assertIsNone(
            FrameworkBootstrapClarifier.detect_framework("Create a new script to migrate data")
        )

    def test_clarify_non_framework_task_returns_none(self):
        result = FrameworkBootstrapClarifier.clarify(
            "Write a simple sorting algorithm in Python", interactive=False
        )
        self.assertIsNone(result)

    def test_clarify_spring_boot_non_interactive_uses_dynamic_non_hardcoded_defaults(self):
        # Without researched knowledge: uses dynamic non-hardcoded placeholders + wrapper info
        offline_result = FrameworkBootstrapClarifier.clarify(
            "Creating a hello world spring boot app", interactive=False
        )
        self.assertIsNotNone(offline_result)
        assert offline_result is not None
        self.assertEqual(offline_result["framework"], "Spring Boot")
        self.assertEqual(offline_result["build_tool"], "Maven")
        self.assertEqual(offline_result["java_version"], "latest LTS")
        self.assertEqual(offline_result["spring_boot_version"], "latest")
        self.assertEqual(offline_result["language"], "Java")
        self.assertEqual(offline_result["build_wrapper"], "mvnw / mvnw.cmd")

        # With researched knowledge: adopts researched latest/LTS versions dynamically
        researched_result = FrameworkBootstrapClarifier.clarify(
            "Creating a hello world spring boot app",
            interactive=False,
            researched_knowledge=_SAMPLE_SPRING_RESEARCH,
        )
        self.assertIsNotNone(researched_result)
        assert researched_result is not None
        self.assertEqual(researched_result["java_version"], "25")
        self.assertEqual(researched_result["spring_boot_version"], "3.5.0")
        self.assertEqual(researched_result["maven_version"], "3.9.9")

    def test_clarify_spring_boot_respects_explicit_prompt_parameters(self):
        result = FrameworkBootstrapClarifier.clarify(
            "Create a Spring Boot app with Gradle and Java 17 using Kotlin",
            interactive=False,
            researched_knowledge=_SAMPLE_SPRING_RESEARCH,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["build_tool"], "Gradle (Kotlin DSL)")
        self.assertEqual(result["build_wrapper"], "gradlew / gradlew.bat")
        self.assertEqual(result["gradle_version"], "8.14")
        self.assertEqual(result["java_version"], "17")
        self.assertEqual(result["language"], "Kotlin")
        self.assertEqual(result["spring_boot_version"], "3.5.0")

    def test_clarify_spring_boot_respects_major_only_version_in_prompt(self):
        """Regression test: 'Spring Boot 3' must stay on 3.x even when latest researched is 4.2.1."""
        research_v4_only = {
            "versions": {"java": {"lts_version": "21"}, "spring-boot": {"version": "4.2.1"}},
            "recommended_defaults": {
                "spring-boot": {"supported_versions": ["4.2.1", "4.2.0", "4.1.4"]},
            },
        }
        res_fallback = FrameworkBootstrapClarifier.clarify(
            "Build a Java 21 Spring Boot 3 Gradle REST API",
            interactive=False,
            researched_knowledge=research_v4_only,
        )
        assert res_fallback is not None
        self.assertEqual(res_fallback["spring_boot_version"], "3.x")
        self.assertEqual(res_fallback["java_version"], "21")

        research_with_v3 = {
            "versions": {"java": {"lts_version": "21"}, "spring-boot": {"version": "4.2.1"}},
            "recommended_defaults": {
                "spring-boot": {"supported_versions": ["4.2.1", "3.5.7", "3.4.11"]},
            },
        }
        res_matched = FrameworkBootstrapClarifier.clarify(
            "Build a Java 21 Spring Boot 3 Gradle REST API",
            interactive=False,
            researched_knowledge=research_with_v3,
        )
        assert res_matched is not None
        self.assertEqual(res_matched["spring_boot_version"], "3.5.7")

    def test_clarify_spring_boot_interactive_user_choices(self):
        # User chooses: Gradle (2), Java 21 (2nd supported version), explicit Spring Boot 3.4.2, Kotlin (2)
        mock_prompt = MagicMock(side_effect=["2", "2", "3.4.2", "2"])

        result = FrameworkBootstrapClarifier.clarify(
            "Creating a hello world spring boot app",
            prompt_ask_fn=mock_prompt,
            interactive=True,
            researched_knowledge=_SAMPLE_SPRING_RESEARCH,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["build_tool"], "Gradle (Kotlin DSL)")
        self.assertEqual(result["build_wrapper"], "gradlew / gradlew.bat")
        self.assertEqual(result["java_version"], "21")
        self.assertEqual(result["spring_boot_version"], "3.4.2")
        self.assertEqual(result["language"], "Kotlin")
        self.assertEqual(mock_prompt.call_count, 4)

    def test_clarify_spring_boot_interactive_enter_accepts_researched_defaults(self):
        mock_prompt = MagicMock(side_effect=["", "", "", ""])

        result = FrameworkBootstrapClarifier.clarify(
            "Creating a hello world spring boot app",
            prompt_ask_fn=mock_prompt,
            interactive=True,
            researched_knowledge=_SAMPLE_SPRING_RESEARCH,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["build_tool"], "Maven")
        self.assertEqual(result["java_version"], "25")
        self.assertEqual(result["spring_boot_version"], "3.5.0")
        self.assertEqual(result["language"], "Java")

    def test_clarify_nextjs_interactive(self):
        mock_prompt = MagicMock(side_effect=["", "2"])

        result = FrameworkBootstrapClarifier.clarify(
            "Create a Next.js portal",
            prompt_ask_fn=mock_prompt,
            interactive=True,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["framework"], "Next.js")
        self.assertEqual(result["language"], "TypeScript")
        self.assertEqual(result["router"], "Pages Router")

    def test_clarify_react_defaults_and_interactive(self):
        res_default = FrameworkBootstrapClarifier.clarify(
            "Build a React app",
            interactive=False,
        )
        self.assertIsNotNone(res_default)
        assert res_default is not None
        self.assertEqual(res_default["framework"], "React")
        self.assertEqual(res_default["bundler"], "Vite")
        self.assertEqual(res_default["language"], "TypeScript")

        res_cra = FrameworkBootstrapClarifier.clarify(
            "Bootstrap a create-react-app project with javascript",
            interactive=False,
        )
        self.assertIsNotNone(res_cra)
        assert res_cra is not None
        self.assertEqual(res_cra["bundler"], "Create React App (CRA)")
        self.assertEqual(res_cra["language"], "JavaScript")

    def test_clarify_spring_framework_classic(self):
        res = FrameworkBootstrapClarifier.clarify(
            "Configure a Spring MVC web application",
            interactive=False,
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res["framework"], "Spring Framework (Classic)")
        self.assertEqual(res["packaging"], "WAR (Servlet Container deployment)")
        self.assertEqual(res["configuration"], "Java Config (@Configuration)")
        self.assertEqual(res["build_tool"], "Maven")
        self.assertEqual(res["build_wrapper"], "mvnw / mvnw.cmd")

        res_xml = FrameworkBootstrapClarifier.clarify(
            "Configure a Spring Framework project with XML and Gradle",
            interactive=False,
        )
        self.assertIsNotNone(res_xml)
        assert res_xml is not None
        self.assertEqual(res_xml["configuration"], "XML (applicationContext.xml)")
        self.assertEqual(res_xml["build_tool"], "Gradle")
        self.assertEqual(res_xml["build_wrapper"], "gradlew / gradlew.bat")


class TestClarifierAgent(unittest.TestCase):
    def test_clarifier_agent_non_bootstrap(self):
        mock_client = MagicMock()
        mock_client.generate.return_value = (
            '{"is_bootstrap": false, "framework": null, "questions": []}'
        )
        agent = ClarifierAgent(mock_client)
        result = agent.clarify(
            "Fix a typo in documentation", interactive=False, researched_knowledge={}
        )
        self.assertIsNone(result)

    def test_clarifier_agent_dynamic_framework(self):
        mock_client = MagicMock()
        mock_client.generate.return_value = """{
            "is_bootstrap": true,
            "framework": "FastAPI",
            "resolved_params": {"python_version": "3.13"},
            "questions": [
                {
                    "key": "package_manager",
                    "question": "Package Manager",
                    "choices": ["1: uv (Recommended)", "2: Poetry"],
                    "default": "uv"
                }
            ]
        }"""
        agent = ClarifierAgent(mock_client)
        result = agent.clarify(
            "Build a high performance FastAPI microservice",
            interactive=False,
            researched_knowledge={},
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["framework"], "FastAPI")
        self.assertEqual(result["python_version"], "3.13")
        self.assertEqual(result["package_manager"], "uv")

    def test_clarifier_agent_fallback_on_invalid_json_uses_researched_knowledge(self):
        mock_client = MagicMock()
        mock_client.generate.return_value = "Sorry, I am just a language model and not JSON."
        agent = ClarifierAgent(mock_client)
        result = agent.clarify(
            "Creating a hello world spring boot app",
            interactive=False,
            researched_knowledge=_SAMPLE_SPRING_RESEARCH,
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["framework"], "Spring Boot")
        self.assertEqual(result["build_tool"], "Maven")
        self.assertEqual(result["java_version"], "25")
        self.assertEqual(result["spring_boot_version"], "3.5.0")

    def test_clarifier_agent_interactive_user_choice(self):
        mock_client = MagicMock()
        mock_client.generate.return_value = """{
            "is_bootstrap": true,
            "framework": "Django",
            "resolved_params": {},
            "questions": [
                {
                    "key": "database",
                    "question": "Database Engine",
                    "choices": ["1: PostgreSQL (Recommended)", "2: SQLite"],
                    "default": "PostgreSQL"
                }
            ]
        }"""
        agent = ClarifierAgent(mock_client)
        prompt_mock = MagicMock(return_value="2")
        result = agent.clarify(
            "Create a new Django site",
            prompt_ask_fn=prompt_mock,
            interactive=True,
            researched_knowledge={},
        )
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["framework"], "Django")
        self.assertEqual(result["database"], "SQLite")


class TestFunctionalRequirementsClarifier(unittest.TestCase):
    def test_brownfield_ambiguity_interactive_caps_questions_and_captures_contracts(self):
        mock_client = MagicMock()
        mock_client.generate.return_value = """{
            "ambiguous": true,
            "questions": [
                {
                    "key": "rounding_policy",
                    "question": "Preserve 2-decimal rounding for invoice discounts?",
                    "choices": ["round(..., 2) (Recommended)", "Unrounded float"],
                    "default": "round(..., 2)"
                },
                {
                    "key": "threshold_bound",
                    "question": "Is the $100 discount threshold inclusive?",
                    "choices": ["Inclusive >= 100 (Recommended)", "Exclusive > 100"],
                    "default": "Inclusive >= 100"
                },
                {
                    "key": "invalid_input",
                    "question": "How should non-numeric amounts be handled?",
                    "choices": ["Raise ValueError (Recommended)", "Return 0.0"],
                    "default": "Raise ValueError"
                },
                {
                    "key": "extra_ignored_question",
                    "question": "Should this fourth question be dropped?",
                    "choices": ["Yes", "No"],
                    "default": "Yes"
                }
            ],
            "assumptions": ["Discounts cannot make total negative."],
            "preserved_contracts": ["calculate_total(items) -> float rounded to 2 decimals"]
        }"""
        answers = iter(["1", "Exclusive > 100", ""])
        prompts_seen = []

        def fake_ask(label, **_kw):
            prompts_seen.append(label)
            return next(answers)

        agent = ClarifierAgent(mock_client)
        result = agent.clarify_requirements(
            "Add bulk discount to invoice calculation",
            prompt_ask_fn=fake_ask,
            interactive=True,
            existing_tech_context={"is_greenfield": False, "language": "Python"},
            brownfield_localization={"target_files": ["billing/invoice.py"]},
            code_excerpts="def calculate_total(items): return round(sum(items), 2)",
        )

        self.assertEqual(len(prompts_seen), 3)
        self.assertEqual(result["mode"], "brownfield")
        self.assertTrue(result["ambiguous"])
        resolved = result["resolved_requirements"]
        self.assertEqual(len(resolved), 3)
        self.assertEqual(resolved[0]["key"], "rounding_policy")
        self.assertEqual(resolved[0]["decision"], "round(..., 2)")
        self.assertEqual(resolved[0]["source"], "user")
        self.assertEqual(resolved[1]["decision"], "Exclusive > 100")
        self.assertEqual(resolved[1]["source"], "user")
        self.assertEqual(resolved[2]["decision"], "Raise ValueError")
        self.assertEqual(resolved[2]["source"], "default")
        self.assertEqual(result["assumptions"], ["Discounts cannot make total negative."])
        self.assertEqual(
            result["preserved_contracts"],
            ["calculate_total(items) -> float rounded to 2 decimals"],
        )

    def test_auto_skip_on_unambiguous_prompts_brownfield_and_greenfield(self):
        prompt_mock = MagicMock(side_effect=AssertionError("Should not prompt"))
        mock_client = MagicMock()

        # Fully empty unambiguous greenfield response -> {}
        mock_client.generate.return_value = (
            '{"ambiguous": false, "questions": [], "assumptions": [], "preserved_contracts": []}'
        )
        agent = ClarifierAgent(mock_client)
        self.assertEqual(
            agent.clarify_requirements(
                "Rename variable foo to bar",
                prompt_ask_fn=prompt_mock,
                interactive=True,
            ),
            {},
        )
        prompt_mock.assert_not_called()

        # Unambiguous brownfield with preserved contract -> returned without prompting
        mock_client.generate.return_value = """{
            "ambiguous": false,
            "questions": [],
            "assumptions": ["Keep existing CLI exit codes."],
            "preserved_contracts": ["run(argv) -> int"]
        }"""
        res = agent.clarify_requirements(
            "Add --verbose flag",
            prompt_ask_fn=prompt_mock,
            interactive=True,
            existing_tech_context={"is_greenfield": False, "language": "Python"},
        )
        prompt_mock.assert_not_called()
        self.assertFalse(res["ambiguous"])
        self.assertEqual(res["resolved_requirements"], [])
        self.assertEqual(res["preserved_contracts"], ["run(argv) -> int"])

    def test_headless_defaults_persist_in_task_context_and_propagate_to_roles(self):
        import tempfile

        from swainiti.context import TaskContext
        from swainiti.stages.common import (
            build_verify_task_description,
            format_bootstrap_task_description,
        )
        from swainiti.todo import read_todo_file, write_todo_file

        with tempfile.TemporaryDirectory() as tmpdir:
            task_name = "invoice-discount"
            write_todo_file(
                tmpdir,
                task_name,
                "clarifier",
                f"# Todo Progress for task: {task_name} (clarifier)\n- [x] Existing bootstrap note\n",
            )
            mock_client = MagicMock()
            mock_client.generate.return_value = """{
                "ambiguous": true,
                "questions": [
                    {
                        "key": "precision",
                        "question": "Decimal precision?",
                        "choices": ["2 decimals (Recommended)", "4 decimals"],
                        "default": "2 decimals"
                    }
                ],
                "assumptions": ["Negative amounts rejected."],
                "preserved_contracts": ["invoice_total() -> Decimal"]
            }"""
            agent = ClarifierAgent(mock_client, repo_path=tmpdir)
            prompt_mock = MagicMock(side_effect=AssertionError("Must not prompt headless"))
            res = agent.clarify_requirements(
                "Add discount calculation",
                prompt_ask_fn=prompt_mock,
                interactive=False,
                task_name=task_name,
                existing_tech_context={"is_greenfield": False, "language": "Python"},
            )
            prompt_mock.assert_not_called()
            self.assertEqual(res["resolved_requirements"][0]["source"], "default")
            self.assertEqual(res["resolved_requirements"][0]["decision"], "2 decimals")

            todo_text = read_todo_file(tmpdir, task_name, "clarifier")
            assert todo_text is not None
            self.assertIn("Existing bootstrap note", todo_text)
            self.assertIn("precision: 2 decimals (default)", todo_text)
            self.assertIn("Preserve contract: invoice_total() -> Decimal", todo_text)

            tc = TaskContext(
                task="Add discount calculation",
                task_name=task_name,
                repo_path=tmpdir,
                clarified_requirements=res,
            )
            reloaded = TaskContext.from_dict(tc.to_dict())
            self.assertEqual(reloaded.clarified_requirements, res)
            self.assertIn("Clarified Requirements:", reloaded.format_summary())

            for role in ("plan", "spec", "code", "tests", "verify"):
                formatted = format_bootstrap_task_description(
                    reloaded.task,
                    reloaded.bootstrap_config,
                    task_context=reloaded,
                    role=role,
                )
                self.assertIn("[Clarified Functional Requirements & Contracts]:", formatted)
                self.assertIn("2 decimals [default assumption]", formatted)
                self.assertIn("invoice_total() -> Decimal", formatted)

            verify_prompt = build_verify_task_description(reloaded, reloaded.task)
            self.assertIn("[Clarified Functional Requirements & Contracts]:", verify_prompt)

    def test_invalid_json_returns_empty_dict(self):
        mock_client = MagicMock()
        mock_client.generate.return_value = "Not valid JSON"
        agent = ClarifierAgent(mock_client)
        self.assertEqual(
            agent.clarify_requirements("Update helper", interactive=False),
            {},
        )

    def test_planning_stage_passes_brownfield_excerpts_and_stores_requirements(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        from swainiti.context import TaskContext
        from swainiti.stages.planning import PlanningStage
        from swainiti.workspace import WorkspaceManager

        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "billing.py").write_text(
                "def calculate_total(items):\n    return round(sum(items), 2)\n",
                encoding="utf-8",
            )
            orch = MagicMock()
            orch.repo_path = tmpdir
            orch.allowed_directory = "."
            orch.workspace = WorkspaceManager(tmpdir)
            client = MagicMock()
            client.generate.return_value = """{
                "ambiguous": false,
                "questions": [],
                "assumptions": ["Keep 2-decimal rounding."],
                "preserved_contracts": ["calculate_total(items) -> float"]
            }"""
            ctx = TaskContext(
                task="Add discount",
                task_name="add-discount",
                repo_path=tmpdir,
                tech_context={"is_greenfield": False, "language": "Python"},
                brownfield_localization={"target_files": ["billing.py"]},
            )
            stage = PlanningStage(orch)
            with mock.patch("swainiti.orchestrator.ClarifierAgent", ClarifierAgent):
                result = stage.clarify_functional_requirements(
                    ctx.task, ctx, client=client, interactive=False
                )

            self.assertEqual(result["preserved_contracts"], ["calculate_total(items) -> float"])
            self.assertEqual(ctx.clarified_requirements, result)
            sent_prompt = client.generate.call_args.args[0]
            self.assertIn("round(sum(items), 2)", sent_prompt)

    def test_downstream_agents_include_brownfield_contract_preservation_rules(self):
        from swainiti.agents.coder import SimpleCoderAgent, SpecCoderAgent
        from swainiti.agents.planner import PlannerAgent
        from swainiti.agents.spec import SpecAgent

        dummy_client = MagicMock()
        planner_sys = PlannerAgent(dummy_client)._build_system_instruction()
        spec_sys = SpecAgent(dummy_client)._build_system_instruction()
        simple_coder_sys = SimpleCoderAgent("SimpleCoder", dummy_client)._build_system_instruction()
        spec_coder_sys = SpecCoderAgent("SpecCoder", dummy_client)._build_system_instruction()

        for text in (planner_sys, spec_sys, simple_coder_sys, spec_coder_sys):
            self.assertIn("[Clarified Functional Requirements & Contracts]", text)
            self.assertIn("rounding/precision", text)


if __name__ == "__main__":
    unittest.main()
