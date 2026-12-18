import unittest
from unittest.mock import MagicMock

from maca.agents.clarifier import ClarifierAgent
from maca.clarifier import FrameworkBootstrapClarifier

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


if __name__ == "__main__":
    unittest.main()
