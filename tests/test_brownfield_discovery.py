import json
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

from maca import maca_config as config
from maca.agents.clarifier import ClarifierAgent
from maca.agents.researcher import ResearcherAgent
from maca.context import TaskContext
from maca.knowledge_store import KnowledgeEntry, save_knowledge
from maca.orchestrator import Orchestrator
from maca.research_trace import load_research_traces
from maca.stages.common import build_agent_payload, format_tech_context_block
from maca.stages.planning import PlanningStage
from maca.tech_discovery import discover_brownfield_tech_stack, to_flat_tech_stack
from maca.token_budget import enforce_token_budget, estimate_tokens


class _StaticClient:
    """Deterministic model client with configurable cutoff for brownfield tests."""

    def __init__(self, *, model: str = "gemma4:e4b", cutoff: date = date(2026, 3, 1)):
        self.model = model
        self._cutoff = cutoff
        self.calls = []

    def get_knowledge_cutoff(self) -> date:
        return self._cutoff

    def generate(self, prompt: str, system_instruction: str = "") -> str:
        self.calls.append((prompt, system_instruction))
        sys_l = system_instruction.lower()
        if "complexity" in sys_l or "classify" in sys_l:
            return "MEDIUM"
        if "clarifier" in sys_l:
            return '{"is_bootstrap": false, "framework": null, "questions": []}'
        if "planner" in sys_l:
            return "1. [MODIFY] src/app.py - add /health endpoint\n2. [NEW] tests/test_health.py"
        if "technical specification agent" in sys_l:
            return "# Spec\nAdd GET /health endpoint returning 200 OK using existing FastAPI app."
        if "verifier" in sys_l:
            return "YES"
        if "reviewer" in sys_l:
            return "All checks look clean.\nAPPROVED"
        if "reference examples" in sys_l:
            return json.dumps(
                {
                    "spec": "Use FastAPI 0.129.0 lifespan context manager.",
                    "code": "Use FastAPI 0.129.0 Annotated dependencies.",
                    "tests": "Use TestClient with pytest fixtures for FastAPI 0.129.0.",
                    "review": "Verify FastAPI 0.129.0 response_model typing.",
                    "build": "Run uv run pytest.",
                }
            )
        return (
            "[FILE: src/app.py]\n"
            "```python\n"
            "from fastapi import FastAPI\n\n"
            "app = FastAPI()\n\n"
            '@app.get("/health")\n'
            "def health() -> dict[str, str]:\n"
            '    return {"status": "ok"}\n'
            "```\n"
        )


class TestBrownfieldTechDiscovery(unittest.TestCase):
    def test_empty_workspace_returns_empty_greenfield_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(discover_brownfield_tech_stack(tmp), {})
            self.assertEqual(to_flat_tech_stack({}), {"project_type": "greenfield"})

    def test_discovers_python_uv_lock_pinned_versions_and_conventions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "pyproject.toml").write_text(
                '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n\n'
                '[project]\nname = "demo"\nrequires-python = ">=3.11"\n'
                'dependencies = ["fastapi>=0.110.0", "pydantic>=2.7"]\n\n'
                '[dependency-groups]\ndev = ["pytest>=8.0", "ruff>=0.6", "mypy>=1.10"]\n\n'
                "[tool.ruff]\nline-length = 100\n",
                encoding="utf-8",
            )
            (root / "uv.lock").write_text(
                "version = 1\n\n"
                '[[package]]\nname = "fastapi"\nversion = "0.115.6"\n\n'
                '[[package]]\nname = "pydantic"\nversion = "2.10.3"\n\n'
                '[[package]]\nname = "pytest"\nversion = "8.3.4"\n',
                encoding="utf-8",
            )

            ctx = discover_brownfield_tech_stack(tmp)
            self.assertIs(ctx["is_greenfield"], False)
            self.assertEqual(ctx["language"], "Python")
            self.assertEqual(ctx["framework"], "FastAPI")
            self.assertEqual(ctx["framework_version"], "0.115.6")
            self.assertEqual(ctx["package_manager"], "uv")
            self.assertEqual(ctx["test_framework"], "pytest")
            self.assertIn("ruff", ctx["linters"])
            self.assertIn("mypy", ctx["linters"])
            self.assertIn("src/ layout", ctx["conventions"])
            self.assertEqual(ctx["versions"]["fastapi"]["version"], "0.115.6")
            self.assertEqual(ctx["versions"]["fastapi"]["pinned"], "true")
            self.assertEqual(ctx["versions"]["fastapi"]["source"], "uv.lock")
            self.assertIn("pyproject.toml", ctx["source_manifests"])
            self.assertIn("uv.lock", ctx["source_manifests"])

    def test_discovers_node_ts_nextjs_app_router_lockfile_and_monorepo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "app").mkdir(parents=True)
            (root / "packages" / "web").mkdir(parents=True)
            (root / "packages" / "api").mkdir(parents=True)
            (root / "tsconfig.json").write_text(
                '{"compilerOptions": {"strict": true}}', encoding="utf-8"
            )
            (root / "package.json").write_text(
                json.dumps(
                    {
                        "name": "acme-web",
                        "engines": {"node": ">=22.0.0"},
                        "packageManager": "npm@10.9.0",
                        "workspaces": ["packages/*"],
                        "dependencies": {"next": "^15.1.0", "react": "^19.0.0"},
                        "devDependencies": {
                            "typescript": "^5.7.0",
                            "vitest": "^2.1.0",
                            "@playwright/test": "^1.49.0",
                            "eslint": "^9.15.0",
                        },
                    }
                ),
                encoding="utf-8",
            )
            (root / "package-lock.json").write_text(
                json.dumps(
                    {
                        "lockfileVersion": 3,
                        "packages": {
                            "node_modules/next": {"version": "15.1.4"},
                            "node_modules/react": {"version": "19.0.1"},
                            "node_modules/typescript": {"version": "5.7.2"},
                        },
                    }
                ),
                encoding="utf-8",
            )

            ctx = discover_brownfield_tech_stack(tmp)
            self.assertIs(ctx["is_greenfield"], False)
            self.assertEqual(ctx["language"], "TypeScript")
            self.assertEqual(ctx["framework"], "Next.js")
            self.assertEqual(ctx["framework_version"], "15.1.4")
            self.assertEqual(ctx["versions"]["react"]["version"], "19.0.1")
            self.assertEqual(ctx["versions"]["react"]["source"], "package-lock.json")
            self.assertEqual(ctx["package_manager"], "npm")
            self.assertIn("Vitest", ctx["test_frameworks"])
            self.assertIn("Playwright", ctx["test_frameworks"])
            self.assertIn("eslint", ctx["linters"])
            self.assertIn("Next.js App Router", ctx["conventions"])
            self.assertIn("TypeScript", ctx["conventions"])
            self.assertIn("monorepo workspaces", ctx["conventions"])
            self.assertEqual(ctx["monorepo_packages"], ["packages/api", "packages/web"])

    def test_discovers_pnpm_and_yarn_lockfile_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "package.json").write_text(
                json.dumps(
                    {"dependencies": {"react": "^19.0.0"}, "devDependencies": {"vite": "^6.0.0"}}
                ),
                encoding="utf-8",
            )
            (root / "pnpm-lock.yaml").write_text(
                "lockfileVersion: '9.0'\npackages:\n  react@19.0.2:\n    resolution: {}\n  vite@6.0.5:\n    resolution: {}\n",
                encoding="utf-8",
            )
            ctx_pnpm = discover_brownfield_tech_stack(tmp)
            self.assertEqual(ctx_pnpm["package_manager"], "pnpm")
            self.assertEqual(ctx_pnpm["versions"]["react"]["version"], "19.0.2")
            self.assertEqual(ctx_pnpm["versions"]["vite"]["version"], "6.0.5")
            self.assertEqual(ctx_pnpm["bundler"], "Vite")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "package.json").write_text(
                json.dumps(
                    {"dependencies": {"express": "^4.19.0"}, "devDependencies": {"jest": "^29.7.0"}}
                ),
                encoding="utf-8",
            )
            (root / "yarn.lock").write_text(
                '"express@^4.19.0":\n  version "4.21.1"\n\n"jest@^29.7.0":\n  version "29.7.0"\n',
                encoding="utf-8",
            )
            ctx_yarn = discover_brownfield_tech_stack(tmp)
            self.assertEqual(ctx_yarn["package_manager"], "yarn")
            self.assertEqual(ctx_yarn["framework"], "Express")
            self.assertEqual(ctx_yarn["versions"]["express"]["version"], "4.21.1")
            self.assertEqual(ctx_yarn["test_framework"], "Jest")

    def test_discovers_java_maven_and_gradle_version_catalog(self):
        # Maven + wrapper
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mvnw").write_text("#!/bin/sh\n", encoding="utf-8")
            (root / ".mvn" / "wrapper").mkdir(parents=True)
            (root / ".mvn" / "wrapper" / "maven-wrapper.properties").write_text(
                "distributionUrl=https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/3.9.9/apache-maven-3.9.9-bin.zip\n",
                encoding="utf-8",
            )
            (root / "pom.xml").write_text(
                "<project><parent><artifactId>spring-boot-starter-parent</artifactId>"
                "<version>3.4.2</version></parent>"
                "<properties><java.version>21</java.version></properties>"
                "<dependencies><dependency><artifactId>spring-boot-starter-test</artifactId></dependency></dependencies>"
                "<modules><module>service-a</module><module>service-b</module></modules></project>",
                encoding="utf-8",
            )
            ctx = discover_brownfield_tech_stack(tmp)
            self.assertEqual(ctx["language"], "Java")
            self.assertEqual(ctx["language_version"], "21")
            self.assertEqual(ctx["framework"], "Spring Boot")
            self.assertEqual(ctx["framework_version"], "3.4.2")
            self.assertEqual(ctx["build_tool"], "Maven")
            self.assertEqual(ctx["build_tool_version"], "3.9.9")
            self.assertEqual(ctx["build_wrapper"], "mvnw")
            self.assertEqual(ctx["test_framework"], "JUnit 5")
            self.assertEqual(ctx["monorepo_packages"], ["service-a", "service-b"])

        # Gradle Kotlin DSL + libs.versions.toml + wrapper
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gradlew").write_text("#!/bin/sh\n", encoding="utf-8")
            (root / "gradle" / "wrapper").mkdir(parents=True)
            (root / "gradle" / "wrapper" / "gradle-wrapper.properties").write_text(
                "distributionUrl=https\\://services.gradle.org/distributions/gradle-8.12-bin.zip\n",
                encoding="utf-8",
            )
            (root / "gradle" / "libs.versions.toml").write_text(
                '[versions]\nspring-boot = "3.4.3"\n',
                encoding="utf-8",
            )
            (root / "build.gradle.kts").write_text(
                'plugins {\n  kotlin("jvm") version "2.1.0"\n}\n'
                "kotlin { jvmToolchain(21) }\n"
                "tasks.test { useJUnitPlatform() }\n",
                encoding="utf-8",
            )
            ctx = discover_brownfield_tech_stack(tmp)
            self.assertEqual(ctx["language"], "Kotlin")
            self.assertEqual(ctx["framework"], "Spring Boot")
            self.assertEqual(ctx["framework_version"], "3.4.3")
            self.assertEqual(ctx["build_tool"], "Gradle (Kotlin DSL)")
            self.assertEqual(ctx["build_tool_version"], "8.12")
            self.assertEqual(ctx["build_wrapper"], "gradlew")
            self.assertEqual(ctx["test_framework"], "JUnit 5")

    def test_discovers_go_rust_and_secondary_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "go.mod").write_text(
                "module example.com/svc\n\ngo 1.23.4\n\n"
                "require (\n\tgithub.com/gin-gonic/gin v1.10.0\n\tgithub.com/stretchr/testify v1.9.0\n)\n",
                encoding="utf-8",
            )
            (root / ".golangci.yml").write_text("run:\n  timeout: 2m\n", encoding="utf-8")
            ctx = discover_brownfield_tech_stack(tmp)
            self.assertEqual(ctx["language"], "Go")
            self.assertEqual(ctx["language_version"], "1.23.4")
            self.assertEqual(ctx["framework"], "Gin")
            self.assertEqual(ctx["framework_version"], "1.10.0")
            self.assertIn("testify", ctx["test_frameworks"])
            self.assertIn("golangci-lint", ctx["linters"])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Cargo.toml").write_text(
                '[package]\nname = "api"\nedition = "2021"\nrust-version = "1.83"\n\n'
                '[dependencies]\naxum = "0.7"\n',
                encoding="utf-8",
            )
            (root / "Cargo.lock").write_text(
                '[[package]]\nname = "axum"\nversion = "0.7.9"\n',
                encoding="utf-8",
            )
            ctx = discover_brownfield_tech_stack(tmp)
            self.assertEqual(ctx["language"], "Rust")
            self.assertEqual(ctx["language_version"], "1.83")
            self.assertEqual(ctx["framework"], "Axum")
            self.assertEqual(ctx["framework_version"], "0.7.9")
            self.assertEqual(ctx["build_tool"], "Cargo")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "global.json").write_text('{"sdk": {"version": "9.0.100"}}', encoding="utf-8")
            (root / "WebApp.csproj").write_text(
                '<Project Sdk="Microsoft.NET.Sdk.Web"><PropertyGroup>'
                "<TargetFramework>net9.0</TargetFramework></PropertyGroup>"
                '<ItemGroup><PackageReference Include="xunit" Version="2.9.2" /></ItemGroup></Project>',
                encoding="utf-8",
            )
            ctx = discover_brownfield_tech_stack(tmp)
            self.assertEqual(ctx["language"], "C#")
            self.assertEqual(ctx["framework"], "ASP.NET Core")
            self.assertEqual(ctx["test_framework"], "xUnit")

    def test_source_extension_fallback_and_sandbox_containment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "outside_secret.toml").write_text(
                'requires-python = ">=3.12"\n', encoding="utf-8"
            )
            repo = root / "repo"
            allowed = repo / "backend"
            allowed.mkdir(parents=True)
            # Manifest outside allowed_directory must NOT be read when scoped to backend
            (repo / "package.json").write_text(
                json.dumps({"dependencies": {"react": "19.0.0"}}), encoding="utf-8"
            )
            (allowed / "main.py").write_text("print('hello')\n", encoding="utf-8")

            # Escape attempt via allowed_directory="../" returns empty
            self.assertEqual(discover_brownfield_tech_stack(str(repo), allowed_directory=".."), {})

            # Scoped to backend: sees Python fallback only, NOT root package.json
            ctx = discover_brownfield_tech_stack(str(repo), allowed_directory="backend")
            self.assertIs(ctx["is_greenfield"], False)
            self.assertEqual(ctx["language"], "Python")
            self.assertNotIn("React", ctx["frameworks"])

            # Symlink pointing outside allowed_directory is safely ignored
            symlink_manifest = allowed / "pyproject.toml"
            try:
                symlink_manifest.symlink_to(root / "outside_secret.toml")
            except (OSError, NotImplementedError):
                return
            ctx_sym = discover_brownfield_tech_stack(str(repo), allowed_directory="backend")
            self.assertNotIn("pyproject.toml", ctx_sym["source_manifests"])


class TestBrownfieldPipelineAndCutoffInjection(unittest.TestCase):
    def test_clarifier_short_circuits_for_brownfield_unless_explicit_scaffold(self):
        client = _StaticClient()
        clarifier = ClarifierAgent(client)
        brownfield_ctx = {
            "is_greenfield": False,
            "language": "Python",
            "framework": "FastAPI",
            "framework_version": "0.115.6",
        }
        # Regular brownfield task -> short-circuits immediately (zero LLM calls)
        res = clarifier.clarify(
            "Add a /health endpoint to the FastAPI app",
            interactive=False,
            existing_tech_context=brownfield_ctx,
        )
        self.assertIsNone(res)
        self.assertEqual(len(client.calls), 0)

    def test_brownfield_preserves_pinned_versions_and_evaluates_pre_vs_post_cutoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            knowledge_dir = root / "knowledge"
            repo.mkdir()
            (repo / "pyproject.toml").write_text(
                '[project]\nname = "svc"\nrequires-python = ">=3.11"\ndependencies = ["fastapi>=0.110"]\n',
                encoding="utf-8",
            )
            (repo / "uv.lock").write_text(
                '[[package]]\nname = "fastapi"\nversion = "0.129.0"\n',
                encoding="utf-8",
            )

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            # Cache has a NEWER version (0.135.0) AND an older cached date for python,
            # while fastapi 0.129.0 post-dates an older model cutoff (2025-03-01).
            save_knowledge(
                KnowledgeEntry(
                    technology="fastapi",
                    display_name="FastAPI",
                    latest_version="0.129.0",
                    release_date="2026-06-15",
                    refreshed_at=now_iso,
                    official_sources=[
                        {"title": "FastAPI Docs", "url": "https://fastapi.tiangolo.com/"}
                    ],
                    examples={
                        "spec": "Spec example for FastAPI 0.129.0",
                        "code": "Code example for FastAPI 0.129.0",
                        "tests": "Test example for FastAPI 0.129.0",
                        "review": "Review example for FastAPI 0.129.0",
                        "build": "Build example for FastAPI 0.129.0",
                    },
                ),
                knowledge_dir=str(knowledge_dir),
            )
            save_knowledge(
                KnowledgeEntry(
                    technology="python",
                    display_name="Python",
                    latest_version="3.11",
                    release_date="2022-10-24",
                    refreshed_at=now_iso,
                    official_sources=[
                        {"title": "Python Docs", "url": "https://docs.python.org/3/"}
                    ],
                ),
                knowledge_dir=str(knowledge_dir),
            )

            # 1) Model cutoff BEFORE FastAPI 0.129.0 release (2025-03-01 < 2026-06-15) -> post-cutoff!
            old_client = _StaticClient(model="gemma3:12b", cutoff=date(2025, 3, 1))
            with (
                mock.patch.object(config, "KNOWLEDGE_DIR", str(knowledge_dir)),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
            ):
                orch = Orchestrator(str(repo))
                stage = PlanningStage(orch)
                tc = TaskContext(
                    task="Add /health endpoint",
                    task_name="bf-post-cutoff",
                    repo_path=str(repo),
                )
                discovered = stage.discover_brownfield_context(
                    tc, client=old_client, interactive=False
                )
                # Strict version fidelity: detected pinned version 0.129.0 is preserved
                self.assertEqual(discovered["versions"]["fastapi"]["version"], "0.129.0")
                self.assertTrue(tc.model_coverage["needs_examples"])
                self.assertTrue(
                    any(
                        "fastapi 0.129.0" in t
                        for t in tc.model_coverage["post_cutoff_technologies"]
                    )
                )
                self.assertTrue(tc.model_coverage["examples_injected"])
                self.assertIn("FastAPI 0.129.0", tc.version_examples["code"])
                self.assertIn("FastAPI 0.129.0", tc.version_examples["tests"])
                self.assertIn("FastAPI 0.129.0", tc.version_examples["review"])

                # Verify prompt blocks for every role include brownfield fidelity + examples
                for role in ("plan", "spec", "code", "tests", "verify", "review"):
                    block = format_tech_context_block(tc, role=role)
                    self.assertIn("existing repository", block)
                    self.assertIn("Strict Version Fidelity", block)
                    self.assertIn("FastAPI 0.129.0", block)

                # Verify TokenBudgeter enforces bounds cleanly on injected context
                budgeted = enforce_token_budget(
                    prompt=f"{tc.task}\n\n{format_tech_context_block(tc, role='code')}",
                    system_instruction="Coder system prompt",
                    max_context_tokens=256,
                )
                self.assertLessEqual(
                    estimate_tokens(budgeted.prompt) + estimate_tokens(budgeted.system_instruction),
                    budgeted.input_budget_tokens,
                )

                # Research trace recorded
                traces = load_research_traces(str(repo), "bf-post-cutoff")
                stages_logged = {t["stage"] for t in traces}
                self.assertIn("brownfield_discovery", stages_logged)
                self.assertIn("cutoff_example_injection", stages_logged)

            # 2) Model cutoff AFTER FastAPI 0.129.0 release (2026-09-01 > 2026-06-15) -> covered!
            new_client = _StaticClient(model="claude-opus-5-5", cutoff=date(2026, 9, 1))
            with (
                mock.patch.object(config, "KNOWLEDGE_DIR", str(knowledge_dir)),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
            ):
                researcher = ResearcherAgent(
                    new_client, repo_path=str(repo), knowledge_dir=str(knowledge_dir)
                )
                raw_ctx = discover_brownfield_tech_stack(str(repo))
                report = researcher.evaluate_brownfield_coverage(
                    raw_ctx, model_client=new_client, web_enabled=False, interactive=False
                )
                self.assertFalse(report["model_coverage"]["needs_examples"])
                self.assertEqual(report["model_coverage"]["post_cutoff_technologies"], [])

    def test_strict_version_fidelity_does_not_overwrite_older_pinned_version_with_newer_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            knowledge_dir = root / "knowledge"
            repo.mkdir()
            (repo / "pyproject.toml").write_text(
                '[project]\nname = "legacy"\nrequires-python = ">=3.11"\ndependencies = ["fastapi==0.109.0"]\n',
                encoding="utf-8",
            )
            (repo / "uv.lock").write_text(
                '[[package]]\nname = "fastapi"\nversion = "0.109.0"\n',
                encoding="utf-8",
            )
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            save_knowledge(
                KnowledgeEntry(
                    technology="fastapi",
                    display_name="FastAPI",
                    latest_version="0.135.0",
                    release_date="2026-08-01",
                    refreshed_at=now_iso,
                    official_sources=[
                        {"title": "FastAPI Docs", "url": "https://fastapi.tiangolo.com/"}
                    ],
                    examples={"code": "Cached FastAPI example"},
                ),
                knowledge_dir=str(knowledge_dir),
            )
            client = _StaticClient(model="gemma4:e4b", cutoff=date(2026, 3, 1))
            researcher = ResearcherAgent(
                client, repo_path=str(repo), knowledge_dir=str(knowledge_dir)
            )
            ctx = discover_brownfield_tech_stack(str(repo))
            report = researcher.evaluate_brownfield_coverage(
                ctx, model_client=client, web_enabled=False, interactive=False
            )
            # Pinned 0.109.0 must NOT be replaced by cached latest 0.135.0
            self.assertEqual(report["versions"]["fastapi"]["version"], "0.109.0")
            # And must NOT falsely inherit 0.135.0's release_date
            self.assertNotEqual(report["versions"]["fastapi"].get("release_date"), "2026-08-01")

    def test_universal_propagation_and_resume_persistence_in_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            knowledge_dir = root / "knowledge"
            (repo / "src").mkdir(parents=True)
            (repo / "src" / "app.py").write_text(
                "from fastapi import FastAPI\napp = FastAPI()\n", encoding="utf-8"
            )
            (repo / "pyproject.toml").write_text(
                '[project]\nname = "demo"\nrequires-python = ">=3.11"\ndependencies = ["fastapi>=0.110"]\n',
                encoding="utf-8",
            )
            (repo / "uv.lock").write_text(
                '[[package]]\nname = "fastapi"\nversion = "0.129.0"\n',
                encoding="utf-8",
            )
            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            save_knowledge(
                KnowledgeEntry(
                    technology="fastapi",
                    display_name="FastAPI",
                    latest_version="0.129.0",
                    release_date="2026-06-15",
                    refreshed_at=now_iso,
                    official_sources=[
                        {"title": "FastAPI Docs", "url": "https://fastapi.tiangolo.com/"}
                    ],
                    examples={
                        "spec": "FastAPI 0.129.0 spec idiom",
                        "code": "FastAPI 0.129.0 code idiom",
                        "tests": "FastAPI 0.129.0 test idiom",
                        "review": "FastAPI 0.129.0 review idiom",
                    },
                ),
                knowledge_dir=str(knowledge_dir),
            )

            client = _StaticClient(model="gemma3:12b", cutoff=date(2025, 3, 1))
            with (
                mock.patch.object(config, "KNOWLEDGE_DIR", str(knowledge_dir)),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
                mock.patch.object(config, "RESEARCHER_MODE", "off"),
                mock.patch(
                    "maca.models.router.ModelRouter.select_model", return_value=("GEMMA", client)
                ),
            ):
                orch = Orchestrator(str(repo))
                orch.classifier = mock.MagicMock()
                orch.classifier.evaluate.return_value = "MEDIUM"
                orch.evaluator = orch.classifier

                result = orch.run_task(
                    "Add /health endpoint to src/app.py",
                    skip_permission_gate=True,
                    interactive=False,
                    auto_approve_spec=True,
                )
                self.assertEqual(result.status, "completed")

                # Verify Planner, Spec, Coder, Verifier, and Reviewer ALL received brownfield context
                roles_seen = set()
                for prompt, sys_inst in client.calls:
                    sys_l = sys_inst.lower()
                    if "planner" in sys_l:
                        roles_seen.add("planner")
                        self.assertIn("existing repository", prompt)
                        self.assertIn("0.129.0", prompt)
                    elif "technical specification agent" in sys_l:
                        roles_seen.add("spec")
                        self.assertIn("existing repository", prompt)
                        self.assertIn("FastAPI 0.129.0 spec idiom", prompt)
                    elif "software coder agent" in sys_l:
                        roles_seen.add("coder")
                        self.assertIn("existing repository", prompt)
                        self.assertIn("FastAPI 0.129.0 code idiom", prompt)
                    elif "verifier" in sys_l:
                        roles_seen.add("verifier")
                        self.assertIn("existing repository", prompt)
                    elif "reviewer" in sys_l:
                        roles_seen.add("reviewer")
                        self.assertIn("existing repository", prompt)
                        self.assertIn("FastAPI 0.129.0 review idiom", prompt)
                self.assertEqual(roles_seen, {"planner", "spec", "coder", "verifier", "reviewer"})

                # Verify persisted in tasks.json and task.json
                tasks = orch.task_store.load_tasks()
                self.assertEqual(len(tasks), 1)
                saved_record = tasks[0]
                self.assertIs(saved_record["tech_context"]["is_greenfield"], False)
                self.assertEqual(saved_record["tech_context"]["framework_version"], "0.129.0")
                self.assertTrue(saved_record["model_coverage"]["needs_examples"])
                self.assertIn("code", saved_record["version_examples"])

                # Verify build_agent_payload carries brownfield context
                tc = TaskContext.from_dict(
                    {
                        "task": saved_record["task_description"],
                        "task_name": saved_record["task_name"],
                        "repo_path": str(repo),
                        "tech_context": saved_record["tech_context"],
                        "model_coverage": saved_record["model_coverage"],
                        "version_examples": saved_record["version_examples"],
                    }
                )
                payload = build_agent_payload(orch, tc, "GEMMA")
                self.assertIs(payload["context"]["tech_context"]["is_greenfield"], False)

                # Verify resume_task reloads persisted brownfield context cleanly
                client.calls.clear()
                resumed = orch.resume_task(
                    saved_record,
                    skip_permission_gate=True,
                    interactive=False,
                    auto_approve_spec=True,
                )
                self.assertEqual(resumed.status, "completed")
                coder_prompts = [p for p, s in client.calls if "coder" in s.lower()]
                self.assertTrue(coder_prompts)
                self.assertIn("existing repository", coder_prompts[0])
                self.assertIn("FastAPI 0.129.0 code idiom", coder_prompts[0])


if __name__ == "__main__":
    unittest.main()
