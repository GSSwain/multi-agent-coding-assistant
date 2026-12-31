"""Tests for Issue #61:
- Global researched knowledge cache (~/.swainiti/knowledge) with 24-hour lazy refresh
- Research-backed greenfield project bootstrapping without hardcoded versions
- Complete build-system & wrapper scaffolding requirements (gradlew, mvnw, package.json, pyproject.toml, etc.)
- Universal tech-stack context propagation to every agent (including Verifier & Reviewer)
- Model training-cutoff evaluation and role-appropriate post-cutoff example injection
"""

import os
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.agents.researcher import ResearcherAgent
from swainiti.context import TaskContext
from swainiti.knowledge_store import (
    KNOWLEDGE_DIR_ENV,
    KnowledgeEntry,
    delete_knowledge,
    get_knowledge_dir,
    is_knowledge_fresh,
    list_knowledge,
    load_knowledge,
    normalize_tech_key,
    save_knowledge,
)
from swainiti.model_knowledge import (
    MODEL_KNOWLEDGE_CUTOFF_ENV,
    evaluate_model_tech_coverage,
    get_build_system_requirements,
    get_client_model_info,
    resolve_model_knowledge_cutoff,
)
from swainiti.models.claude import ClaudeClient
from swainiti.models.gemini import GeminiClient
from swainiti.models.local_llm import LocalOllamaClient
from swainiti.orchestrator import Orchestrator
from swainiti.research_trace import load_research_traces
from swainiti.stages.common import (
    build_tech_context_from_bootstrap,
    format_tech_context_block,
)
from swainiti.stages.planning import PlanningStage
from swainiti.stages.review import ReviewStage
from tests.fake_llm import generate_fake_response as generate_test_mock_response


class _StubModelClient:
    """Deterministic test model client with configurable model id, cutoff, and responses."""

    def __init__(
        self,
        model: str = "gemma4:e4b",
        cutoff: Optional[date] = date(2025, 3, 1),
        reply: str = "OK",
    ):
        self.model = model
        self._cutoff = cutoff
        self.reply = reply
        self.prompts: List[str] = []

    def get_knowledge_cutoff(self) -> Optional[date]:
        return self._cutoff

    def generate(self, prompt: str, system_instruction: str = "") -> str:
        self.prompts.append(prompt)
        return self.reply


class _StubWebTool:
    """In-memory stub for WebAccessTool tracking live fetches."""

    def __init__(
        self,
        json_responses: Dict[str, object],
        pages: Optional[Dict[str, str]] = None,
        text_responses: Optional[Dict[str, str]] = None,
    ):
        self.json_responses = json_responses
        self.pages = pages or {}
        self.text_responses = text_responses or {}
        self.fetched_urls: List[str] = []
        self.interactive = False

    def fetch_text(self, url: str, *, accept: str = "") -> Optional[str]:
        self.fetched_urls.append(url)
        for key, text in self.text_responses.items():
            if key in url:
                return text
        return None

    def fetch_json_any(self, url: str) -> object:
        return self.fetch_json(url)

    def fetch_json(self, url: str) -> object:
        self.fetched_urls.append(url)
        for key, value in self.json_responses.items():
            if key in url:
                return value
        return None

    def fetch_markdown(self, url: str, *, max_chars: int = 4000) -> object:
        self.fetched_urls.append(url)
        for key, markdown in self.pages.items():
            if key in url:
                return mock.SimpleNamespace(
                    url=url, markdown=markdown[:max_chars], title="Official Docs"
                )
        return None


class TestGlobalKnowledgeStore(unittest.TestCase):
    def test_save_load_list_delete_and_alias_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = KnowledgeEntry(
                technology="Spring Boot",
                display_name="Spring Boot",
                ecosystem="jvm",
                latest_version="3.5.0",
                release_date="2025-05-22",
                build_requirements=["Include gradlew / gradlew.bat"],
                official_sources=[
                    {"title": "Spring Boot", "url": "https://docs.spring.io/spring-boot/"}
                ],
                examples={"code": "@SpringBootApplication class App {}"},
            )
            saved_path = save_knowledge(entry, knowledge_dir=tmp)
            self.assertEqual(saved_path.name, "spring-boot.json")
            self.assertTrue(saved_path.is_file())

            # Alias lookups resolve to the exact same canonical record
            for alias in ("spring-boot", "Spring Boot", "springboot", "spring_boot"):
                loaded = load_knowledge(alias, knowledge_dir=tmp)
                self.assertIsNotNone(loaded)
                assert loaded is not None
                self.assertEqual(loaded.technology, "spring-boot")
                self.assertEqual(loaded.latest_version, "3.5.0")
                self.assertEqual(loaded.release_date, "2025-05-22")

            all_entries = list_knowledge(knowledge_dir=tmp)
            self.assertEqual(len(all_entries), 1)
            self.assertTrue(delete_knowledge("springboot", knowledge_dir=tmp))
            self.assertIsNone(load_knowledge("spring-boot", knowledge_dir=tmp))

    def test_default_path_under_home_and_env_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(KNOWLEDGE_DIR_ENV, None)
            default_dir = get_knowledge_dir()
            self.assertEqual(default_dir, Path.home() / ".swainiti" / "knowledge")

        with mock.patch.dict(os.environ, {KNOWLEDGE_DIR_ENV: "/custom/swainiti/knowledge"}):
            self.assertEqual(get_knowledge_dir(), Path("/custom/swainiti/knowledge"))

    def test_24_hour_ttl_freshness_and_corrupt_file_resilience(self):
        base_time = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        entry = KnowledgeEntry(
            technology="fastapi",
            display_name="FastAPI",
            latest_version="0.116.0",
            refreshed_at=base_time.isoformat(),
        )
        # 23 hours later -> still fresh
        self.assertTrue(
            is_knowledge_fresh(entry, ttl_hours=24.0, now=base_time + timedelta(hours=23))
        )
        # 24 hours later -> stale (needs lazy refresh)
        self.assertFalse(
            is_knowledge_fresh(entry, ttl_hours=24.0, now=base_time + timedelta(hours=24))
        )
        # 25 hours later -> stale
        self.assertFalse(
            is_knowledge_fresh(entry, ttl_hours=24.0, now=base_time + timedelta(hours=25))
        )

        # Corrupt JSON returns None safely
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "fastapi.json").write_text("{corrupt json", encoding="utf-8")
            self.assertIsNone(load_knowledge("fastapi", knowledge_dir=tmp))
            self.assertEqual(normalize_tech_key("../etc/passwd"), "etc-passwd")


class TestResearcherBootstrapGlobalCache(unittest.TestCase):
    def test_first_step_lookup_cache_hit_and_24h_lazy_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = str(Path(tmp) / "knowledge")
            repo = str(Path(tmp) / "repo")
            os.makedirs(repo, exist_ok=True)

            # Maven timestamp for 2025-05-22T00:00:00Z
            ts_ms = int(datetime(2025, 5, 22, tzinfo=timezone.utc).timestamp() * 1000)
            web_tool = _StubWebTool(
                json_responses={
                    "search.maven.org": {
                        "response": {"docs": [{"latestVersion": "3.5.0", "timestamp": ts_ms}]}
                    },
                    "start.spring.io/metadata/client": {
                        "javaVersion": {
                            "default": "25",
                            "values": [{"id": "25"}, {"id": "21"}, {"id": "17"}],
                        }
                    },
                    "services.gradle.org/versions/current": {
                        "version": "8.14",
                        "buildTime": "20250425120000+0000",
                    },
                }
            )
            client = _StubModelClient(
                reply='{"code": "boot example", "spec": "boot spec", "tests": "junit5", "review": "check gradlew", "build": "use gradlew"}'
            )
            researcher = ResearcherAgent(
                client, repo_path=repo, web_tool=web_tool, knowledge_dir=kdir
            )

            # 1. First bootstrap lookup -> cache miss -> fetches live & saves to ~/.swainiti/knowledge
            res1 = researcher.research_for_bootstrap(
                "Bootstrap a new Spring Boot app with Gradle",
                task_name="task-boot-1",
                web_enabled=True,
            )
            self.assertIn("spring-boot", res1["refreshed"])
            self.assertEqual(res1["versions"]["spring-boot"]["version"], "3.5.0")
            self.assertEqual(res1["versions"]["spring-boot"]["release_date"], "2025-05-22")
            self.assertEqual(res1["versions"]["java"]["version"], "25")
            self.assertEqual(res1["versions"]["gradle"]["version"], "8.14")
            self.assertTrue((Path(kdir) / "spring-boot.json").is_file())
            self.assertGreater(len(web_tool.fetched_urls), 0)

            # 2. Second bootstrap lookup within 24h -> pure cache hit, zero outbound web calls!
            web_tool.fetched_urls.clear()
            res2 = researcher.research_for_bootstrap(
                "Create another Spring Boot service",
                task_name="task-boot-2",
                web_enabled=True,
            )
            self.assertIn("spring-boot", res2["cache_hits"])
            self.assertEqual(res2["refreshed"], [])
            self.assertEqual(web_tool.fetched_urls, [])

            # 3. Age entry past 24 hours -> triggers lazy refresh on next bootstrap!
            old_ts = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat()
            old_entry = load_knowledge("spring-boot", knowledge_dir=kdir)
            assert old_entry is not None
            save_knowledge(
                KnowledgeEntry(**{**old_entry.to_dict(), "refreshed_at": old_ts}),
                knowledge_dir=kdir,
            )
            web_tool.json_responses["search.maven.org"] = {
                "response": {"docs": [{"latestVersion": "3.5.1", "timestamp": ts_ms}]}
            }
            res3 = researcher.research_for_bootstrap(
                "Bootstrap Spring Boot API",
                task_name="task-boot-3",
                web_enabled=True,
            )
            self.assertIn("spring-boot", res3["refreshed"])
            self.assertEqual(res3["versions"]["spring-boot"]["version"], "3.5.1")
            self.assertGreater(len(web_tool.fetched_urls), 0)

            # 4. Offline mode reuses stale cache cleanly
            old_entry2 = load_knowledge("spring-boot", knowledge_dir=kdir)
            assert old_entry2 is not None
            save_knowledge(
                KnowledgeEntry(**{**old_entry2.to_dict(), "refreshed_at": old_ts}),
                knowledge_dir=kdir,
            )
            entry_offline, was_hit = researcher.get_or_refresh_knowledge(
                "spring-boot", web_enabled=False
            )
            self.assertTrue(was_hit)
            self.assertEqual(entry_offline.latest_version, "3.5.1")

    def test_repo1_maven_metadata_adoptium_java_25_lts_and_empty_cache_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = str(Path(tmp) / "knowledge")
            repo = str(Path(tmp) / "repo")
            os.makedirs(repo, exist_ok=True)

            # Seed a poisoned empty spring-boot cache entry; must NOT be treated as cache hit when web=True
            save_knowledge(
                KnowledgeEntry(
                    technology="spring-boot", display_name="Spring Boot", latest_version=""
                ),
                knowledge_dir=kdir,
            )

            web_tool = _StubWebTool(
                text_responses={
                    "repo1.maven.org/maven2/org/springframework/boot/spring-boot-starter-parent/maven-metadata.xml": (
                        "<metadata><versioning><latest>4.2.1-SNAPSHOT</latest>"
                        "<versions>"
                        "<version>3.5.3</version>"
                        "<version>4.1.3</version>"
                        "<version>4.2.0</version>"
                        "<version>4.2.1-SNAPSHOT</version>"
                        "<version>4.3.0-M1</version>"
                        "</versions><lastUpdated>20261119183517</lastUpdated></versioning></metadata>"
                    ),
                    "repo1.maven.org/maven2/org/apache/maven/apache-maven/maven-metadata.xml": (
                        "<metadata><versioning><release>4.0.0-rc-7</release>"
                        "<versions>"
                        "<version>3.9.9</version>"
                        "<version>3.10.2</version>"
                        "<version>4.0.0-rc-7</version>"
                        "</versions><lastUpdated>20261122115858</lastUpdated></versioning></metadata>"
                    ),
                },
                json_responses={
                    "api.adoptium.net/v3/info/available_releases": {
                        "available_lts_releases": [8, 11, 17, 21, 25],
                        "most_recent_feature_release": 27,
                        "most_recent_lts": 25,
                    },
                    "services.gradle.org/versions/current": {
                        "version": "9.9.3",
                        "buildTime": "20261127140414+0000",
                    },
                    "nodejs.org/dist/index.json": [
                        {"version": "v27.0.0-alpha.0.2.0", "date": "2026-11-25", "lts": False},
                        {"version": "v26.14.0", "date": "2026-11-30", "lts": "Lithium"},
                    ],
                },
            )
            client = _StubModelClient(
                reply='{"is_bootstrap": true, "framework": "Spring Boot", '
                '"resolved_params": {"build_tool": "Gradle (Kotlin DSL)", "language": "Java"}, '
                '"questions": ['
                '{"key": "java_version", "question": "Java Version", "choices": ["1: Java 21 (Recommended)", "2: Java 17"], "default": "21"}, '
                '{"key": "spring_boot_version", "question": "Spring Boot Version", "choices": ["1: 3.3.x (Recommended)"], "default": "3.3.x"}'
                "]}"
            )
            researcher = ResearcherAgent(
                client, repo_path=repo, web_tool=web_tool, knowledge_dir=kdir
            )
            res = researcher.research_for_bootstrap(
                "Create a new Spring Boot app with Gradle",
                task_name="task-live-4x",
                web_enabled=True,
            )
            self.assertEqual(res["versions"]["spring-boot"]["version"], "4.2.0")
            self.assertEqual(res["versions"]["spring-boot"]["release_date"], "2026-11-19")
            self.assertEqual(res["versions"]["java"]["lts_version"], "25")
            self.assertEqual(res["versions"]["java"]["version"], "27")
            self.assertEqual(res["versions"]["gradle"]["version"], "9.9.3")
            self.assertEqual(res["versions"]["maven"]["version"], "3.10.2")

            # Node.js skips alpha pre-release and picks stable LTS 26.14.0
            node_entry, _ = researcher.get_or_refresh_knowledge("nodejs", web_enabled=True)
            self.assertEqual(node_entry.latest_version, "26.14.0")
            self.assertEqual(node_entry.lts_version, "26.14.0")

            # ClarifierAgent reconciles stale LLM defaults (Java 21 / Boot 3.3.x) to researched 25 / 4.2.0
            # and does NOT strip "4." from semver "4.2.0"!
            from swainiti.agents.clarifier import ClarifierAgent

            self.assertEqual(ClarifierAgent._clean_choice_value("4.2.0"), "4.2.0")
            self.assertEqual(
                ClarifierAgent._clean_choice_value("1. Java 25 LTS (Recommended)"), "Java 25 LTS"
            )
            self.assertEqual(ClarifierAgent._clean_choice_value("1: 4.2.0 (Recommended)"), "4.2.0")

            clarifier = ClarifierAgent(client, repo_path=repo, researcher_agent=researcher)
            cfg = clarifier.clarify("Create a new Spring Boot app with Gradle", interactive=False)
            self.assertIsNotNone(cfg)
            assert cfg is not None
            self.assertEqual(cfg["java_version"], "25")
            self.assertEqual(cfg["spring_boot_version"], "4.2.0")
            self.assertEqual(cfg["build_wrapper"], "gradlew / gradlew.bat")

    def test_universal_multi_ecosystem_and_dynamic_unlisted_framework_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = str(Path(tmp) / "knowledge")
            repo = str(Path(tmp) / "repo")
            os.makedirs(repo, exist_ok=True)

            web_tool = _StubWebTool(
                json_responses={
                    "endoflife.date/api/python.json": [
                        {
                            "cycle": "3.15",
                            "latest": "3.15.2",
                            "latestReleaseDate": "2026-10-25",
                            "lts": False,
                        }
                    ],
                    "endoflife.date/api/rust.json": [
                        {
                            "cycle": "1.100",
                            "latest": "1.100.1",
                            "latestReleaseDate": "2026-11-27",
                            "lts": False,
                        }
                    ],
                    "endoflife.date/api/dotnet.json": [
                        {
                            "cycle": "11.0",
                            "latest": "11.0.0",
                            "latestReleaseDate": "2026-11-10",
                            "lts": False,
                        },
                        {
                            "cycle": "10.0",
                            "latest": "10.0.15",
                            "latestReleaseDate": "2026-11-10",
                            "lts": True,
                        },
                    ],
                    "endoflife.date/api/elixir.json": [
                        {
                            "cycle": "1.20",
                            "latest": "1.20.5",
                            "latestReleaseDate": "2026-10-29",
                            "lts": False,
                        }
                    ],
                    "endoflife.date/api/ruby.json": [
                        {
                            "cycle": "4.0",
                            "latest": "4.0.10",
                            "latestReleaseDate": "2026-11-18",
                            "lts": False,
                        }
                    ],
                    "endoflife.date/api/php.json": [
                        {
                            "cycle": "8.6",
                            "latest": "8.6.0",
                            "latestReleaseDate": "2026-11-19",
                            "lts": False,
                        }
                    ],
                    "crates.io/api/v1/crates/axum": {
                        "crate": {
                            "max_stable_version": "0.8.9",
                            "updated_at": "2026-04-14T12:00:00Z",
                        }
                    },
                    "rubygems.org/api/v1/gems/rails.json": {
                        "version": "8.1.4.1",
                        "version_created_at": "2026-11-04T00:00:00Z",
                    },
                    "rubygems.org/api/v1/gems/hanami.json": {
                        "version": "2.3.1",
                        "version_created_at": "2026-10-12T00:00:00Z",
                    },
                    "repo.packagist.org/p2/laravel/framework.json": {
                        "packages": {
                            "laravel/framework": [
                                {"version": "v14.0.0-alpha1", "time": "2026-12-01T00:00:00Z"},
                                {"version": "v13.45.0", "time": "2026-12-01T00:00:00Z"},
                            ]
                        }
                    },
                    "hex.pm/api/packages/phoenix": {
                        "latest_stable_version": "1.8.17",
                        "updated_at": "2026-11-24T00:00:00Z",
                    },
                    "proxy.golang.org/github.com/gin-gonic/gin/@latest": {
                        "Version": "v1.12.0",
                        "Time": "2026-02-28T00:00:00Z",
                    },
                    "api.nuget.org/v3-flatcontainer/serilog/index.json": {
                        "versions": ["4.4.0", "4.4.1", "4.5.0-dev-001"]
                    },
                    "pub.dev/api/packages/flutter_bloc": {
                        "latest": {"version": "9.1.2", "published": "2026-11-25T00:00:00Z"}
                    },
                    "api.github.com/repos/ziglang/zig/releases/latest": {
                        "tag_name": "0.15.2",
                        "published_at": "2026-09-10T00:00:00Z",
                    },
                }
            )

            # Test LLM dynamic discovery for an unlisted language (Zig)
            zig_client = _StubModelClient(
                reply='[{"technology": "zig", "display_name": "Zig", "ecosystem": "general", '
                '"registry_kind": "github_release", "package": "ziglang/zig", "docs_url": "https://ziglang.org/documentation/"}]'
            )
            researcher = ResearcherAgent(
                zig_client, repo_path=repo, web_tool=web_tool, knowledge_dir=kdir
            )

            # 1. Rust + Axum
            rust_res = researcher.research_for_bootstrap(
                "Create a new Rust Axum REST API", web_enabled=True
            )
            self.assertEqual(rust_res["versions"]["rust"]["version"], "1.100.1")
            self.assertEqual(rust_res["versions"]["axum"]["version"], "0.8.9")

            # 2. Ruby on Rails
            rails_res = researcher.research_for_bootstrap(
                "Bootstrap a new Ruby on Rails web app", web_enabled=True
            )
            self.assertEqual(rails_res["versions"]["ruby"]["version"], "4.0.10")
            self.assertEqual(rails_res["versions"]["rails"]["version"], "8.1.4.1")

            # 3. PHP + Laravel (skips alpha pre-release)
            laravel_res = researcher.research_for_bootstrap(
                "Create a new PHP Laravel backend", web_enabled=True
            )
            self.assertEqual(laravel_res["versions"]["php"]["version"], "8.6.0")
            self.assertEqual(laravel_res["versions"]["laravel"]["version"], "13.45.0")

            # 4. Elixir + Phoenix
            phx_res = researcher.research_for_bootstrap(
                "Create a new Elixir Phoenix app", web_enabled=True
            )
            self.assertEqual(phx_res["versions"]["elixir"]["version"], "1.20.5")
            self.assertEqual(phx_res["versions"]["phoenix"]["version"], "1.8.17")

            # 5. .NET (LTS 10.0.15 vs latest 11.0.0) + NuGet + pub.dev + Go Proxy
            dotnet_res = researcher.research_for_bootstrap(
                "Create a new C# ASP.NET API", web_enabled=True
            )
            self.assertEqual(dotnet_res["versions"]["dotnet"]["lts_version"], "10.0.15")
            self.assertEqual(dotnet_res["versions"]["dotnet"]["version"], "11.0.0")

            gin_entry, _ = researcher.get_or_refresh_knowledge("gin", web_enabled=True)
            self.assertEqual(gin_entry.latest_version, "1.12.0")

            nuget_entry, _ = researcher.get_or_refresh_knowledge(
                "serilog", web_enabled=True, registry_spec=("nuget", "serilog")
            )
            self.assertEqual(nuget_entry.latest_version, "4.4.1")

            pub_entry, _ = researcher.get_or_refresh_knowledge(
                "flutter_bloc", web_enabled=True, registry_spec=("pub", "flutter_bloc")
            )
            self.assertEqual(pub_entry.latest_version, "9.1.2")

            # 6. Completely unlisted language (Zig) discovered dynamically via LLM -> GitHub Releases
            zig_res = researcher.research_for_bootstrap(
                "Create a new Zig HTTP server", web_enabled=True
            )
            self.assertEqual(zig_res["versions"]["zig"]["version"], "0.15.2")

            # 7. ClarifierAgent dynamically reconciles ANY language/framework version (e.g. Rust/Axum, .NET)
            from swainiti.agents.clarifier import ClarifierAgent

            stale_rust_llm = _StubModelClient(
                reply='{"is_bootstrap": true, "framework": "Axum", '
                '"resolved_params": {"language": "Rust"}, '
                '"questions": ['
                '{"key": "rust_version", "question": "Rust Version", "choices": ["1: 1.75 (Recommended)"], "default": "1.75"}, '
                '{"key": "axum_version", "question": "Axum Version", "choices": ["1: 0.7 (Recommended)"], "default": "0.7"}'
                "]}"
            )
            clarifier = ClarifierAgent(stale_rust_llm, repo_path=repo, researcher_agent=researcher)
            rust_cfg = clarifier.clarify(
                "Create a new Rust Axum REST API", interactive=False, researched_knowledge=rust_res
            )
            assert rust_cfg is not None
            self.assertEqual(rust_cfg["rust_version"], "1.100.1")
            self.assertEqual(rust_cfg["axum_version"], "0.8.9")

            # 8. Build requirements cover .NET, Ruby/Rails, PHP/Laravel, Elixir/Phoenix, Flutter, Swift
            self.assertIn(
                "global.json",
                get_build_system_requirements(language="C#", framework="ASP.NET")["required_files"],
            )
            self.assertIn(
                "Gemfile",
                get_build_system_requirements(language="Ruby", framework="Rails")["required_files"],
            )
            self.assertIn(
                "composer.json",
                get_build_system_requirements(language="PHP", framework="Laravel")[
                    "required_files"
                ],
            )
            self.assertIn(
                "mix.exs",
                get_build_system_requirements(language="Elixir", framework="Phoenix")[
                    "required_files"
                ],
            )
            self.assertIn(
                "pubspec.yaml",
                get_build_system_requirements(language="Dart", framework="Flutter")[
                    "required_files"
                ],
            )
            self.assertIn(
                "Package.swift",
                get_build_system_requirements(language="Swift", framework="Vapor")[
                    "required_files"
                ],
            )

    def test_user_custom_version_input_and_researcher_compatibility_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = str(Path(tmp) / "knowledge")
            repo = str(Path(tmp) / "repo")
            os.makedirs(repo, exist_ok=True)

            # Case A: User enters a custom pre-cutoff version (Spring Boot 3.4.5, Java 21) during clarification
            # -> Model IS trained on 3.4.5 (2025-04-24 <= 2026-03-01), so compatibility is checked via "model"
            #    and compatible Gradle version (8.12) is returned and injected into context.
            prompt_calls: List[Dict[str, object]] = []

            def fake_prompt(label: str, choices=None, default: str = "") -> str:
                prompt_calls.append({"label": label, "choices": choices, "default": default})
                if "Spring Boot Version" in label:
                    return "3.4.5"  # Custom version NOT in the suggested choices!
                if "Java Version" in label:
                    return "21"
                return default

            ts_345_ms = int(datetime(2025, 4, 24, tzinfo=timezone.utc).timestamp() * 1000)
            web_tool = _StubWebTool(
                json_responses={
                    "search.maven.org": {"response": {"docs": [{"timestamp": ts_345_ms}]}},
                    "endoflife.date/api/eclipse-temurin.json": [
                        {"cycle": "21", "releaseDate": "2023-09-19", "lts": True},
                        {"cycle": "25", "releaseDate": "2025-09-16", "lts": True},
                    ],
                    "start.spring.io/metadata/client": {
                        "bootVersion": {
                            "values": [{"id": "4.2.0.RELEASE"}, {"id": "4.1.3.RELEASE"}]
                        },
                        "javaVersion": {"values": [{"id": "25"}, {"id": "21"}, {"id": "17"}]},
                    },
                },
                pages={
                    "docs.spring.io": "Spring Boot 4.2 requires Java 17+ and Gradle 8.14+ / 9.x."
                },
            )

            from swainiti.agents.clarifier import ClarifierAgent

            clarifier_llm = _StubModelClient(
                model="gemini-4-neon",
                cutoff=date(2026, 3, 1),
                reply='{"is_bootstrap": true, "framework": "Spring Boot", '
                '"resolved_params": {"build_tool": "Gradle (Kotlin DSL)", "language": "Java"}, '
                '"questions": ['
                '{"key": "java_version", "question": "Java Version", "choices": ["1: Java 25 LTS (Recommended)"], "default": "25"}, '
                '{"key": "spring_boot_version", "question": "Spring Boot Version", "choices": ["1: 4.2.0 (Recommended)"], "default": "4.2.0"}'
                "]}",
            )
            clarifier = ClarifierAgent(clarifier_llm, repo_path=repo)
            cfg = clarifier.clarify(
                "Create a new Spring Boot app with Gradle",
                prompt_ask_fn=fake_prompt,
                interactive=True,
                researched_knowledge={
                    "versions": {
                        "spring-boot": {"version": "4.2.0", "release_date": "2026-11-19"},
                        "java": {"version": "27", "lts_version": "25"},
                    }
                },
            )
            assert cfg is not None
            self.assertEqual(cfg["spring_boot_version"], "3.4.5")
            self.assertEqual(cfg["java_version"], "21")
            ver_calls = [c for c in prompt_calls if "Version" in str(c["label"])]
            self.assertEqual(len(ver_calls), 2)
            for vc in ver_calls:
                self.assertIsNone(vc["choices"])
                self.assertIn("custom version", str(vc["label"]).lower())

            # Researcher checks directly with the MODEL when trained on user's chosen version
            compat_model = _StubModelClient(
                model="gemini-4-neon",
                cutoff=date(2026, 3, 1),
                reply='{"compatible": true, "compatible_build_tool_version": "8.12", '
                '"issues": [], "recommended_adjustments": {}, '
                '"notes": ["Spring Boot 3.4.5 + Java 21 is compatible with Gradle 8.12."]}',
            )
            researcher = ResearcherAgent(
                compat_model, repo_path=repo, web_tool=web_tool, knowledge_dir=kdir
            )
            tech_ctx = build_tech_context_from_bootstrap(cfg)
            report_model = researcher.validate_bootstrap_compatibility(
                bootstrap_config=cfg,
                tech_context=tech_ctx,
                model_client=compat_model,
                task_name="compat-model-task",
                web_enabled=True,
            )
            self.assertTrue(report_model["compatible"])
            self.assertEqual(report_model["checked_via"], "model")
            self.assertEqual(report_model["compatible_build_tool_version"], "8.12")
            self.assertFalse(report_model["model_coverage"]["needs_examples"])
            self.assertFalse(any("docs.spring.io" in u for u in web_tool.fetched_urls))

            # Case B: Post-cutoff version (Spring Boot 4.2.0 on older model cutoff 2025-03-01)
            # -> Searches the internet with previous choices & surfaces incompatible choice + adjustment
            web_tool.fetched_urls.clear()
            older_compat_model = _StubModelClient(
                model="gemma3:4b",
                cutoff=date(2025, 3, 1),
                reply='{"compatible": false, "compatible_build_tool_version": "9.9.3", '
                '"issues": ["Spring Boot 4.2.0 requires Gradle 8.14+ / 9.x; Gradle 7.6 is incompatible."], '
                '"recommended_adjustments": {"gradle_version": "9.9.3"}, '
                '"notes": ["Use Gradle wrapper 9.9.3 with Spring Boot 4.2.0 and Java 25 LTS."]}',
            )
            researcher_web = ResearcherAgent(
                older_compat_model, repo_path=repo, web_tool=web_tool, knowledge_dir=kdir
            )
            cfg_post = {
                "framework": "Spring Boot",
                "spring_boot_version": "4.2.0",
                "java_version": "25",
                "language": "Java",
                "build_tool": "Gradle (Kotlin DSL)",
                "gradle_version": "7.6",
            }
            tech_ctx_post = build_tech_context_from_bootstrap(
                cfg_post,
                {
                    "versions": {
                        "spring-boot": {"version": "4.2.0", "release_date": "2026-11-19"},
                        "java": {"version": "25", "release_date": "2025-09-16"},
                    }
                },
            )
            report_web = researcher_web.validate_bootstrap_compatibility(
                bootstrap_config=cfg_post,
                tech_context=tech_ctx_post,
                model_client=older_compat_model,
                task_name="compat-web-task",
                web_enabled=True,
            )
            self.assertFalse(report_web["compatible"])
            self.assertEqual(report_web["checked_via"], "web_research")
            self.assertEqual(report_web["compatible_build_tool_version"], "9.9.3")
            self.assertEqual(report_web["recommended_adjustments"], {"gradle_version": "9.9.3"})
            self.assertTrue(report_web["model_coverage"]["needs_examples"])
            self.assertTrue(any("start.spring.io" in u for u in web_tool.fetched_urls))
            self.assertTrue(any("docs.spring.io" in u for u in web_tool.fetched_urls))

            tech_ctx_post["compatibility"] = {
                "compatible": False,
                "checked_via": "web_research",
                "issues": report_web["issues"],
                "notes": report_web["notes"],
            }
            rendered = format_tech_context_block({"tech_context": tech_ctx_post}, role="plan")
            self.assertIn("Compatibility Check:", rendered)
            self.assertIn("Gradle 8.14+", rendered)

            traces = load_research_traces(repo, "compat-web-task")
            self.assertTrue(any(t["stage"] == "compatibility_check" for t in traces))

    def test_hybrid_dynamic_discovery_known_language_plus_unlisted_framework(self):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = str(Path(tmp) / "knowledge")
            repo = str(Path(tmp) / "repo")
            os.makedirs(repo, exist_ok=True)
            web_tool = _StubWebTool(
                json_responses={
                    "registry.npmjs.org/typescript/latest": {"version": "7.0.2"},
                    "registry.npmjs.org/@solidjs/start/latest": {"version": "1.2.0"},
                }
            )
            dyn_client = _StubModelClient(
                reply='[{"technology": "solidstart", "display_name": "SolidStart", "ecosystem": "js", '
                '"registry_kind": "npm", "package": "@solidjs/start", "docs_url": "https://github.com/solidjs/solid-start"}]'
            )
            researcher = ResearcherAgent(
                dyn_client, repo_path=repo, web_tool=web_tool, knowledge_dir=kdir
            )
            res = researcher.research_for_bootstrap(
                "Create a new TypeScript SolidStart web app", web_enabled=True
            )
            self.assertEqual(res["versions"]["typescript"]["version"], "7.0.2")
            self.assertEqual(res["versions"]["solidstart"]["version"], "1.2.0")

            # Also discovers unlisted build tools alongside a matched language + framework!
            web_tool_bt = _StubWebTool(
                json_responses={
                    "endoflife.date/api/python.json": [
                        {"cycle": "3.15", "latest": "3.15.2", "latestReleaseDate": "2026-10-25"}
                    ],
                    "pypi.org/pypi/fastapi/json": {
                        "info": {"version": "0.165.0"},
                        "urls": [{"upload_time_iso_8601": "2026-11-18T00:00:00Z"}],
                    },
                    "pypi.org/pypi/pydantic/json": {"info": {"version": "2.14.4"}},
                    "pypi.org/pypi/pytest/json": {"info": {"version": "9.2.0"}},
                    "pypi.org/pypi/hatch/json": {
                        "info": {"version": "1.14.1"},
                        "urls": [{"upload_time_iso_8601": "2026-10-01T00:00:00Z"}],
                    },
                }
            )
            bt_client = _StubModelClient(
                reply='[{"technology": "hatch", "display_name": "Hatch", "ecosystem": "python", '
                '"registry_kind": "pypi", "package": "hatch", "docs_url": "https://pypi.org/project/hatch/"}]'
            )
            researcher_bt = ResearcherAgent(
                bt_client, repo_path=repo, web_tool=web_tool_bt, knowledge_dir=kdir
            )
            bt_res = researcher_bt.research_for_bootstrap(
                "Create a new Python FastAPI app with Hatch", web_enabled=True
            )
            self.assertEqual(bt_res["versions"]["python"]["version"], "3.15.2")
            self.assertEqual(bt_res["versions"]["fastapi"]["version"], "0.165.0")
            self.assertEqual(bt_res["versions"]["hatch"]["version"], "1.14.1")


class TestBuildSystemCompleteness(unittest.TestCase):
    def test_gradle_maven_node_python_go_rust_build_requirements(self):
        gradle = get_build_system_requirements(
            build_tool="Gradle (Kotlin DSL)",
            language="Java",
            framework="Spring Boot",
            build_tool_version="8.14",
        )
        self.assertIn("gradlew", gradle["required_files"])
        self.assertIn("gradlew.bat", gradle["required_files"])
        self.assertIn("gradle/wrapper/gradle-wrapper.properties", gradle["required_files"])
        self.assertIn("settings.gradle.kts", gradle["required_files"])
        self.assertIn("./gradlew build", gradle["build_commands"])

        maven = get_build_system_requirements(
            build_tool="Maven", language="Java", framework="Spring Boot"
        )
        self.assertIn("mvnw", maven["required_files"])
        self.assertIn("mvnw.cmd", maven["required_files"])
        self.assertIn(".mvn/wrapper/maven-wrapper.properties", maven["required_files"])
        self.assertIn("./mvnw verify", maven["build_commands"])

        nextjs = get_build_system_requirements(
            framework="Next.js", language="TypeScript", package_manager="pnpm"
        )
        self.assertIn("package.json", nextjs["required_files"])
        self.assertIn("tsconfig.json", nextjs["required_files"])
        self.assertIn("next.config.ts", nextjs["required_files"])

        py = get_build_system_requirements(
            framework="FastAPI", language="Python", package_manager="uv"
        )
        self.assertIn("pyproject.toml", py["required_files"])
        self.assertIn(".python-version", py["required_files"])

        go_req = get_build_system_requirements(language="Go")
        self.assertIn("go.mod", go_req["required_files"])

        rust_req = get_build_system_requirements(language="Rust")
        self.assertIn("Cargo.toml", rust_req["required_files"])
        self.assertNotIn("rust-toolchain.toml", rust_req["required_files"])

    def test_mock_spring_boot_scaffolding_includes_wrappers_and_uses_context_versions(self):
        prompt = (
            "Create Spring Boot Gradle app\n"
            "- Spring Boot Version: 3.5.2\n"
            "- Java Version: 25\n"
            "- Gradle Version: 8.14\n"
        )
        files_text = generate_test_mock_response("gemma", prompt, "You are a coder")
        self.assertIn("[FILE: build.gradle.kts]", files_text)
        self.assertIn("[FILE: settings.gradle.kts]", files_text)
        self.assertIn("[FILE: gradlew]", files_text)
        self.assertIn("[FILE: gradlew.bat]", files_text)
        self.assertIn("[FILE: gradle/wrapper/gradle-wrapper.properties]", files_text)
        self.assertIn('version "3.5.2"', files_text)
        self.assertIn("JavaLanguageVersion.of(25)", files_text)
        self.assertIn("gradle-8.14-bin.zip", files_text)

        plan_text = generate_test_mock_response("gemma", prompt, "You are a planner")
        self.assertIn("gradlew", plan_text)
        self.assertIn("gradle-wrapper.properties", plan_text)


class TestModelCutoffAndUniversalPropagation(unittest.TestCase):
    def test_model_clients_expose_knowledge_cutoff_and_env_override(self):
        with mock.patch.dict(os.environ, {MODEL_KNOWLEDGE_CUTOFF_ENV: "2025-01-15"}):
            with mock.patch.object(config, "MODEL_KNOWLEDGE_CUTOFF", "2025-01-15"):
                self.assertEqual(LocalOllamaClient().get_knowledge_cutoff(), date(2025, 1, 15))
                self.assertEqual(GeminiClient().get_knowledge_cutoff(), date(2025, 1, 15))
                self.assertEqual(ClaudeClient().get_knowledge_cutoff(), date(2025, 1, 15))

        self.assertIsNone(resolve_model_knowledge_cutoff("custom-unknown-model", env_override=""))

    def test_evaluate_model_tech_coverage_pre_vs_post_cutoff(self):
        pre_report = evaluate_model_tech_coverage(
            model_id="gemini-4-neon",
            model_cutoff=date(2026, 3, 1),
            tech_versions={"spring-boot": {"version": "3.4.0", "release_date": "2024-11-21"}},
        )
        self.assertFalse(pre_report.needs_examples)
        self.assertEqual(pre_report.post_cutoff_technologies, [])
        self.assertIn("spring-boot 3.4.0", pre_report.covered_technologies)

        post_report = evaluate_model_tech_coverage(
            model_id="gemma3:4b",
            model_cutoff=date(2025, 3, 1),
            tech_versions={"spring-boot": {"version": "4.0.0", "release_date": "2025-11-20"}},
            is_local_model=True,
        )
        self.assertTrue(post_report.needs_examples)
        self.assertIn("spring-boot 4.0.0", post_report.post_cutoff_technologies)

        # Unknown model cutoff conservatively triggers example injection
        unknown_report = evaluate_model_tech_coverage(
            model_id="custom-local",
            model_cutoff=None,
            tech_versions={"fastapi": {"version": "0.116.0", "release_date": "2025-04-01"}},
        )
        self.assertTrue(unknown_report.needs_examples)
        self.assertIn("fastapi 0.116.0", unknown_report.uncertain_technologies)

    def test_planning_stage_populates_tech_context_checks_cutoff_and_injects_examples_to_all_agents(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            kdir = str(Path(tmp) / "knowledge")
            repo = str(Path(tmp) / "repo")
            os.makedirs(repo, exist_ok=True)

            # Seed global knowledge cache with a post-cutoff Spring Boot 4.0.0 release & official examples
            save_knowledge(
                KnowledgeEntry(
                    technology="spring-boot",
                    display_name="Spring Boot",
                    ecosystem="jvm",
                    latest_version="4.0.0",
                    release_date="2026-09-01",
                    official_sources=[
                        {"title": "Spring Boot Docs", "url": "https://docs.spring.io/spring-boot/"}
                    ],
                    examples={
                        "spec": "Spring Boot 4.0 requires Jakarta EE 11 and modular starters.",
                        "code": "@SpringBootApplication with Spring Boot 4.0 HTTP Service Clients.",
                        "tests": "Use @SpringBootTest with JUnit 5 Jupiter and MockMvc.",
                        "review": "Reject javax.* imports and verify gradlew wrapper files exist.",
                        "build": "Pin org.springframework.boot plugin to 4.0.0 with gradlew.",
                    },
                ),
                knowledge_dir=kdir,
            )
            save_knowledge(
                KnowledgeEntry(
                    technology="java",
                    display_name="Java",
                    ecosystem="jvm",
                    latest_version="25",
                    lts_version="25",
                    release_date="2025-09-16",
                    recommended_defaults={"supported_versions": ["25", "21"]},
                ),
                knowledge_dir=kdir,
            )
            save_knowledge(
                KnowledgeEntry(
                    technology="gradle",
                    display_name="Gradle",
                    ecosystem="jvm",
                    latest_version="9.0.0",
                    release_date="2026-08-01",
                ),
                knowledge_dir=kdir,
            )

            with (
                mock.patch.dict(os.environ, {KNOWLEDGE_DIR_ENV: kdir}),
                mock.patch.object(config, "KNOWLEDGE_DIR", kdir),
                mock.patch.object(config, "RESEARCHER_WEB_ENABLED", False),
            ):
                orch = Orchestrator(repo_path=repo, allowed_directory=".")
                ctx = TaskContext(
                    task="Create a new Spring Boot app with Gradle",
                    task_name="spring-boot-gradle-app",
                    repo_path=repo,
                    allowed_directory=".",
                )
                # Model cutoff is 2025-03-01 -> predates Spring Boot 4.0.0 (2026-09-01)!
                older_client = _StubModelClient(
                    model="gemma3:4b",
                    cutoff=date(2025, 3, 1),
                    reply='{"is_bootstrap": true, "framework": "Spring Boot", "resolved_params": {"build_tool": "Gradle (Kotlin DSL)", "language": "Java", "java_version": "25", "spring_boot_version": "4.0.0"}, "questions": []}',
                )

                planning = PlanningStage(orch)
                bootstrap_cfg = planning.clarify_task(
                    ctx.task, ctx, client=older_client, interactive=False
                )

                self.assertIsNotNone(bootstrap_cfg)
                self.assertEqual(ctx.tech_context["framework"], "Spring Boot")
                self.assertEqual(ctx.tech_context["framework_version"], "4.0.0")
                self.assertEqual(ctx.tech_context["language"], "Java")
                self.assertEqual(ctx.tech_context["language_version"], "25")
                self.assertIn("gradlew", ctx.tech_context["required_build_files"])
                self.assertIn(
                    "gradle/wrapper/gradle-wrapper.properties",
                    ctx.tech_context["required_build_files"],
                )
                self.assertTrue(ctx.model_coverage["needs_examples"])
                self.assertTrue(ctx.model_coverage["examples_injected"])
                self.assertIn("spring-boot 4.0.0", ctx.model_coverage["post_cutoff_technologies"])

                # Verify ClarifierAgent actually received [Researched Global Knowledge] in its prompt
                self.assertTrue(
                    any("[Researched Global Knowledge" in p for p in older_client.prompts)
                )

                # Verify cutoff check was recorded in research_trace.json
                traces = load_research_traces(repo, ctx.task_name)
                stages = [t["stage"] for t in traces]
                self.assertIn("bootstrap", stages)
                self.assertIn("cutoff_example_injection", stages)

                # Verify role-specific formatting for Planner, Spec, Coder, Verifier, and Reviewer
                for role, expected_snippet in (
                    ("plan", "Jakarta EE 11"),
                    ("spec", "Jakarta EE 11"),
                    ("code", "HTTP Service Clients"),
                    ("tests", "JUnit 5 Jupiter"),
                    ("verify", "Reject javax.* imports"),
                    ("review", "Reject javax.* imports"),
                ):
                    block = format_tech_context_block(ctx, role=role)
                    self.assertIn("[Technology & Build Context]:", block)
                    self.assertIn("gradlew", block)
                    self.assertIn("[Version-Specific Reference Examples", block)
                    self.assertIn(expected_snippet, block)

                # Verify ReviewStage passes tech context & post-cutoff examples to ReviewerAgent
                review_stage = ReviewStage(orch)
                with mock.patch("swainiti.orchestrator.ReviewerAgent") as mock_rev_cls:
                    mock_rev = mock_rev_cls.return_value
                    mock_rev.run.return_value = "APPROVED"
                    mock_rev.is_approved.return_value = True
                    mock_rev.parse_files.return_value = {}

                    review_stage.run_reviewer_step(
                        client=older_client,
                        task_description=ctx.task,
                        spec="Spec",
                        generated_files={"build.gradle.kts": ""},
                        file_blocks={},
                        model_name="GEMMA",
                        task_context=ctx,
                    )
                    reviewer_task_arg = mock_rev.run.call_args[0][0]
                    self.assertIn("[Technology & Build Context]:", reviewer_task_arg)
                    self.assertIn("gradlew", reviewer_task_arg)
                    self.assertIn("Reject javax.* imports", reviewer_task_arg)

                # Verify format_bootstrap_task_description injects role context cleanly
                from swainiti.stages.common import format_bootstrap_task_description

                enriched = format_bootstrap_task_description(
                    ctx.task, ctx.bootstrap_config, task_context=ctx, role="review"
                )
                self.assertIn("[Technology & Build Context]:", enriched)
                self.assertIn("Reject javax.* imports", enriched)

                # Verify TaskContext round-trip preserves all new fields
                restored = TaskContext.from_dict(ctx.to_dict())
                self.assertEqual(restored.tech_context["framework_version"], "4.0.0")
                self.assertTrue(restored.model_coverage["needs_examples"])
                self.assertIn("review", restored.version_examples)
                summary = restored.format_summary()
                self.assertIn("Technology Context:", summary)
                self.assertIn("Model Coverage:", summary)

    def test_pre_cutoff_model_does_not_inject_unnecessary_examples(self):
        ctx = TaskContext(
            task="Create a FastAPI app",
            task_name="fastapi-pre-cutoff",
            repo_path=".",
            bootstrap_config={
                "framework": "FastAPI",
                "language": "Python",
                "package_manager": "uv",
            },
        )
        ctx.tech_context = build_tech_context_from_bootstrap(
            ctx.bootstrap_config,
            {"versions": {"fastapi": {"version": "0.110.0", "release_date": "2024-02-25"}}},
        )
        client = _StubModelClient(model="gemini-4-neon", cutoff=date(2026, 3, 1))
        model_id, cutoff, is_local = get_client_model_info(client)
        coverage = evaluate_model_tech_coverage(
            model_id=model_id,
            model_cutoff=cutoff,
            tech_versions=ctx.tech_context["versions"],
            is_local_model=is_local,
        )
        ctx.model_coverage = coverage.to_dict()
        ctx.version_examples = {"code": "Should NOT be shown"}

        self.assertFalse(coverage.needs_examples)
        block = format_tech_context_block(ctx, role="code")
        self.assertIn("[Technology & Build Context]:", block)
        self.assertIn("pyproject.toml", block)
        self.assertNotIn("Should NOT be shown", block)


if __name__ == "__main__":
    unittest.main()
