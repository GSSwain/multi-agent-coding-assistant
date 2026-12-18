"""Unit tests for Issue #96: environment-aware & manifest-grounded Researcher across stacks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

from maca import maca_config as config
from maca.agents.research_registry import lookup_manifest_artifacts
from maca.agents.researcher import ResearcherAgent
from maca.toolchain_probe import (
    clear_toolchain_cache,
    extract_declared_artifacts,
    extract_manifest_files,
    probe_local_toolchain,
)
from maca.tools.web_access import WebAccessTool, is_authoritative_url


class TestToolchainProbeAndManifestExtraction(unittest.TestCase):
    def setUp(self):
        clear_toolchain_cache()
        self.old_mock = config.MOCK_GEMMA_FALLBACK
        config.MOCK_GEMMA_FALLBACK = False

    def tearDown(self):
        clear_toolchain_cache()
        config.MOCK_GEMMA_FALLBACK = self.old_mock

    def test_extract_declared_artifacts_across_all_supported_ecosystems(self):
        files = {
            "build.gradle.kts": (
                "plugins {\n"
                '    id("org.springframework.boot") version "3.2.4"\n'
                '    id("io.spring.dependency-management") version "1.1.4"\n'
                "}\n"
                'dependencies { implementation("com.h2database:h2:2.2.224") }\n'
            ),
            "pom.xml": (
                "<project><parent>"
                "<groupId>org.springframework.boot</groupId>"
                "<artifactId>spring-boot-starter-parent</artifactId>"
                "<version>3.2.4</version>"
                "</parent></project>"
            ),
            "pyproject.toml": (
                '[project]\nname = "demo"\nversion = "0.1.0"\n'
                'dependencies = ["fastapi>=0.100.0", "sqlalchemy>=2.0.0"]\n'
            ),
            "package.json": '{"dependencies": {"next": "^15.1.0", "react": "19.0.0"}}',
            "go.mod": "module example.com/app\n\ngo 1.24\n\nrequire github.com/google/uuid v1.6.0\n",
            "Cargo.toml": '[dependencies]\nserde = "1.0.210"\ntokio = { version = "1.40.0" }\n',
            "src/Main.java": "class Main {}",
        }
        manifests = extract_manifest_files(files, max_chars=8000)
        self.assertNotIn("src/Main.java", manifests)
        self.assertIn("build.gradle.kts", manifests)
        self.assertIn("pyproject.toml", manifests)

        artifacts = extract_declared_artifacts(manifests)
        by_key = {(a["ecosystem"], a["name"]): a["version"] for a in artifacts}
        self.assertEqual(by_key[("gradle_plugin", "org.springframework.boot")], "3.2.4")
        self.assertEqual(by_key[("gradle_plugin", "io.spring.dependency-management")], "1.1.4")
        self.assertEqual(by_key[("maven", "com.h2database:h2")], "2.2.224")
        self.assertEqual(
            by_key[("maven", "org.springframework.boot:spring-boot-starter-parent")], "3.2.4"
        )
        self.assertEqual(by_key[("pypi", "fastapi")], "0.100.0")
        self.assertEqual(by_key[("npm", "next")], "15.1.0")
        self.assertEqual(by_key[("go_proxy", "github.com/google/uuid")], "1.6.0")
        self.assertEqual(by_key[("crates", "serde")], "1.0.210")
        self.assertEqual(by_key[("crates", "tokio")], "1.40.0")

    def test_probe_local_toolchain_caches_and_skips_in_mock_mode(self):
        fake_proc = mock.MagicMock(stdout="Gradle 9.0.0\nBuild time: 2025\n", stderr="")
        with (
            mock.patch("maca.toolchain_probe._find_binary", return_value="/usr/bin/gradle"),
            mock.patch("maca.toolchain_probe.subprocess.run", return_value=fake_proc) as run_mock,
        ):
            res1 = probe_local_toolchain(["build.gradle.kts"])
            res2 = probe_local_toolchain(["gradle"])
        self.assertEqual(res1["gradle"], "Gradle 9.0.0")
        self.assertEqual(res2["gradle"], "Gradle 9.0.0")
        # Each probed binary runs once and is served from cache afterwards
        self.assertEqual(run_mock.call_count, 3)  # java, gradle, mvn

        config.MOCK_GEMMA_FALLBACK = True
        self.assertEqual(probe_local_toolchain(["build.gradle.kts"]), {})


class TestManifestRegistryLookupAndResearcherIntegration(unittest.TestCase):
    def setUp(self):
        clear_toolchain_cache()
        self.old_mock = config.MOCK_GEMMA_FALLBACK
        config.MOCK_GEMMA_FALLBACK = False

    def tearDown(self):
        clear_toolchain_cache()
        config.MOCK_GEMMA_FALLBACK = self.old_mock

    def test_gradle_plugin_portal_domain_is_authoritative_and_resolves_same_major(self):
        self.assertTrue(
            is_authoritative_url(
                "https://plugins.gradle.org/m2/io/spring/dependency-management/"
                "io.spring.dependency-management.gradle.plugin/maven-metadata.xml"
            )
        )

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "org.springframework.boot.gradle.plugin" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<metadata><versioning><versions>"
                        "<version>3.2.4</version><version>3.5.7</version>"
                        "<version>4.0.0-M1</version><version>4.2.1</version>"
                        "</versions><lastUpdated>20261201000000</lastUpdated></versioning></metadata>"
                    ),
                )
            if "io.spring.dependency-management.gradle.plugin" in url:
                return httpx.Response(
                    200,
                    text=(
                        "<metadata><versioning><versions>"
                        "<version>1.1.4</version><version>1.1.7</version>"
                        "</versions><lastUpdated>20261115000000</lastUpdated></versioning></metadata>"
                    ),
                )
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        try:
            tool = WebAccessTool(interactive=False, http_client=client)
            sources = lookup_manifest_artifacts(
                [
                    {
                        "ecosystem": "gradle_plugin",
                        "name": "org.springframework.boot",
                        "version": "3.2.4",
                    },
                    {
                        "ecosystem": "gradle_plugin",
                        "name": "io.spring.dependency-management",
                        "version": "1.1.4",
                    },
                ],
                web_enabled=True,
                web_tool=tool,
            )
        finally:
            client.close()

        self.assertEqual(len(sources), 2)
        boot_src = next(s for s in sources if "org.springframework.boot" in s["title"])
        dep_src = next(s for s in sources if "io.spring.dependency-management" in s["title"])
        self.assertEqual(boot_src["version"], "3.5.7")
        self.assertIn("declared: 3.2.4", boot_src["title"])
        self.assertIn("latest 3.x: 3.5.7", boot_src["title"])
        self.assertIn("latest: 4.2.1", boot_src["title"])
        self.assertEqual(dep_src["version"], "1.1.7")
        self.assertIn("declared: 1.1.4", dep_src["title"])

    def test_researcher_injects_local_toolchain_and_staged_manifest_into_prompt(self):
        captured_prompts: list[str] = []

        class CapturingClient:
            model = "fake-gemma"

            def generate(self, prompt: str, system_instruction: str = "", **kwargs: Any) -> str:
                captured_prompts.append(prompt)
                return "- Upgrade declared plugins to match installed Gradle 9.0.0."

        with tempfile.TemporaryDirectory() as tmp:
            staging = Path(tmp) / ".maca" / "demo-java" / "staging"
            staging.mkdir(parents=True)
            (staging / "build.gradle.kts").write_text(
                'plugins {\n    id("org.springframework.boot") version "3.2.4"\n'
                '    id("io.spring.dependency-management") version "1.1.4"\n}\n',
                encoding="utf-8",
            )
            researcher = ResearcherAgent(CapturingClient(), repo_path=tmp)
            with (
                mock.patch(
                    "maca.agents.researcher.probe_local_toolchain",
                    return_value={"gradle": "Gradle 9.0.0", "java": 'openjdk version "21.0.9"'},
                ),
                mock.patch(
                    "maca.agents.researcher.lookup_manifest_artifacts",
                    return_value=[
                        {
                            "title": "io.spring.dependency-management (gradle_plugin registry — declared: 1.1.4, latest: 1.1.7)",
                            "url": "https://plugins.gradle.org/m2/io/spring/dependency-management/io.spring.dependency-management.gradle.plugin/maven-metadata.xml",
                            "domain": "plugins.gradle.org",
                            "technology": "io.spring.dependency-management",
                            "version": "1.1.7",
                        }
                    ],
                ),
            ):
                trace = researcher.research(
                    query="Resolve Gradle compileJava LenientConfiguration error",
                    caller_agent="SpecCoder",
                    stage="coding_fix_retry",
                    task_name="demo-java",
                    web_enabled=False,
                )

        self.assertEqual(len(captured_prompts), 1)
        prompt = captured_prompts[0]
        self.assertIn("Local Host Toolchain", prompt)
        self.assertIn("Gradle 9.0.0", prompt)
        self.assertIn("Active Build/Dependency Manifests", prompt)
        self.assertIn('id("io.spring.dependency-management") version "1.1.4"', prompt)
        self.assertIn("1.1.7", prompt)
        self.assertTrue(any("1.1.7" in s.get("title", "") for s in trace.sources))


if __name__ == "__main__":
    unittest.main()
