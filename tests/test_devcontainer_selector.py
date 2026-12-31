"""Unit tests for LLM-assisted + deterministic Dev Container image selection."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from swainiti.devcontainer_selector import (
    heuristic_select_devcontainer_image,
    is_allowed_devcontainer_image,
    select_devcontainer_image,
)


class _FakeResponse:
    def __init__(self, payload: dict, status: int = 200):
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args) -> bool:
        return False


class TestDevContainerSelector(unittest.TestCase):
    def test_supply_chain_image_allowlist(self) -> None:
        self.assertTrue(is_allowed_devcontainer_image("gradle:jdk25"))
        self.assertTrue(is_allowed_devcontainer_image("maven:3-eclipse-temurin-17"))
        self.assertTrue(is_allowed_devcontainer_image("mcr.microsoft.com/dotnet/sdk:9.0"))
        self.assertTrue(is_allowed_devcontainer_image("mcr.microsoft.com/devcontainers/java:21"))
        self.assertTrue(is_allowed_devcontainer_image("node:22-bookworm-slim"))

        # Untrusted repos, missing tags, digests, whitespace, or shell chars are rejected.
        self.assertFalse(is_allowed_devcontainer_image("eviluser/gradle:jdk25"))
        self.assertFalse(is_allowed_devcontainer_image("gradle"))
        self.assertFalse(is_allowed_devcontainer_image("gradle:jdk25;rm -rf /"))
        self.assertFalse(is_allowed_devcontainer_image("node:22@sha256:deadbeef"))
        self.assertFalse(is_allowed_devcontainer_image(""))

    def test_override_and_explicit_presets_bypass_llm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            with mock.patch("swainiti.devcontainer_selector._open_local_url") as mock_open:
                sel_override = select_devcontainer_image(
                    ws, override_image="custom.registry/team/dev:1.0"
                )
                self.assertEqual(sel_override.image, "custom.registry/team/dev:1.0")
                self.assertEqual(sel_override.source, "override")

                sel_preset = select_devcontainer_image(ws, stack="dotnet")
                self.assertEqual(sel_preset.image, "mcr.microsoft.com/dotnet/sdk:9.0")
                self.assertEqual(sel_preset.source, "preset")

                mock_open.assert_not_called()

    def test_llm_selection_honors_allowlisted_version_specific_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "pom.xml").write_text(
                "<project><properties><java.version>11</java.version></properties></project>",
                encoding="utf-8",
            )

            def fake_open(req, timeout=5.0):
                if req.full_url.endswith("/api/tags"):
                    return _FakeResponse({"models": [{"name": "phi4-mini:3.8b", "size": 2500}]})
                return _FakeResponse(
                    {
                        "response": json.dumps(
                            {
                                "image": "maven:3-eclipse-temurin-11",
                                "stack": "maven",
                                "reason": "pom.xml pins Java 11.",
                            }
                        )
                    }
                )

            with mock.patch(
                "swainiti.devcontainer_selector._open_local_url", side_effect=fake_open
            ):
                sel = select_devcontainer_image(ws, prompt="Add endpoint", use_llm=True)

            self.assertEqual(sel.image, "maven:3-eclipse-temurin-11")
            self.assertEqual(sel.source, "llm")
            self.assertIn("Java 11", sel.reason)

    def test_untrusted_llm_image_falls_back_to_heuristic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "package.json").write_text('{"name":"demo"}', encoding="utf-8")

            def fake_open(req, timeout=5.0):
                if req.full_url.endswith("/api/tags"):
                    return _FakeResponse({"models": [{"name": "phi4-mini:3.8b", "size": 2500}]})
                return _FakeResponse(
                    {
                        "response": json.dumps(
                            {
                                "image": "randomuser/backdoored-node:22",
                                "stack": "node",
                                "reason": "untrusted",
                            }
                        )
                    }
                )

            with mock.patch(
                "swainiti.devcontainer_selector._open_local_url", side_effect=fake_open
            ):
                sel = select_devcontainer_image(ws, use_llm=True)

            self.assertEqual(sel.image, "node:22-bookworm-slim")
            self.assertEqual(sel.source, "heuristic")

    def test_offline_ollama_falls_back_to_heuristics_across_stacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            with mock.patch(
                "swainiti.devcontainer_selector._open_local_url", side_effect=OSError("offline")
            ):
                sel = select_devcontainer_image(
                    ws, prompt="Build a .NET 9 C# Web API", use_llm=True
                )
            self.assertEqual(sel.image, "mcr.microsoft.com/dotnet/sdk:9.0")
            self.assertEqual(sel.source, "heuristic")

            (ws / "build.gradle.kts").write_text("plugins { java }", encoding="utf-8")
            self.assertEqual(heuristic_select_devcontainer_image(ws).image, "gradle:jdk25")


if __name__ == "__main__":
    unittest.main()
