"""Unit tests validating CHANGELOG.md and .github/workflows/release.yml (#141)."""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANGELOG_PATH = REPO_ROOT / "CHANGELOG.md"
RELEASE_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "release.yml"
CONTRIBUTING_PATH = REPO_ROOT / "CONTRIBUTING.md"


def _load_release_workflow() -> tuple[str, dict[str, Any]]:
    raw = RELEASE_WORKFLOW_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return raw, parsed


def _workflow_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML 1.1 loads unquoted `on:` as boolean True.
    triggers = workflow.get("on")
    if triggers is None:
        triggers = workflow.get(True)
    assert isinstance(triggers, dict)
    return triggers


class TestChangelog(unittest.TestCase):
    def test_changelog_follows_keep_a_changelog_and_semver(self):
        self.assertTrue(CHANGELOG_PATH.is_file(), "CHANGELOG.md must exist at repo root")
        text = CHANGELOG_PATH.read_text(encoding="utf-8")

        self.assertIn("# Changelog", text)
        self.assertIn("https://keepachangelog.com/en/1.1.0/", text)
        self.assertIn("https://semver.org/spec/v2.0.0.html", text)
        self.assertIn("## [Unreleased]", text)
        self.assertIn("### Added", text)
        self.assertIn("### Security", text)

    def test_changelog_documents_key_shipped_capabilities(self):
        text = CHANGELOG_PATH.read_text(encoding="utf-8")
        expected_topics = [
            "ADK",
            "--model local",
            "Gemma 4",
            "Qwen",
            "Phi-4",
            "Brownfield",
            "TaskDAG",
            "OWASP Top 10 for LLM Applications (2026)",
            "model_backend",
            "Dev Web UI",
            "SHA256SUMS.txt",
            "draft GitHub Release",
        ]
        for topic in expected_topics:
            self.assertIn(topic, text, f"CHANGELOG.md should document '{topic}'")


class TestReleaseWorkflow(unittest.TestCase):
    def test_workflow_parses_and_declares_expected_triggers(self):
        self.assertTrue(
            RELEASE_WORKFLOW_PATH.is_file(),
            ".github/workflows/release.yml must exist",
        )
        _, workflow = _load_release_workflow()

        self.assertEqual(workflow.get("name"), "Draft GitHub Release (Wheel & Sdist)")

        triggers = _workflow_triggers(workflow)
        self.assertIn("workflow_dispatch", triggers)
        self.assertIn("push", triggers)

        dispatch_inputs = triggers["workflow_dispatch"]["inputs"]
        self.assertIn("tag", dispatch_inputs)
        self.assertTrue(dispatch_inputs["tag"].get("required"))
        self.assertEqual(dispatch_inputs["tag"].get("type"), "string")

        self.assertIn("prerelease", dispatch_inputs)
        self.assertEqual(dispatch_inputs["prerelease"].get("type"), "boolean")
        self.assertIs(dispatch_inputs["prerelease"].get("default"), True)

        self.assertEqual(triggers["push"].get("tags"), ["v*"])

    def test_least_privilege_permissions(self):
        _, workflow = _load_release_workflow()

        self.assertEqual(workflow.get("permissions"), {"contents": "read"})

        jobs = workflow["jobs"]
        self.assertEqual(set(jobs.keys()), {"build-and-verify", "draft-release"})

        build_job = jobs["build-and-verify"]
        release_job = jobs["draft-release"]

        self.assertEqual(build_job.get("permissions"), {"contents": "read"})
        self.assertEqual(release_job.get("permissions"), {"contents": "write"})
        self.assertEqual(release_job.get("needs"), "build-and-verify")

    def test_pinned_action_versions_and_build_smoke_test(self):
        raw, workflow = _load_release_workflow()
        jobs = workflow["jobs"]

        build_steps = jobs["build-and-verify"]["steps"]
        release_steps = jobs["draft-release"]["steps"]

        used_actions = [
            str(step["uses"]) for step in (*build_steps, *release_steps) if "uses" in step
        ]
        expected_action_patterns = {
            "actions/checkout": r"^actions/checkout@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$",
            "astral-sh/setup-uv": r"^astral-sh/setup-uv@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$",
            "actions/upload-artifact": r"^actions/upload-artifact@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$",
            "actions/download-artifact": r"^actions/download-artifact@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$",
        }
        for action_name, pattern in expected_action_patterns.items():
            matched = [u for u in used_actions if u.startswith(f"{action_name}@")]
            self.assertTrue(matched, f"Expected workflow to use '{action_name}'")
            for uses in matched:
                self.assertRegex(uses, pattern)

        build_runs = "\n".join(step.get("run", "") for step in build_steps)
        self.assertIn("uv sync --locked", build_runs)
        self.assertIn("uv run --no-sync poe check", build_runs)
        self.assertIn("uv build --out-dir dist", build_runs)
        self.assertIn("uv venv", build_runs)
        self.assertIn("uv pip install", build_runs)
        self.assertIn("--help", build_runs)
        self.assertIn("import swainiti", build_runs)
        self.assertIn("sha256sum", build_runs)
        self.assertIn("SHA256SUMS.txt", build_runs)

        # Artifact name must match between upload and download
        upload_step = next(
            step
            for step in build_steps
            if str(step.get("uses", "")).startswith("actions/upload-artifact@")
        )
        download_step = next(
            step
            for step in release_steps
            if str(step.get("uses", "")).startswith("actions/download-artifact@")
        )
        self.assertEqual(upload_step["with"]["name"], "release-dist")
        self.assertEqual(download_step["with"]["name"], "release-dist")
        self.assertIn("dist/*.whl", raw)
        self.assertIn("dist/*.tar.gz", raw)
        self.assertIn("dist/SHA256SUMS.txt", raw)

    def test_draft_release_flags_and_checksum_verification(self):
        _, workflow = _load_release_workflow()
        release_steps = workflow["jobs"]["draft-release"]["steps"]
        release_step = next(step for step in release_steps if "run" in step)
        script = release_step["run"]

        self.assertIn("gh release create", script)
        self.assertIn("--draft", script)
        self.assertIn("--generate-notes", script)
        self.assertIn("--prerelease", script)
        self.assertIn("sha256sum -c SHA256SUMS.txt", script)
        self.assertIn("already published; refusing to overwrite", script)

        # Inputs are passed strictly via env:
        env = release_step.get("env", {})
        self.assertEqual(env.get("INPUT_TAG"), "${{ inputs.tag }}")
        self.assertEqual(env.get("INPUT_PRERELEASE"), "${{ inputs.prerelease }}")

    def test_zero_pypi_upload_references(self):
        raw, _ = _load_release_workflow()
        lowered = raw.lower()
        forbidden = [
            "pypi.org",
            "test.pypi.org",
            "twine",
            "uv publish",
            "gh-action-pypi-publish",
            "id-token",
        ]
        for token in forbidden:
            self.assertNotIn(
                token,
                lowered,
                f"Draft release workflow must not reference '{token}'",
            )

    def test_no_direct_inputs_interpolation_in_run_scripts(self):
        _, workflow = _load_release_workflow()
        unsafe_pattern = re.compile(r"\$\{\{\s*(?:github\.event\.)?inputs\.")

        for job_name, job in workflow["jobs"].items():
            for idx, step in enumerate(job.get("steps", [])):
                run_script = step.get("run", "")
                self.assertIsNone(
                    unsafe_pattern.search(run_script),
                    f"Job '{job_name}' step #{idx} interpolates inputs.* directly in run:",
                )

    def test_tag_validation_regex_accepts_semver_and_rejects_malformed(self):
        raw, _ = _load_release_workflow()
        match = re.search(r'"\$TAG" =~ (\^v\S+\$)', raw)
        self.assertIsNotNone(match, "Expected strict SemVer tag validation regex in release.yml")
        assert match is not None
        tag_regex = re.compile(match.group(1))

        for valid in ("v0.1.0", "v1.0.0", "v1.0.0-rc1", "v1.0.0-alpha.1", "v2.3.4-beta-2"):
            self.assertIsNotNone(tag_regex.match(valid), f"Expected valid tag '{valid}'")

        for invalid in (
            "",
            "1.0.0",
            "v1.0",
            "v1.0.0; rm -rf /",
            "v1.0.0 $(whoami)",
            "v1.0.0/../../etc",
            "v1.0.0-",
            "release-1.0.0",
        ):
            self.assertIsNone(tag_regex.match(invalid), f"Expected invalid tag '{invalid}'")

    def test_contributing_documents_draft_release_and_changelog(self):
        text = CONTRIBUTING_PATH.read_text(encoding="utf-8")
        self.assertIn("CHANGELOG.md", text)
        self.assertIn(".github/workflows/release.yml", text)
        self.assertIn("draft", text.lower())


if __name__ == "__main__":
    unittest.main()
