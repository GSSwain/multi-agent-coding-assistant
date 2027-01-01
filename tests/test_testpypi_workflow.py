"""Tests validating the opt-in TestPyPI dry-run publishing workflow (#142)."""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "publish-testpypi.yml"
RELEASING_DOC_PATH = REPO_ROOT / "docs" / "releasing.md"
TESTPYPI_LEGACY_URL = "https://test.pypi.org/legacy/"
TESTPYPI_SIMPLE_URL = "https://test.pypi.org/simple/"


def _load_workflow() -> tuple[str, dict[str, Any]]:
    raw = WORKFLOW_PATH.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    return raw, parsed


def _get_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML (YAML 1.1) parses an unquoted top-level `on:` key as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict), (
        f"Expected mapping for workflow triggers, got {type(triggers)}"
    )
    return triggers


class TestTestPyPIWorkflow(unittest.TestCase):
    def test_workflow_file_exists_and_parses_cleanly(self):
        self.assertTrue(WORKFLOW_PATH.is_file(), f"Missing workflow file: {WORKFLOW_PATH}")
        _, workflow = _load_workflow()
        self.assertEqual(workflow.get("name"), "Publish Dry-Run to TestPyPI")
        self.assertIn("jobs", workflow)
        self.assertIsInstance(workflow["jobs"], dict)

    def test_triggers_only_on_manual_workflow_dispatch(self):
        _, workflow = _load_workflow()
        triggers = _get_triggers(workflow)

        self.assertEqual(
            set(triggers.keys()),
            {"workflow_dispatch"},
            "publish-testpypi.yml MUST trigger strictly on workflow_dispatch only",
        )
        for forbidden in ("push", "pull_request", "pull_request_target", "schedule", "release"):
            self.assertNotIn(forbidden, triggers)

        dispatch_cfg = triggers["workflow_dispatch"]
        self.assertIsInstance(dispatch_cfg, dict)
        inputs = dispatch_cfg.get("inputs", {})
        self.assertIn("verify_install", inputs)
        self.assertEqual(inputs["verify_install"].get("type"), "boolean")
        self.assertIs(inputs["verify_install"].get("default"), True)
        self.assertIn("dry_run_only", inputs)
        self.assertEqual(inputs["dry_run_only"].get("type"), "boolean")
        self.assertIs(inputs["dry_run_only"].get("default"), False)

    def test_targets_testpypi_only_and_never_publishes_to_production_pypi(self):
        _, workflow = _load_workflow()
        jobs = workflow["jobs"]
        self.assertIn("publish-testpypi", jobs)

        publish_steps: list[dict[str, Any]] = []
        for job_id, job in jobs.items():
            for step in job.get("steps", []):
                uses = str(step.get("uses", ""))
                if "gh-action-pypi-publish" in uses:
                    publish_steps.append({"job_id": job_id, "step": step})

        self.assertEqual(
            len(publish_steps),
            1,
            "Expected exactly one pypa/gh-action-pypi-publish step",
        )
        pub_entry = publish_steps[0]
        self.assertEqual(pub_entry["job_id"], "publish-testpypi")

        step = pub_entry["step"]
        self.assertRegex(
            str(step["uses"]),
            r"^pypa/gh-action-pypi-publish@(?:release/v\d+|v\d+(?:\.\d+)*|[0-9a-f]{40})$",
        )
        with_cfg = step.get("with", {})
        self.assertEqual(with_cfg.get("repository-url"), TESTPYPI_LEGACY_URL)
        self.assertIs(with_cfg.get("skip-existing"), True)
        # Ensure OIDC Trusted Publishing is used (no API token password input).
        self.assertNotIn("password", with_cfg)

        # Ensure upload.pypi.org is never configured as a publish URL or env value anywhere.
        for job in jobs.values():
            for job_step in job.get("steps", []):
                step_with = job_step.get("with", {}) or {}
                for val in step_with.values():
                    self.assertNotIn("upload.pypi.org", str(val))
                step_env = job_step.get("env", {}) or {}
                for val in step_env.values():
                    self.assertNotIn("upload.pypi.org", str(val))

        # Verify explicit runtime guardrail asserts TestPyPI URL and rejects upload.pypi.org.
        publish_runs = "\n".join(
            str(s.get("run", "")) for s in jobs["publish-testpypi"].get("steps", [])
        )
        self.assertIn(TESTPYPI_LEGACY_URL, publish_runs)
        self.assertIn("upload.pypi.org", publish_runs)

    def test_least_privilege_permissions_and_oidc_scoping(self):
        _, workflow = _load_workflow()

        # Top-level must explicitly declare read-only contents permission.
        self.assertEqual(workflow.get("permissions"), {"contents": "read"})

        jobs = workflow["jobs"]
        self.assertEqual(
            set(jobs.keys()),
            {"build-dist", "publish-testpypi", "smoke-test-testpypi"},
        )

        # build-dist and smoke-test-testpypi MUST NOT have id-token: write.
        for non_publish_job in ("build-dist", "smoke-test-testpypi"):
            perms = jobs[non_publish_job].get("permissions")
            self.assertEqual(perms, {"contents": "read"})
            self.assertNotIn("id-token", perms)

        # publish-testpypi MUST scope id-token: write with environment: testpypi.
        publish_job = jobs["publish-testpypi"]
        self.assertEqual(
            publish_job.get("permissions"),
            {"id-token": "write", "contents": "read"},
        )
        env_cfg = publish_job.get("environment")
        self.assertIsInstance(env_cfg, dict)
        self.assertEqual(env_cfg.get("name"), "testpypi")
        self.assertEqual(env_cfg.get("url"), "https://test.pypi.org/p/swainiti")
        self.assertEqual(publish_job.get("needs"), "build-dist")
        self.assertIn("inputs.dry_run_only != true", str(publish_job.get("if", "")))

        # smoke-test-testpypi must depend on both build-dist and publish-testpypi
        # and install from TestPyPI simple index.
        smoke_job = jobs["smoke-test-testpypi"]
        self.assertEqual(smoke_job.get("needs"), ["build-dist", "publish-testpypi"])
        self.assertIn("inputs.dry_run_only != true", str(smoke_job.get("if", "")))
        self.assertIn("inputs.verify_install == true", str(smoke_job.get("if", "")))
        smoke_yaml_slice = yaml.safe_dump(smoke_job)
        self.assertIn(TESTPYPI_SIMPLE_URL, smoke_yaml_slice)
        self.assertIn("https://pypi.org/simple", smoke_yaml_slice)

    def test_no_unsafe_input_interpolation_in_run_scripts(self):
        _, workflow = _load_workflow()
        unsafe_pattern = re.compile(r"\$\{\{\s*(inputs|github\.event\.inputs)\.")

        for job_id, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                run_script = step.get("run")
                if not run_script:
                    continue
                self.assertIsNone(
                    unsafe_pattern.search(str(run_script)),
                    f"Unsafe inputs interpolation in run script of job '{job_id}' step '{step.get('name')}'",
                )

    def test_pinned_action_versions_match_repo_conventions(self):
        _, workflow = _load_workflow()
        expected_pin_patterns = {
            "actions/checkout": r"^actions/checkout@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$",
            "astral-sh/setup-uv": r"^astral-sh/setup-uv@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$",
            "actions/upload-artifact": r"^actions/upload-artifact@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$",
            "actions/download-artifact": r"^actions/download-artifact@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})$",
            "pypa/gh-action-pypi-publish": r"^pypa/gh-action-pypi-publish@(?:release/v\d+|v\d+(?:\.\d+)*|[0-9a-f]{40})$",
        }

        seen_actions: set[str] = set()
        for job in workflow["jobs"].values():
            for step in job.get("steps", []):
                uses = step.get("uses")
                if not uses:
                    continue
                uses_str = str(uses)
                action_name = uses_str.split("@", 1)[0]
                self.assertIn(action_name, expected_pin_patterns, f"Unexpected action: {uses}")
                self.assertRegex(uses_str, expected_pin_patterns[action_name])
                seen_actions.add(action_name)

        self.assertEqual(seen_actions, set(expected_pin_patterns.keys()))

    def test_releasing_doc_documents_three_stage_ladder_and_deferred_pypi(self):
        self.assertTrue(RELEASING_DOC_PATH.is_file(), f"Missing doc: {RELEASING_DOC_PATH}")
        doc = RELEASING_DOC_PATH.read_text(encoding="utf-8")
        self.assertIn("uv run poe wheel-test", doc)
        self.assertIn(".github/workflows/release.yml", doc)
        self.assertIn(".github/workflows/publish-testpypi.yml", doc)
        self.assertIn("testpypi", doc)
        self.assertIn(TESTPYPI_LEGACY_URL, doc)
        self.assertIn("v1.0.0", doc)


if __name__ == "__main__":
    unittest.main()
