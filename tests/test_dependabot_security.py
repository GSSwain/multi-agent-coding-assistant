"""Tests validating Dependabot config, auto-approve workflow, and SECURITY.md (#139)."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPENDABOT_PATH = REPO_ROOT / ".github" / "dependabot.yml"
AUTO_APPROVE_PATH = REPO_ROOT / ".github" / "workflows" / "dependabot-auto-approve.yml"
SECURITY_MD_PATH = REPO_ROOT / "SECURITY.md"


def _load_yaml(path: Path) -> tuple[str, dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict), f"Expected YAML mapping in {path}"
    return raw, parsed


def _get_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML (YAML 1.1) parses an unquoted top-level `on:` key as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict), (
        f"Expected mapping for workflow triggers, got {type(triggers)}"
    )
    return triggers


class TestDependabotAndSecurityPolicy(unittest.TestCase):
    def test_dependabot_config_covers_uv_and_github_actions(self) -> None:
        self.assertTrue(DEPENDABOT_PATH.is_file(), f"Missing {DEPENDABOT_PATH}")
        _, config = _load_yaml(DEPENDABOT_PATH)
        self.assertEqual(config.get("version"), 2)

        updates = config.get("updates")
        self.assertIsInstance(updates, list)
        ecosystems = {entry.get("package-ecosystem") for entry in updates}
        self.assertIn("uv", ecosystems)
        self.assertIn("github-actions", ecosystems)
        for entry in updates:
            self.assertEqual(entry.get("directory"), "/")
            self.assertEqual(entry.get("schedule", {}).get("interval"), "weekly")

    def test_auto_approve_workflow_uses_safe_workflow_run(self) -> None:
        self.assertTrue(AUTO_APPROVE_PATH.is_file(), f"Missing {AUTO_APPROVE_PATH}")
        raw, workflow = _load_yaml(AUTO_APPROVE_PATH)

        triggers = _get_triggers(workflow)
        self.assertEqual(set(triggers.keys()), {"workflow_run"})
        self.assertNotIn("pull_request_target", triggers)
        self.assertEqual(triggers["workflow_run"].get("workflows"), ["CI - Linux"])
        self.assertEqual(triggers["workflow_run"].get("types"), ["completed"])

        self.assertEqual(
            workflow.get("permissions"),
            {
                "actions": "read",
                "contents": "read",
                "pull-requests": "write",
            },
        )

        # Must never check out untrusted PR code.
        self.assertNotIn("actions/checkout", raw)

        job = workflow["jobs"]["auto-approve"]
        condition = str(job.get("if", ""))
        self.assertIn("github.event.workflow_run.event == 'pull_request'", condition)
        self.assertIn("github.event.workflow_run.conclusion == 'success'", condition)
        self.assertIn("github.event.workflow_run.actor.login == 'dependabot[bot]'", condition)

        steps = job["steps"]
        download_step = next(
            s for s in steps if str(s.get("uses", "")).startswith("actions/download-artifact@")
        )
        self.assertEqual(download_step["with"].get("name"), "coverage-ubuntu-latest")

        verify_step = steps[-1]
        self.assertIn("env", verify_step)
        run_script = str(verify_step.get("run", ""))
        # Ensure GitHub expressions are not interpolated directly into shell code.
        self.assertNotIn("${{", run_script)
        self.assertIn("totals.percent_covered", run_script)
        self.assertIn("c > 80.0", run_script)
        self.assertIn("dependabot[bot]", run_script)
        self.assertIn("LIVE_SHA", run_script)
        self.assertIn("EXPECTED_SHA", run_script)
        self.assertIn("gh pr review", run_script)
        self.assertIn("--approve", run_script)

    def test_security_md_policy_links_pvr_and_security_docs(self) -> None:
        self.assertTrue(SECURITY_MD_PATH.is_file(), f"Missing {SECURITY_MD_PATH}")
        content = SECURITY_MD_PATH.read_text(encoding="utf-8")
        self.assertIn("security/advisories/new", content)
        self.assertIn("docs/security.md", content)
        self.assertIn("alpha", content.lower())


if __name__ == "__main__":
    unittest.main()
