"""Tests for Swainiti's Google ADK 2 Workflow, App discovery, HITL flows, and SQLite tracing."""

import contextlib
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

from google.adk.apps import App
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.workflow import Workflow

from swainiti import swainiti_config as config
from swainiti.adk_workflow import create_swainiti_workflow
from swainiti.orchestrator import Orchestrator
from swainiti.permissions import PERMISSIONS_FILE_ENV, has_workspace_permission
from tests.fake_llm import patch_fake_llm


class TestAdk2WorkflowAndHitl(unittest.TestCase):
    def setUp(self):
        self.old_researcher = config.RESEARCHER_MODE
        self.old_perm_env = os.environ.get(PERMISSIONS_FILE_ENV)
        config.RESEARCHER_MODE = "off"
        self._fake_ctx = patch_fake_llm()
        self._fake_ctx.__enter__()

    def tearDown(self):
        self._fake_ctx.__exit__(None, None, None)
        config.RESEARCHER_MODE = self.old_researcher
        if self.old_perm_env is None:
            os.environ.pop(PERMISSIONS_FILE_ENV, None)
        else:
            os.environ[PERMISSIONS_FILE_ENV] = self.old_perm_env

    def test_adk_agent_loader_discovers_swainiti_app_and_workflow(self):
        loader = AgentLoader("src")
        loaded = loader.load_agent("swainiti")
        self.assertIsInstance(loaded, App)
        self.assertEqual(loaded.name, "swainiti")
        self.assertIsInstance(loaded.root_agent, Workflow)
        self.assertTrue(loaded.resumability_config.is_resumable)

    def test_workflow_contains_expected_graph_edges(self):
        wf = create_swainiti_workflow()
        self.assertGreaterEqual(len(wf.edges), 15)
        edge_pairs = {(e.from_node.name, e.to_node.name, e.route) for e in wf.edges}
        self.assertIn(("verify_completion", "coder", "nudge"), edge_pairs)
        self.assertIn(("reviewer", "coder_revision", "revise"), edge_pairs)
        self.assertIn(("spec_approval_hitl", "coder", "approved"), edge_pairs)
        self.assertIn(("spec_approval_hitl", "promote_and_finalize", "cancelled"), edge_pairs)

    def test_simple_workflow_creates_sqlite_sessions_and_otel_traces(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)
            result = orch.run_task(
                "Create a simple greeting function in greet.py",
                model_override="gemma",
                skip_permission_gate=True,
                interactive=False,
            )
            self.assertEqual(result.status, "completed")
            self.assertEqual(result.complexity, "SIMPLE")
            self.assertTrue(result.is_approved)
            self.assertTrue(os.path.exists(os.path.join(tmpdir, ".swainiti", "adk_sessions.db")))

            traces_db = os.path.join(tmpdir, ".swainiti", "traces.db")
            self.assertTrue(os.path.exists(traces_db))
            with contextlib.closing(sqlite3.connect(traces_db)) as conn:
                tables = [
                    r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
                ]
                self.assertTrue(len(tables) >= 1)

    def test_hitl_workspace_permission_grant_and_deny(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            perm_file = os.path.join(tmpdir, ".swainiti", "perms.json")
            os.environ[PERMISSIONS_FILE_ENV] = perm_file
            orch = Orchestrator(repo_path=tmpdir)

            # Deny first
            denied = orch.run_task(
                "Create a helper in helper.py",
                model_override="gemma",
                skip_permission_gate=False,
                interactive=False,
                hitl_handler=lambda kind, _msg, _payload: "n",
            )
            self.assertEqual(denied.status, "permission_denied")
            self.assertTrue(denied.permission_denied)
            self.assertEqual([h["kind"] for h in denied.hitl_interrupts], ["workspace_permission"])
            self.assertFalse(has_workspace_permission(tmpdir, perm_file))

            # Approve next
            approved = orch.run_task(
                "Create a helper in helper.py",
                model_override="gemma",
                skip_permission_gate=False,
                interactive=False,
                hitl_handler=lambda kind, _msg, _payload: "y",
            )
            self.assertEqual(approved.status, "completed")
            self.assertTrue(has_workspace_permission(tmpdir, perm_file))

    def test_hitl_spec_approval_and_cancellation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)

            cancelled = orch.run_task(
                "Build a Flask REST API with SQL database integration in app.py",
                model_override="gemma",
                skip_permission_gate=True,
                interactive=False,
                auto_approve_spec=False,
                hitl_handler=lambda kind, _msg, _payload: "/cancel",
            )
            self.assertEqual(cancelled.status, "cancelled")
            self.assertTrue(cancelled.cancelled)
            self.assertEqual([h["kind"] for h in cancelled.hitl_interrupts], ["spec_approval"])

            approved = orch.run_task(
                "Build a Flask REST API with SQL database integration in app.py",
                model_override="gemma",
                skip_permission_gate=True,
                interactive=False,
                auto_approve_spec=False,
                hitl_handler=lambda kind, _msg, _payload: "",
            )
            self.assertEqual(approved.status, "completed")
            self.assertTrue(approved.is_approved)
            self.assertEqual([h["kind"] for h in approved.hitl_interrupts], ["spec_approval"])

    def test_cyclic_verify_and_review_edges_loop_until_approved(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)

            verify_calls = {"count": 0}

            def fake_verify(*_args, **_kwargs):
                verify_calls["count"] += 1
                if verify_calls["count"] == 1:
                    return False, "Missing docstring in greet.py"
                return True, "COMPLETE"

            review_calls = {"count": 0}

            def fake_review_step(**_kwargs):
                review_calls["count"] += 1
                if review_calls["count"] == 1:
                    return "Needs type annotations", False, {}
                return "APPROVED", True, {}

            with (
                mock.patch.object(orch, "_is_coder_done", side_effect=fake_verify),
                mock.patch.object(
                    orch.pipeline.review_stage, "run_reviewer_step", side_effect=fake_review_step
                ),
            ):
                result = orch.run_task(
                    "Create greet.py",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=False,
                )

            self.assertEqual(result.status, "completed")
            self.assertTrue(result.is_approved)
            self.assertEqual(verify_calls["count"], 2)
            self.assertEqual(review_calls["count"], 2)


if __name__ == "__main__":
    unittest.main()
