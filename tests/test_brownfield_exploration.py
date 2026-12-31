"""Tests for complex multi-module brownfield exploration, localization, and HITL confirmation (#104)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any, List
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.agents.codebase_explorer import (
    CodebaseExplorerAgent,
    build_directory_tree,
    extract_search_keywords,
    fallback_localize_brownfield,
    find_related_tests_and_callers,
    format_localization_context,
    search_codebase,
)
from swainiti.orchestrator import Orchestrator
from swainiti.permissions import PERMISSIONS_FILE_ENV
from swainiti.repo_summarizer import build_repo_map
from swainiti.schemas import BrownfieldLocalizationOutput
from swainiti.workspace import WorkspaceManager
from tests.fake_llm import patch_fake_llm


class _StubExplorerClient:
    def __init__(self, responses: List[str]):
        self.responses = list(responses)
        self.prompts: List[str] = []

    def generate(self, prompt: str, system_instruction: str = "", **kwargs: Any) -> str:
        self.prompts.append(prompt)
        if self.responses:
            return self.responses.pop(0)
        return "{}"


def _create_large_multimodule_repo(root: str) -> None:
    """Create a 60+ file multi-module brownfield repo with NO .swainiti/ folder and NO spec.md."""
    # Seed 50 decoy modules alphabetically BEFORE 'z_webhooks' so a first-40-file map misses it
    for idx in range(50):
        mod_dir = os.path.join(root, f"a_module_{idx:02d}")
        os.makedirs(mod_dir, exist_ok=True)
        with open(os.path.join(mod_dir, f"helper_{idx:02d}.py"), "w", encoding="utf-8") as fh:
            fh.write(f"def helper_{idx:02d}(x: int) -> int:\n    return x + {idx}\n")

    # Seed build artifact noise that WorkspaceManager.list_files() must ignore
    os.makedirs(os.path.join(root, "target", "classes"), exist_ok=True)
    with open(
        os.path.join(root, "target", "classes", "Compiled.class"), "w", encoding="utf-8"
    ) as fh:
        fh.write("binary")
    os.makedirs(os.path.join(root, "build", "generated"), exist_ok=True)
    with open(os.path.join(root, "build", "generated", "gen.py"), "w", encoding="utf-8") as fh:
        fh.write("# generated\n")

    # Deep target module (alphabetically last, well past file #40)
    webhook_dir = os.path.join(root, "z_webhooks")
    os.makedirs(webhook_dir, exist_ok=True)
    with open(os.path.join(webhook_dir, "dispatcher.py"), "w", encoding="utf-8") as fh:
        fh.write(
            "class WebhookDispatcher:\n"
            "    def send(self, url: str, payload: dict) -> bool:\n"
            "        return bool(url and payload)\n"
        )
    with open(os.path.join(webhook_dir, "router.py"), "w", encoding="utf-8") as fh:
        fh.write(
            "from z_webhooks.dispatcher import WebhookDispatcher\n\n"
            "def notify_order(order_id: str) -> bool:\n"
            "    return WebhookDispatcher().send('https://example.com/hook', {'id': order_id})\n"
        )
    tests_dir = os.path.join(root, "tests")
    os.makedirs(tests_dir, exist_ok=True)
    with open(os.path.join(tests_dir, "test_dispatcher.py"), "w", encoding="utf-8") as fh:
        fh.write(
            "import unittest\n"
            "from z_webhooks.dispatcher import WebhookDispatcher\n\n"
            "class TestWebhookDispatcher(unittest.TestCase):\n"
            "    def test_send(self):\n"
            "        self.assertTrue(WebhookDispatcher().send('https://x', {'ok': True}))\n"
        )


class TestBrownfieldCodebaseExploration(unittest.TestCase):
    def test_workspace_list_files_ignores_build_dirs_and_finds_deep_target(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_large_multimodule_repo(tmpdir)
            ws = WorkspaceManager(tmpdir)
            repo_files = ws.list_files()

            self.assertFalse(any(fp.startswith(("target/", "build/")) for fp in repo_files))
            self.assertIn("z_webhooks/dispatcher.py", repo_files)
            self.assertGreater(len(repo_files), 50)

            keywords = extract_search_keywords(
                "Add exponential backoff retry to WebhookDispatcher in the webhook module"
            )
            hits = search_codebase(ws, repo_files, keywords)
            hit_paths = [h.path for h in hits]
            self.assertIn("z_webhooks/dispatcher.py", hit_paths[:3])

            refs, tests = find_related_tests_and_callers(
                ws, repo_files, ["z_webhooks/dispatcher.py"]
            )
            self.assertIn("z_webhooks/router.py", refs)
            self.assertIn("tests/test_dispatcher.py", tests)

            # build_repo_map without priority_files truncates before z_webhooks;
            # with priority_files it MUST include z_webhooks/dispatcher.py!
            default_map = build_repo_map(repo_files, ws.read_file, max_files=20, max_chars=4000)
            self.assertNotIn("z_webhooks/dispatcher.py", default_map)

            prioritized_map = build_repo_map(
                repo_files,
                ws.read_file,
                max_files=20,
                max_chars=4000,
                priority_files=["z_webhooks/dispatcher.py", "z_webhooks/router.py"],
            )
            self.assertIn("z_webhooks/dispatcher.py", prioritized_map)
            self.assertIn("WebhookDispatcher", prioritized_map)

    def test_codebase_explorer_agent_multi_turn_grounds_paths_and_enriches_tests(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_large_multimodule_repo(tmpdir)
            ws = WorkspaceManager(tmpdir)
            repo_files = ws.list_files()

            turn1_json = json.dumps(
                {
                    "search_terms": ["WebhookDispatcher", "notify_order"],
                    "read_files": ["z_webhooks/dispatcher.py", "z_webhooks/router.py"],
                    "done": True,
                    "rationale": "Found webhook dispatcher and its caller.",
                }
            )
            synth_json = json.dumps(
                {
                    "understood_intent": "Add exponential backoff retry to WebhookDispatcher.send",
                    "target_modules": ["z_webhooks"],
                    "target_files": ["z_webhooks/dispatcher.py", "nonexistent/hallucinated.py"],
                    "new_files": ["z_webhooks/retry_policy.py"],
                    "reference_files": ["z_webhooks/router.py"],
                    "related_test_files": [],
                    "conventions_observed": ["Uses Python unittest in tests/"],
                    "ambiguous": True,
                    "clarifying_questions": ["What max retry count and base delay should be used?"],
                    "confidence": "HIGH",
                }
            )
            stub_client = _StubExplorerClient([turn1_json, synth_json])
            explorer = CodebaseExplorerAgent(stub_client, repo_path=tmpdir)
            result = explorer.explore(
                "Add exponential backoff retry to WebhookDispatcher",
                repo_files,
                tech_context={"language": "Python", "test_framework": "unittest"},
            )

            self.assertEqual(result.target_files, ["z_webhooks/dispatcher.py"])
            self.assertNotIn("nonexistent/hallucinated.py", result.target_files)
            self.assertEqual(result.new_files, ["z_webhooks/retry_policy.py"])
            self.assertIn("z_webhooks/router.py", result.reference_files)
            # Auto-enriched with existing test file even though LLM omitted it
            self.assertIn("tests/test_dispatcher.py", result.related_test_files)
            self.assertTrue(result.ambiguous)
            self.assertEqual(len(result.clarifying_questions), 1)
            self.assertIn("z_webhooks/dispatcher.py", stub_client.prompts[-1])

    def test_fallback_localize_brownfield_and_directory_tree(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_large_multimodule_repo(tmpdir)
            ws = WorkspaceManager(tmpdir)
            repo_files = ws.list_files()

            tree = build_directory_tree(repo_files, max_dirs=15)
            self.assertIn("more directories", tree)

            loc = fallback_localize_brownfield(
                task_description="Add retry to WebhookDispatcher",
                workspace=ws,
                repo_files=repo_files,
            )
            self.assertIn("z_webhooks/dispatcher.py", loc.target_files)
            self.assertIn("tests/test_dispatcher.py", loc.related_test_files)

            rendered = format_localization_context(
                loc.model_dump(), workspace=ws, include_excerpts=True
            )
            self.assertIn("WebhookDispatcher", rendered)
            self.assertIn("z_webhooks/dispatcher.py", rendered)

    def test_coding_stage_loads_localized_targets_and_references_automatically(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_large_multimodule_repo(tmpdir)
            orch = Orchestrator(tmpdir)
            repo_files = orch.workspace.list_files()

            # Plan text does NOT mention z_webhooks/router.py, yet localization includes it
            loaded = orch.pipeline.coding_stage.collect_repo_files_content(
                repo_files,
                plan="Update webhook retry logic",
                spec="Update webhook retry logic",
                localization={
                    "target_files": ["z_webhooks/dispatcher.py"],
                    "reference_files": ["z_webhooks/router.py"],
                    "related_test_files": ["tests/test_dispatcher.py"],
                },
            )
            self.assertIn("z_webhooks/dispatcher.py", loaded)
            self.assertIn("z_webhooks/router.py", loaded)
            self.assertIn("tests/test_dispatcher.py", loaded)


class TestBrownfieldHitlWorkflow(unittest.TestCase):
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

    def test_brownfield_simple_task_triggers_exploration_clarification_and_plan_hitl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_large_multimodule_repo(tmpdir)
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)
            # Ensure zero prior .swainiti folder exists
            self.assertFalse(os.path.exists(os.path.join(tmpdir, ".swainiti")))

            fake_loc = BrownfieldLocalizationOutput(
                understood_intent="Add retry support to WebhookDispatcher",
                target_modules=["z_webhooks"],
                target_files=["z_webhooks/dispatcher.py"],
                reference_files=["z_webhooks/router.py"],
                related_test_files=["tests/test_dispatcher.py"],
                conventions_observed=["Uses unittest"],
                ambiguous=True,
                clarifying_questions=["Max retry attempts?"],
                confidence="HIGH",
            )
            hitl_kinds: List[str] = []

            def hitl_handler(kind: str, message: str, payload: dict) -> str:
                hitl_kinds.append(kind)
                if kind == "plan_approval":
                    self.assertIn("z_webhooks/dispatcher.py", payload.get("target_files", []))
                    return "Keep default retries=3"
                return ""

            with (
                mock.patch.object(CodebaseExplorerAgent, "explore", return_value=fake_loc),
                mock.patch(
                    "swainiti.orchestrator.Prompt.ask", return_value="3 retries with 100ms backoff"
                ),
            ):
                result = orch.run_task(
                    "Add a simple retry helper to WebhookDispatcher",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    auto_approve_spec=False,
                    hitl_handler=hitl_handler,
                )

            self.assertEqual(result.status, "completed")
            self.assertIn("plan_approval", hitl_kinds)
            plan_path = os.path.join(tmpdir, result.state["plan_file"])
            self.assertTrue(os.path.exists(plan_path))
            plan_text = open(plan_path, encoding="utf-8").read()
            self.assertIn("Keep default retries=3", plan_text)

    def test_brownfield_plan_hitl_cancel_pauses_without_modifying_repo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _create_large_multimodule_repo(tmpdir)
            os.environ[PERMISSIONS_FILE_ENV] = os.path.join(tmpdir, ".swainiti", "perms.json")
            orch = Orchestrator(repo_path=tmpdir)

            fake_loc = BrownfieldLocalizationOutput(
                understood_intent="Update WebhookDispatcher",
                target_modules=["z_webhooks"],
                target_files=["z_webhooks/dispatcher.py"],
                related_test_files=["tests/test_dispatcher.py"],
                ambiguous=False,
                confidence="HIGH",
            )

            with (
                mock.patch.object(CodebaseExplorerAgent, "explore", return_value=fake_loc),
                mock.patch.object(
                    orch.display, "show_resume_hint", wraps=orch.display.show_resume_hint
                ) as hint_spy,
            ):
                result = orch.run_task(
                    "Add a simple timeout to WebhookDispatcher",
                    model_override="gemma",
                    skip_permission_gate=True,
                    interactive=True,
                    auto_approve_spec=False,
                    hitl_handler=lambda kind, _msg, _payload: "/cancel",
                )

            self.assertEqual(result.status, "cancelled")
            self.assertTrue(result.cancelled)
            hint_spy.assert_called_once()
            # Existing repository file remains untouched
            dispatcher_src = open(
                os.path.join(tmpdir, "z_webhooks", "dispatcher.py"), encoding="utf-8"
            ).read()
            self.assertNotIn("timeout", dispatcher_src)


if __name__ == "__main__":
    unittest.main()
