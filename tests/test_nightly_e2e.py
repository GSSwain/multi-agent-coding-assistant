"""Unit and integration tests for the nightly full-stack E2E harness and workflow (#119)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from swainiti import swainiti_config as config
from tests.fake_llm import patch_fake_llm

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "local" / "scripts" / "run_nightly_e2e.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "nightly-e2e.yml"


def _load_nightly_module():
    spec = importlib.util.spec_from_file_location("run_nightly_e2e", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_nightly_e2e"] = mod
    spec.loader.exec_module(mod)
    return mod


nightly = _load_nightly_module()


class TestNightlyModelMatrixAndParsing(unittest.TestCase):
    def test_explicit_q4_k_m_model_tiers_across_gemma_qwen_phi(self):
        # Gemma tiers
        self.assertEqual(
            nightly.select_nightly_model_for_family("gemma", memory_gb=48.0),
            "gemma4:31b-it-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("gemma", memory_gb=32.0),
            "gemma4:26b-a4b-it-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("gemma", memory_gb=16.0),
            "gemma4:12b-it-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("gemma", memory_gb=10.0),
            "gemma4:e4b-it-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("gemma", memory_gb=8.0),
            "gemma4:e2b-it-q4_K_M",
        )

        # Qwen tiers
        self.assertEqual(
            nightly.select_nightly_model_for_family("qwen", memory_gb=48.0),
            "qwen4:35b-a3b-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("qwen", memory_gb=32.0),
            "qwen3-coder:30b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("qwen", memory_gb=16.0),
            "qwen3:8b-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("qwen", memory_gb=8.0),
            "qwen3:4b-q4_K_M",
        )

        # Phi explicit Q4_K_M tiers
        self.assertEqual(
            nightly.select_nightly_model_for_family("phi", memory_gb=48.0),
            "phi4-reasoning:14b-plus-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("phi", memory_gb=32.0),
            "phi4-reasoning:14b-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("phi", memory_gb=16.0),
            "phi4:14b-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("phi", memory_gb=12.0),
            "phi4-mini-reasoning:3.8b-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("phi", memory_gb=8.0),
            "phi4-mini:3.8b-q4_K_M",
        )

        # Explicit model override wins regardless of RAM
        self.assertEqual(
            nightly.select_nightly_model_for_family(
                "phi", memory_gb=8.0, explicit_model="phi4:14b-q4_K_M"
            ),
            "phi4:14b-q4_K_M",
        )

    def test_parse_scenario_selection(self):
        self.assertEqual(nightly.parse_scenario_selection("all"), list(nightly.SCENARIO_IDS))
        self.assertEqual(
            nightly.parse_scenario_selection("new_project, continue_resume, new_project"),
            ["new_project", "continue_resume"],
        )
        with self.assertRaises(ValueError):
            nightly.parse_scenario_selection("nonexistent_scenario")

    def test_render_markdown_summary_and_write_report(self):
        results = [
            nightly.ScenarioResult(
                scenario="new_project",
                family="gemma",
                model="gemma4:e4b-it-q4_K_M",
                passed=True,
                duration_s=12.4,
                tests_run=3,
                tests_passed=True,
                total_tokens=4200,
                reviewer_verdict="APPROVED",
            ),
            nightly.ScenarioResult(
                scenario="modify_brownfield",
                family="phi",
                model="phi4-mini:3.8b-q4_K_M",
                passed=False,
                duration_s=19.8,
                tests_run=0,
                tests_passed=False,
                total_tokens=2100,
                reviewer_verdict="REJECTED",
                error="Unrelated file modified",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "step_summary.md"
            artifacts_dir = Path(tmp) / "artifacts"
            md = nightly.write_summary_and_report(
                results,
                summary_file=summary_path,
                artifacts_dir=artifacts_dir,
                title="Nightly Test Summary",
            )
            self.assertIn("**Result:** 1/2 passed", md)
            self.assertIn("`new_project`", md)
            self.assertIn("`phi4-mini:3.8b-q4_K_M`", md)
            self.assertIn("**PASS**", md)
            self.assertIn("**FAIL**", md)
            self.assertTrue(summary_path.is_file())
            self.assertIn("Nightly Test Summary", summary_path.read_text(encoding="utf-8"))

            report_json = artifacts_dir / "nightly_report.json"
            self.assertTrue(report_json.is_file())
            parsed = json.loads(report_json.read_text(encoding="utf-8"))
            self.assertFalse(parsed["passed"])
            self.assertEqual(parsed["passed_count"], 1)
            self.assertEqual(parsed["total_count"], 2)


class TestNightlyScenariosEndToEndWithStubbedLlm(unittest.TestCase):
    def setUp(self):
        self.old_researcher = config.RESEARCHER_MODE
        config.RESEARCHER_MODE = "off"
        self._fake_ctx = patch_fake_llm()
        self._fake_ctx.__enter__()

    def tearDown(self):
        self._fake_ctx.__exit__(None, None, None)
        config.RESEARCHER_MODE = self.old_researcher

    def test_all_four_nightly_scenarios_pass_and_export_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            artifacts_root = Path(tmp) / "nightly-artifacts"
            results = []
            for scenario in nightly.SCENARIO_IDS:
                res = nightly.execute_scenario_in_process(
                    scenario,
                    family="gemma",
                    model="gemma4:e4b-it-q4_K_M",
                    ollama_url="http://127.0.0.1:11434",
                    num_ctx=4096,
                    ollama_timeout=60.0,
                    artifacts_dir=artifacts_root,
                    keep_workspace=False,
                )
                self.assertTrue(
                    res.passed,
                    f"Scenario '{scenario}' failed unexpectedly: {res.error}",
                )
                self.assertGreater(res.tests_run, 0, f"Expected real tests run in {scenario}")
                self.assertTrue(res.tests_passed)
                self.assertEqual(res.reviewer_verdict, "APPROVED")
                self.assertTrue(Path(res.artifacts_dir).is_dir())
                self.assertTrue((Path(res.artifacts_dir) / "tasks.json").is_file())
                results.append(res)

            # Verify brownfield scenario exported repo-tech.md and diff_stat.txt
            bf_art = artifacts_root / "modify_brownfield"
            self.assertTrue((bf_art / "repo-tech.md").is_file())
            self.assertEqual(len(results), 4)

    def test_checked_in_scenarios_json_and_brownfield_fixture(self):
        scenarios = nightly.load_nightly_scenarios()
        for sid in nightly.SCENARIO_IDS:
            self.assertIn(sid, scenarios)
            self.assertTrue(str(scenarios[sid].get("prompt") or "").strip())

        bf_path = Path(str(scenarios["modify_brownfield"]["fixture_path"]))
        self.assertTrue(bf_path.is_dir())
        self.assertFalse((bf_path / ".swainiti").exists())
        self.assertFalse((bf_path / "spec.md").exists())
        tests_run, tests_passed, output = nightly._compile_and_run_python_tests(bf_path)
        self.assertTrue(tests_passed, f"Baseline brownfield fixture tests failed:\n{output}")
        self.assertGreaterEqual(tests_run, 2)

    def test_nightly_workflow_yaml_structure(self):
        self.assertTrue(WORKFLOW_PATH.is_file(), ".github/workflows/nightly-e2e.yml must exist")
        text = WORKFLOW_PATH.read_text(encoding="utf-8")

        # Triggers, Ubuntu-only runner, 30-min cap & inputs
        self.assertIn("schedule:", text)
        self.assertIn("cron:", text)
        self.assertIn("workflow_dispatch:", text)
        self.assertIn("runs-on: ubuntu-latest", text)
        self.assertIn("timeout-minutes: 30", text)
        self.assertNotIn("macos", text.lower())
        self.assertNotIn("windows", text.lower())
        for scenario in nightly.SCENARIO_IDS:
            self.assertIn(scenario, text)

        # Model matrix defaults & fail-fast: false
        self.assertIn("fail-fast: false", text)
        self.assertIn("gemma4:e2b-it-q4_K_M", text)
        self.assertIn("qwen3:4b-q4_K_M", text)
        self.assertIn("phi4-mini:3.8b-q4_K_M", text)

        # Reporting, artifact upload, and scheduled failure tracker
        self.assertIn("GITHUB_STEP_SUMMARY", text)
        self.assertIn("upload-artifact@v7", text)
        self.assertIn("if: always()", text)
        self.assertIn("run_nightly_e2e.py", text)
        self.assertIn("Nightly Regression Suite Failure Tracker", text)

    def test_main_uses_gate_and_handles_in_process_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = Path(tmp) / "summary.md"
            artifacts_dir = Path(tmp) / "artifacts"
            with (
                mock.patch.object(
                    nightly.e2e_gate,
                    "ensure_ollama_model_ready",
                    return_value="phi4-mini:3.8b-q4_K_M",
                ),
                mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": ""}, clear=False),
            ):
                rc = nightly.main(
                    [
                        "--family",
                        "phi",
                        "--model",
                        "phi4-mini:3.8b-q4_K_M",
                        "--scenarios",
                        "new_project",
                        "--in-process",
                        "--artifacts-dir",
                        str(artifacts_dir),
                        "--summary-file",
                        str(summary_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(summary_path.is_file())
            self.assertIn("phi4-mini:3.8b-q4_K_M", summary_path.read_text(encoding="utf-8"))
            self.assertTrue((artifacts_dir / "nightly_report.json").is_file())


if __name__ == "__main__":
    unittest.main()
