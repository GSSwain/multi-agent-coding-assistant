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
            nightly.select_nightly_model_for_family("qwen", memory_gb=10.0),
            "qwen2.5-coder:7b-instruct-q4_K_M",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("qwen", memory_gb=8.0),
            "qwen2.5-coder:3b-instruct-q4_K_M",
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

    def test_nightly_model_tiers_across_new_five_families(self):
        # gpt-oss
        self.assertEqual(
            nightly.select_nightly_model_for_family("gpt-oss", memory_gb=96.0),
            "gpt-oss:120b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("gpt-oss", memory_gb=32.0),
            "gpt-oss:20b",
        )
        # granite
        self.assertEqual(
            nightly.select_nightly_model_for_family("granite", memory_gb=32.0),
            "granite4:small-h",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("granite", memory_gb=16.0),
            "granite4:tiny-h",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("granite", memory_gb=8.0),
            "granite4:micro-h",
        )
        # llama
        self.assertEqual(
            nightly.select_nightly_model_for_family("llama", memory_gb=96.0),
            "llama4:scout",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("llama", memory_gb=64.0),
            "llama3.3:70b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("llama", memory_gb=16.0),
            "llama3.1:8b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("llama", memory_gb=8.0),
            "llama3.2:3b-instruct-q4_K_M",
        )
        # deepseek
        self.assertEqual(
            nightly.select_nightly_model_for_family("deepseek", memory_gb=64.0),
            "deepseek-r1:70b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("deepseek", memory_gb=32.0),
            "deepseek-r1:32b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("deepseek", memory_gb=16.0),
            "deepseek-r1:14b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("deepseek", memory_gb=10.0),
            "deepseek-r1:8b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("deepseek", memory_gb=8.0),
            "deepseek-r1:1.5b",
        )
        # mistral
        self.assertEqual(
            nightly.select_nightly_model_for_family("mistral", memory_gb=128.0),
            "devstral-2:123b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("mistral", memory_gb=32.0),
            "devstral-small-2:24b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("mistral", memory_gb=16.0),
            "ministral-3:14b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("mistral", memory_gb=10.0),
            "ministral-3:8b",
        )
        self.assertEqual(
            nightly.select_nightly_model_for_family("mistral", memory_gb=8.0),
            "ministral-3:3b-instruct-2512-q4_K_M",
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
        self.assertIn("billing/calculator.py", scenarios["modify_brownfield"]["prompt"])
        self.assertIn("2-decimal rounding", scenarios["modify_brownfield"]["prompt"])
        tests_run, tests_passed, output = nightly._compile_and_run_python_tests(bf_path)
        self.assertTrue(tests_passed, f"Baseline brownfield fixture tests failed:\n{output}")
        self.assertGreaterEqual(tests_run, 2)

    def test_compile_and_run_python_tests_discovers_tests_dir_without_init(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "greeting.py").write_text(
                "def greet(name):\n    return f'Hello, {name}'\n", encoding="utf-8"
            )
            tests_dir = ws / "tests"
            tests_dir.mkdir()
            (tests_dir / "greeting_test.py").write_text(
                "import unittest\nfrom greeting import greet\n\n"
                "class TestG(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertEqual(greet('Swainiti'), 'Hello, Swainiti')\n",
                encoding="utf-8",
            )
            tests_run, tests_passed, out = nightly._compile_and_run_python_tests(ws)
            self.assertTrue(tests_passed, out)
            self.assertEqual(tests_run, 1)

    def test_compile_and_run_python_tests_supports_nested_project_subdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            proj = ws / "my_python_project"
            tests_dir = proj / "tests"
            tests_dir.mkdir(parents=True)
            (proj / "greeting.py").write_text(
                "def greet(name):\n    return f'Hello, {name}'\n", encoding="utf-8"
            )
            (tests_dir / "test_greeting.py").write_text(
                "import unittest\nfrom greeting import greet\n\n"
                "class TestG(unittest.TestCase):\n"
                "    def test_ok(self):\n"
                "        self.assertEqual(greet('Swainiti'), 'Hello, Swainiti')\n",
                encoding="utf-8",
            )
            tests_run, tests_passed, out = nightly._compile_and_run_python_tests(ws)
            self.assertTrue(tests_passed, out)
            self.assertEqual(tests_run, 1)

    def test_compile_and_run_python_tests_delegates_to_run_build_and_tests_for_pytest(self):
        from swainiti.test_runner import BuildTestResult

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "greeting.py").write_text(
                "def greet(name):\n    return f'Hello, {name}'\n", encoding="utf-8"
            )
            (ws / "test_greeting.py").write_text(
                "from greeting import greet\n\ndef test_ok():\n    assert greet('Swainiti') == 'Hello, Swainiti'\n",
                encoding="utf-8",
            )
            fake_res = BuildTestResult(
                compiled=True,
                built=True,
                tests_passed=True,
                test_command="uv run --no-project --with pytest python -m pytest -v",
                tests_run=2,
                summary="All 2 test(s) passed (skipped=0).",
            )
            with mock.patch.object(nightly, "run_build_and_tests", return_value=fake_res) as m:
                tests_run, tests_passed, out = nightly._compile_and_run_python_tests(ws)
            m.assert_called_once_with(str(ws), {}, timeout_seconds=60.0, require_tests_run=True)
            self.assertTrue(tests_passed, out)
            self.assertEqual(tests_run, 2)

    def test_extract_metrics_reads_review_stage_and_nested_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            tdir = ws / ".swainiti" / "sample-task"
            tdir.mkdir(parents=True)
            (tdir / "task.json").write_text(
                json.dumps(
                    {
                        "stages": {
                            "review": {"status": "APPROVED", "approved": True},
                            "code_promoted": {
                                "context": {
                                    "execution_stats": {"grand_total": {"total_tokens": 8165}}
                                }
                            },
                        }
                    }
                ),
                encoding="utf-8",
            )
            found_dir, tokens, verdict = nightly._extract_metrics_from_task_dir(ws)
            self.assertEqual(found_dir, tdir)
            self.assertEqual(tokens, 8165)
            self.assertEqual(verdict, "APPROVED")

    def test_execute_scenario_subprocess_exports_partial_artifacts_and_log_on_timeout(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            artifacts_root = Path(tmp) / "artifacts"

            def _fake_timeout(cmd, **_kwargs):
                if "--internal-workspace" not in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                ws_idx = cmd.index("--internal-workspace") + 1
                ws = Path(cmd[ws_idx])
                tdir = ws / ".swainiti" / "timed-out-task"
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "progress.md").write_text("# Partial Progress\n", encoding="utf-8")
                (tdir / "coder.todo").write_text("- [ ] pending step\n", encoding="utf-8")
                (tdir / "task.json").write_text(
                    json.dumps({"execution_stats": {"grand_total": {"total_tokens": 3456}}}),
                    encoding="utf-8",
                )
                raise subprocess.TimeoutExpired(
                    cmd=cmd,
                    timeout=12.0,
                    output=b"partial stdout trace",
                    stderr=b"partial stderr trace",
                )

            with mock.patch.object(nightly.subprocess, "run", side_effect=_fake_timeout):
                res = nightly.execute_scenario_subprocess(
                    "new_project",
                    family="qwen",
                    model="qwen2.5-coder:3b-instruct-q4_K_M",
                    ollama_url="http://127.0.0.1:11434",
                    num_ctx=8192,
                    ollama_timeout=60.0,
                    scenario_timeout=12.0,
                    artifacts_dir=artifacts_root,
                )

            self.assertFalse(res.passed)
            self.assertIn("timed out after 12s", res.error)
            self.assertEqual(res.total_tokens, 3456)
            exported = artifacts_root / "new_project"
            self.assertTrue((exported / "timed-out-task" / "progress.md").is_file())
            self.assertTrue((exported / "timed-out-task" / "coder.todo").is_file())
            log_text = (exported / "scenario.log").read_text(encoding="utf-8")
            self.assertIn("partial stdout trace", log_text)
            self.assertIn("partial stderr trace", log_text)

    def test_nightly_workflow_yaml_structure(self):
        self.assertTrue(WORKFLOW_PATH.is_file(), ".github/workflows/nightly-e2e.yml must exist")
        text = WORKFLOW_PATH.read_text(encoding="utf-8")

        # Triggers, Ubuntu-only runner, parallel (family x scenario) matrix & 30-min cap
        self.assertIn("schedule:", text)
        self.assertIn("cron:", text)
        self.assertIn("workflow_dispatch:", text)
        self.assertIn("ubuntu-24.04-arm", text)
        self.assertIn("timeout-minutes: 55", text)
        self.assertIn(
            "SWAINITI_NIGHTLY_SCENARIO_TIMEOUT: ${{ vars.SWAINITI_NIGHTLY_SCENARIO_TIMEOUT || vars.MACA_NIGHTLY_SCENARIO_TIMEOUT || '2700' }}",
            text,
        )
        self.assertIn("ollama-linux-${ollama_arch}.tar.zst", text)
        self.assertNotIn("macos", text.lower())
        self.assertNotIn("windows", text.lower())
        for scenario in nightly.SCENARIO_IDS:
            self.assertIn(scenario, text)

        # Model matrix defaults: scheduled/default runs execute Gemma only on 12K context,
        # while all 8 families remain selectable via manual workflow_dispatch.
        self.assertIn('default: "gemma"', text)
        self.assertIn("INPUT_FAMILY: ${{ inputs.family || 'gemma' }}", text)
        self.assertIn("fail-fast: false", text)
        self.assertIn(
            "OLLAMA_NUM_CTX: ${{ vars.SWAINITI_NIGHTLY_NUM_CTX || vars.MACA_NIGHTLY_NUM_CTX || '12288' }}",
            text,
        )
        self.assertIn("OLLAMA_CONTEXT_LENGTH: ${{ env.OLLAMA_NUM_CTX }}", text)
        self.assertIn('OLLAMA_REPEAT_PENALTY: "1.1"', text)
        for tag in (
            "gemma4:e4b-it-q4_K_M",
            "qwen3:4b-q4_K_M",
            "phi4-mini:3.8b-q4_K_M",
            "gpt-oss:20b",
            "granite4:tiny-h",
            "llama3.2:3b-instruct-q4_K_M",
            "deepseek-r1:1.5b",
            "ministral-3:3b-instruct-2512-q4_K_M",
        ):
            self.assertIn(tag, text)
        for fam in ("gpt-oss", "granite", "llama", "deepseek", "mistral"):
            self.assertIn(f"- {fam}", text)

        # Reporting, artifact upload, and scheduled failure tracker
        self.assertIn("GITHUB_STEP_SUMMARY", text)
        self.assertRegex(text, r"actions/upload-artifact@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})\b")
        self.assertRegex(text, r"actions/download-artifact@(?:v\d+(?:\.\d+)*|[0-9a-f]{40})\b")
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
