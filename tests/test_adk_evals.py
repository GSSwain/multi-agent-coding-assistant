"""Tests for Swainiti's ADK 2 output quality evaluation suite."""

import unittest

from swainiti.eval_runner import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_EVALSET_PATH,
    load_eval_config,
    load_eval_set,
    run_eval_suite,
)
from swainiti.eval_runner import (
    main as eval_main,
)
from tests.fake_llm import patch_fake_llm


class TestAdk2Evals(unittest.TestCase):
    def test_evalset_and_config_validate_against_adk_schemas(self):
        eval_set = load_eval_set(DEFAULT_EVALSET_PATH)
        eval_cfg = load_eval_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(eval_set.eval_set_id, "swainiti_output_quality_v1")
        self.assertGreaterEqual(len(eval_set.eval_cases), 10)
        self.assertIsNotNone(eval_cfg.criteria)
        self.assertEqual(eval_cfg.criteria["overall_pass_rate"], 1.0)
        self.assertEqual(eval_cfg.criteria["tech_discovery_accuracy_score"], 1.0)
        self.assertEqual(eval_cfg.criteria["subtask_dag_accuracy_score"], 1.0)
        self.assertEqual(eval_cfg.criteria["qa_gate_accuracy_score"], 1.0)
        self.assertEqual(eval_cfg.criteria["structured_schema_accuracy_score"], 1.0)

    def test_run_eval_suite_passes_all_quality_thresholds(self):
        with patch_fake_llm():
            summary = run_eval_suite(model_override="gemma")
        self.assertTrue(summary.passed)
        self.assertEqual(summary.overall_pass_rate, 1.0)
        for case in summary.case_scores:
            self.assertTrue(case.passed, msg=f"{case.eval_id} failed: {case.details}")

    def test_eval_cli_returns_zero_on_pass(self):
        with patch_fake_llm():
            exit_code = eval_main(["--model", "gemma"])
        self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
