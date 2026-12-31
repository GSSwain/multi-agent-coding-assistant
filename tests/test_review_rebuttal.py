import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from swainiti import swainiti_config as config
from swainiti.orchestrator import Orchestrator
from swainiti.review_rebuttal import (
    apply_user_dispute_decision,
    format_resolved_disputes_for_reviewer,
    format_upheld_disputes_for_coder,
    parse_review_rebuttals,
    resolve_single_dispute,
)
from swainiti.schemas import RebuttalRoundResponse, ResearcherArbiterVerdict, ReviewRebuttal
from swainiti.test_runner import BuildTestResult


class _FakeTrace:
    def __init__(self, urls, feedback="Verified via official docs."):
        self.trace_id = "trace-1"
        self.sources = [{"title": "Official Docs", "url": u} for u in urls]
        self.feedback = feedback
        self.stage = "review_rebuttal"


class TestReviewRebuttalProtocol(unittest.TestCase):
    def test_parse_review_rebuttals_supports_tagged_and_json_blocks_alongside_files(self):
        response = (
            "[FILE: src/models.rs]\n"
            "pub struct Task { pub id: u64 }\n"
            "[/FILE]\n\n"
            "[REBUTTAL: tests/integration_tests.rs]\n"
            "Finding: axum::Router does not implement Clone/Service for oneshot()\n"
            "Reason: In Axum 0.8, Router implements both Clone and tower::Service.\n"
            "Evidence: https://docs.rs/axum/latest/axum/struct.Router.html\n"
            "[/REBUTTAL]\n\n"
            "[REBUTTAL: Cargo.toml]\n"
            '{"finding": "uuid 1.29 unsupported", "reason": "Verified latest on crates.io", '
            '"evidence_urls": ["https://crates.io/crates/uuid"]}\n'
            "[/REBUTTAL]\n"
        )
        rebuttals = parse_review_rebuttals(response)
        self.assertEqual(len(rebuttals), 2)
        self.assertEqual(rebuttals[0].topic, "tests/integration_tests.rs")
        self.assertEqual(rebuttals[0].file, "tests/integration_tests.rs")
        self.assertIn("axum::Router", rebuttals[0].finding)
        self.assertIn(
            "https://docs.rs/axum/latest/axum/struct.Router.html", rebuttals[0].evidence_urls
        )
        self.assertEqual(rebuttals[1].topic, "Cargo.toml")
        self.assertEqual(rebuttals[1].evidence_urls, ["https://crates.io/crates/uuid"])

    def test_rebuttal_without_official_docs_or_passing_qa_is_rejected(self):
        rebuttal = ReviewRebuttal(
            topic="src/app.py",
            file="src/app.py",
            finding="Missing error handling",
            reason="I think it works fine from memory.",
            evidence_urls=["https://random-blog.example.com/post"],
        )
        coder = mock.MagicMock()
        reviewer = mock.MagicMock()
        researcher = mock.MagicMock()
        researcher.consult.return_value = None

        res = resolve_single_dispute(
            rebuttal,
            coder_agent=coder,
            reviewer_agent=reviewer,
            researcher_agent=researcher,
            task_description="Build API",
            generated_files={"src/app.py": "x = 1\n"},
            qa_report={"passed": False, "summary": "failed"},
        )
        self.assertEqual(res.outcome, "UPHELD_INSUFFICIENT_EVIDENCE")
        self.assertTrue(res.is_upheld)
        self.assertEqual(res.rounds_used, 0)
        reviewer.evaluate_rebuttal_round.assert_not_called()
        coder.evaluate_rebuttal_round.assert_not_called()

    def test_early_withdrawal_by_reviewer_on_official_docs_and_qa_proof(self):
        rebuttal = ReviewRebuttal(
            topic="tests/integration_tests.rs",
            file="tests/integration_tests.rs",
            finding="axum::Router does not support clone().oneshot()",
            reason="Axum 0.8 Router implements Clone and tower::Service.",
            evidence_urls=["https://docs.rs/axum/latest/axum/struct.Router.html"],
        )
        coder = mock.MagicMock()
        reviewer = mock.MagicMock()
        reviewer.evaluate_rebuttal_round.return_value = RebuttalRoundResponse(
            stance="CONCEDE",
            reasoning="Official docs.rs/axum docs and passing 14/14 cargo test confirm Router supports Clone + oneshot.",
            evidence_urls=["https://docs.rs/axum/latest/axum/struct.Router.html"],
            requires_code_change=False,
        )
        researcher = mock.MagicMock()
        researcher.consult.return_value = _FakeTrace(
            ["https://docs.rs/axum/latest/axum/struct.Router.html"]
        )

        res = resolve_single_dispute(
            rebuttal,
            coder_agent=coder,
            reviewer_agent=reviewer,
            researcher_agent=researcher,
            task_description="Build Rust Axum API",
            generated_files={"tests/integration_tests.rs": "app.clone().oneshot(req)"},
            qa_report={
                "passed": True,
                "compiled": True,
                "built": True,
                "tests_passed": True,
                "tests_run": 14,
            },
            max_rounds=5,
        )
        self.assertEqual(res.outcome, "WITHDRAWN_BY_REVIEWER")
        self.assertTrue(res.is_withdrawn)
        self.assertEqual(res.rounds_used, 1)
        coder.evaluate_rebuttal_round.assert_not_called()
        researcher.arbitrate_review_dispute.assert_not_called()

        rev_block = format_resolved_disputes_for_reviewer([res])
        self.assertIn("[Resolved Review Disputes (BINDING)]", rev_block)
        self.assertIn("[WITHDRAWN]", rev_block)
        self.assertIn("docs.rs/axum", rev_block)

    def test_early_concession_by_coder_triggers_upheld_fix_nudge(self):
        rebuttal = ReviewRebuttal(
            topic="src/models.rs",
            file="src/models.rs",
            finding="TaskStatus serde casing inconsistent",
            reason="PascalCase matches Rust enum names",
            evidence_urls=["https://serde.rs/container-attrs.html"],
        )
        reviewer = mock.MagicMock()
        reviewer.evaluate_rebuttal_round.return_value = RebuttalRoundResponse(
            stance="MAINTAIN",
            reasoning="Spec explicitly mandates camelCase JSON across models and enums.",
            requires_code_change=True,
        )
        coder = mock.MagicMock()
        coder.evaluate_rebuttal_round.return_value = RebuttalRoundResponse(
            stance="CONCEDE",
            reasoning="Agreed, will switch TaskStatus to camelCase.",
            requires_code_change=True,
        )
        researcher = mock.MagicMock()
        researcher.consult.return_value = _FakeTrace(["https://serde.rs/container-attrs.html"])

        res = resolve_single_dispute(
            rebuttal,
            coder_agent=coder,
            reviewer_agent=reviewer,
            researcher_agent=researcher,
            task_description="Build Rust API",
            generated_files={"src/models.rs": "pub enum TaskStatus { Todo }"},
            qa_report={"passed": True, "tests_run": 6},
            max_rounds=5,
        )
        self.assertEqual(res.outcome, "CONCEDED_BY_CODER")
        self.assertTrue(res.is_upheld)
        self.assertEqual(res.rounds_used, 1)
        researcher.arbitrate_review_dispute.assert_not_called()
        nudge = format_upheld_disputes_for_coder([res])
        self.assertIn("CONCEDED_BY_CODER", nudge)
        self.assertIn("src/models.rs", nudge)

    def test_max_five_rounds_escalates_to_conclusive_researcher_tie_breaker(self):
        rebuttal = ReviewRebuttal(
            topic="tests/integration_tests.rs",
            file="tests/integration_tests.rs",
            finding="Router cannot be cloned for oneshot",
            reason="Axum 0.8 Router implements Clone + Service.",
            evidence_urls=["https://docs.rs/axum"],
        )
        reviewer = mock.MagicMock()
        reviewer.evaluate_rebuttal_round.return_value = RebuttalRoundResponse(
            stance="MAINTAIN",
            reasoning="Still unsure about Router Clone semantics.",
            requires_code_change=True,
        )
        coder = mock.MagicMock()
        coder.evaluate_rebuttal_round.return_value = RebuttalRoundResponse(
            stance="MAINTAIN",
            reasoning="Axum docs confirm Clone + ServiceExt::oneshot.",
            requires_code_change=False,
        )
        researcher = mock.MagicMock()
        researcher.consult.return_value = _FakeTrace(["https://docs.rs/axum"])
        researcher.arbitrate_review_dispute.return_value = ResearcherArbiterVerdict(
            conclusive=True,
            ruling="WITHDRAW_FINDING",
            summary="docs.rs/axum explicitly documents Router: Clone + Service.",
            evidence_urls=["https://docs.rs/axum/latest/axum/struct.Router.html"],
            recommended_action="Keep Coder's oneshot integration tests.",
        )

        res = resolve_single_dispute(
            rebuttal,
            coder_agent=coder,
            reviewer_agent=reviewer,
            researcher_agent=researcher,
            task_description="Build Rust Axum API",
            generated_files={"tests/integration_tests.rs": "app.clone().oneshot(req)"},
            qa_report={"passed": True, "tests_run": 14},
            max_rounds=5,
        )
        self.assertEqual(res.outcome, "WITHDRAWN_BY_RESEARCHER")
        self.assertTrue(res.is_withdrawn)
        self.assertEqual(res.rounds_used, 5)
        self.assertEqual(reviewer.evaluate_rebuttal_round.call_count, 5)
        self.assertEqual(coder.evaluate_rebuttal_round.call_count, 4)
        researcher.arbitrate_review_dispute.assert_called_once()

        # Also verify UPHOLD_FINDING ruling path
        researcher.arbitrate_review_dispute.return_value = ResearcherArbiterVerdict(
            conclusive=True,
            ruling="UPHOLD_FINDING",
            summary="Official docs require explicit wrapper.",
            evidence_urls=["https://docs.rs/axum"],
            recommended_action="Update integration_tests.rs.",
        )
        res_uphold = resolve_single_dispute(
            rebuttal,
            coder_agent=coder,
            reviewer_agent=reviewer,
            researcher_agent=researcher,
            task_description="Build Rust Axum API",
            generated_files={"tests/integration_tests.rs": "app.clone().oneshot(req)"},
            qa_report={"passed": True, "tests_run": 14},
            max_rounds=5,
        )
        self.assertEqual(res_uphold.outcome, "UPHELD_BY_RESEARCHER")
        self.assertTrue(res_uphold.is_upheld)

    def test_inconclusive_researcher_escalates_to_user_hitl_in_workflow(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            orch = Orchestrator(tmpdir)
            task_desc = "Build service with disputed review finding"
            safe_name = "build-service-disputed"
            task_dir = os.path.join(tmpdir, ".swainiti", safe_name)
            os.makedirs(task_dir, exist_ok=True)
            plan_rel = f".swainiti/{safe_name}/plan.md"
            spec_rel = f".swainiti/{safe_name}/spec.md"
            with open(os.path.join(tmpdir, plan_rel), "w", encoding="utf-8") as fh:
                fh.write("1. Create app.py\n")
            with open(os.path.join(tmpdir, spec_rel), "w", encoding="utf-8") as fh:
                fh.write("## Spec\n1. Create app.py\n")
            orch.workspace.flush_to_staging(safe_name, {"app.py": "def ok():\n    return 1\n"})
            created = orch.task_store.create_task(
                task_desc, task_name=safe_name, complexity="MEDIUM"
            )
            qa_passed_task = orch.task_store.update_task(
                created["task_id"],
                stage="qa_passed",
                status="in_progress",
                plan_file=plan_rel,
                spec_file=spec_rel,
                qa_report={
                    "passed": True,
                    "compiled": True,
                    "built": True,
                    "tests_passed": True,
                    "tests_run": 2,
                },
            )

            reviewer_calls = []
            seen_hitl = []

            def _hitl_handler(kind, message, payload):
                seen_hitl.append((kind, message, payload))
                return "withdraw"

            coder_resp_with_rebuttal = (
                "[FILE: app.py]\n"
                "def ok():\n    return 2\n"
                "[/FILE]\n\n"
                "[REBUTTAL: app.py]\n"
                "Finding: Disputed style rule\n"
                "Reason: Passes QA and matches idiom\n"
                "Evidence: https://docs.python.org/3/\n"
                "[/REBUTTAL]\n"
            )

            def _fake_review_step(**kwargs):
                reviewer_calls.append(kwargs)
                if len(reviewer_calls) == 1:
                    return (
                        "Findings:\n- [MAJOR] `app.py`: Disputed style rule\n\nREVISIONS_REQUESTED",
                        False,
                        {},
                    )
                return ("APPROVED", True, {})

            inconclusive_res = SimpleNamespace(
                topic="app.py",
                file="app.py",
                finding="Disputed style rule",
                coder_reason="Passes QA and matches idiom",
                outcome="NEEDS_USER_DECISION",
                summary="Researcher could not find conclusive official guidance.",
                recommended_action="Ask the user.",
                rounds_used=5,
                evidence_urls=["https://docs.python.org/3/"],
                qa_evidence="QA Gate: passed=True",
                transcript=[],
                user_guidance="",
            )

            from swainiti.review_rebuttal import DisputeResolution

            pending_resolution = DisputeResolution(**inconclusive_res.__dict__)

            with (
                mock.patch.object(orch, "_is_gemini_online", return_value=True),
                mock.patch.object(orch, "_is_claude_online", return_value=False),
                mock.patch.object(config, "get_gemini_api_key", return_value="fake_key"),
                mock.patch.object(
                    orch.pipeline.review_stage, "run_reviewer_step", side_effect=_fake_review_step
                ),
                mock.patch.object(
                    orch.pipeline.coding_stage,
                    "run_coder_step",
                    return_value=(
                        {"app.py": "def ok():\n    return 2\n"},
                        {},
                        coder_resp_with_rebuttal,
                    ),
                ),
                mock.patch(
                    "swainiti.adk_workflow.resolve_single_dispute", return_value=pending_resolution
                ),
                mock.patch.object(orch, "_is_coder_done", return_value=(True, "Done")),
                mock.patch("swainiti.orchestrator.QAEngineerAgent") as mock_qa_cls,
            ):
                qa_inst = mock_qa_cls.return_value
                qa_inst.audit_test_coverage.return_value = ({}, None, "SCOPE_COMPLETE")
                qa_inst.generate_tests.return_value = ({}, None, "OK")
                qa_inst.run_tests.return_value = BuildTestResult(
                    compiled=True, built=True, tests_passed=True, tests_run=2, summary="OK"
                )

                res = orch.resume_task(
                    qa_passed_task,
                    interactive=True,
                    auto_approve_spec=True,
                    hitl_handler=_hitl_handler,
                )

            self.assertEqual(res.status, "completed")
            self.assertTrue(res.is_approved)
            # User HITL gate was invoked for the inconclusive dispute
            self.assertEqual(len(seen_hitl), 1)
            self.assertEqual(seen_hitl[0][0], "review_dispute")
            # Second Reviewer pass received the binding WITHDRAWN_BY_USER ruling
            self.assertEqual(len(reviewer_calls), 2)
            self.assertIn("[WITHDRAWN]", reviewer_calls[1].get("resolved_disputes", ""))
            self.assertIn("WITHDRAWN_BY_USER", reviewer_calls[1].get("resolved_disputes", ""))
            # Recorded in progress.md and task.json
            with open(os.path.join(task_dir, "progress.md"), encoding="utf-8") as fh:
                progress_text = fh.read()
            self.assertIn("REVIEW_REBUTTAL_USER_DECISION", progress_text)
            with open(os.path.join(task_dir, "task.json"), encoding="utf-8") as fh:
                task_meta = json.load(fh)
            self.assertIn("review_rebuttal_user_decision", task_meta.get("stages") or {})

    def test_apply_user_dispute_decision_modes(self):
        from swainiti.review_rebuttal import DisputeResolution

        base = DisputeResolution(
            topic="app.py",
            file="app.py",
            finding="Use async lock",
            coder_reason="Sync lock is fine",
            outcome="NEEDS_USER_DECISION",
            rounds_used=5,
        )
        w = apply_user_dispute_decision(DisputeResolution.from_dict(base.to_dict()), "withdraw")
        self.assertEqual(w.outcome, "WITHDRAWN_BY_USER")
        self.assertTrue(w.is_withdrawn)

        u = apply_user_dispute_decision(DisputeResolution.from_dict(base.to_dict()), "uphold")
        self.assertEqual(u.outcome, "UPHELD_BY_USER")
        self.assertTrue(u.is_upheld)

        c = apply_user_dispute_decision(
            DisputeResolution.from_dict(base.to_dict()), "Use tokio::sync::RwLock instead"
        )
        self.assertEqual(c.outcome, "UPHELD_BY_USER")
        self.assertEqual(c.recommended_action, "Use tokio::sync::RwLock instead")

        empty = apply_user_dispute_decision(DisputeResolution.from_dict(base.to_dict()), "")
        self.assertEqual(empty.outcome, "UNRESOLVED_NON_INTERACTIVE")


if __name__ == "__main__":
    unittest.main()
