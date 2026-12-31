"""Collaborative Coder <-> Reviewer rebuttal protocol with Researcher tie-breaker.

When Coder believes a Reviewer finding is factually inaccurate (for example, claiming an API
or trait does not exist when official docs and passing compiler/QA tests prove otherwise),
Coder can submit a structured ``[REBUTTAL: <topic>] ... [/REBUTTAL]`` block alongside its
normal ``[FILE: path]`` fixes for agreed findings.

Protocol:
1. Grounding check: fetch official documentation via ``ResearcherAgent`` and attach any
   passing QA build/test report so rebuttals never rely on unsupported assertions.
2. Collaborative discussion (up to ``max_rounds``, default 5, per disputed topic):
   Reviewer and Coder exchange focused evidence-based turns and converge early whenever
   either agent concedes.
3. Researcher authoritative tie-breaker (after ``max_rounds``):
   ``ResearcherAgent.arbitrate_review_dispute`` issues a binding ``WITHDRAW_FINDING`` or
   ``UPHOLD_FINDING`` ruling when official docs are conclusive, or ``INCONCLUSIVE`` when
   even official sources cannot settle the dispute.
4. User HITL fallback:
   Any ``INCONCLUSIVE`` dispute is surfaced as ``NEEDS_USER_DECISION`` so the workflow can
   pause for user guidance in interactive mode (or record an unresolved block cleanly in
   non-interactive mode) rather than guessing.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from swainiti import swainiti_config as config
from swainiti.research_trace import format_research_context
from swainiti.schemas import (
    RebuttalRoundResponse,
    ResearcherArbiterVerdict,
    ReviewRebuttal,
)
from swainiti.tools.web_access import is_authoritative_url

_REBUTTAL_BLOCK_RE = re.compile(
    r"\[REBUTTAL(?::\s*([^\]]+))?\]\s*(.*?)\s*\[/REBUTTAL\]",
    re.IGNORECASE | re.DOTALL,
)
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


@dataclass
class DisputeResolution:
    """Outcome and audit trail of a single disputed Reviewer finding."""

    topic: str
    file: str
    finding: str
    coder_reason: str
    outcome: str  # WITHDRAWN_BY_REVIEWER | CONCEDED_BY_CODER | WITHDRAWN_BY_RESEARCHER |
    # UPHELD_BY_RESEARCHER | UPHELD_INSUFFICIENT_EVIDENCE | NEEDS_USER_DECISION |
    # WITHDRAWN_BY_USER | UPHELD_BY_USER | UNRESOLVED_NON_INTERACTIVE
    summary: str = ""
    recommended_action: str = ""
    rounds_used: int = 0
    evidence_urls: List[str] = field(default_factory=list)
    qa_evidence: str = ""
    transcript: List[Dict[str, Any]] = field(default_factory=list)
    user_guidance: str = ""

    @property
    def is_withdrawn(self) -> bool:
        return self.outcome in {
            "WITHDRAWN_BY_REVIEWER",
            "WITHDRAWN_BY_RESEARCHER",
            "WITHDRAWN_BY_USER",
        }

    @property
    def is_upheld(self) -> bool:
        return self.outcome in {
            "CONCEDED_BY_CODER",
            "UPHELD_BY_RESEARCHER",
            "UPHELD_INSUFFICIENT_EVIDENCE",
            "UPHELD_BY_USER",
        }

    @property
    def needs_user_decision(self) -> bool:
        return self.outcome == "NEEDS_USER_DECISION"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "topic": self.topic,
            "file": self.file,
            "finding": self.finding,
            "coder_reason": self.coder_reason,
            "outcome": self.outcome,
            "summary": self.summary,
            "recommended_action": self.recommended_action,
            "rounds_used": self.rounds_used,
            "evidence_urls": list(self.evidence_urls),
            "qa_evidence": self.qa_evidence,
            "transcript": list(self.transcript),
            "user_guidance": self.user_guidance,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DisputeResolution":
        return cls(
            topic=str(data.get("topic") or ""),
            file=str(data.get("file") or ""),
            finding=str(data.get("finding") or ""),
            coder_reason=str(data.get("coder_reason") or ""),
            outcome=str(data.get("outcome") or "NEEDS_USER_DECISION"),
            summary=str(data.get("summary") or ""),
            recommended_action=str(data.get("recommended_action") or ""),
            rounds_used=int(data.get("rounds_used") or 0),
            evidence_urls=list(data.get("evidence_urls") or []),
            qa_evidence=str(data.get("qa_evidence") or ""),
            transcript=list(data.get("transcript") or []),
            user_guidance=str(data.get("user_guidance") or ""),
        )


def _extract_urls(text: str) -> List[str]:
    seen: set[str] = set()
    urls: List[str] = []
    for match in _URL_RE.findall(text or ""):
        clean = match.rstrip(".,;:")
        if clean and clean not in seen:
            seen.add(clean)
            urls.append(clean)
    return urls


def _dedupe_urls(*groups: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for group in groups:
        for url in group:
            clean = str(url or "").strip().rstrip(".,;:")
            if clean and clean not in seen:
                seen.add(clean)
                out.append(clean)
    return out


def parse_review_rebuttals(response_text: str) -> List[ReviewRebuttal]:
    """Parse ``[REBUTTAL: <topic>] ... [/REBUTTAL]`` blocks from Coder's revision response."""
    if not response_text or "[REBUTTAL" not in response_text.upper():
        return []

    rebuttals: List[ReviewRebuttal] = []
    for match in _REBUTTAL_BLOCK_RE.finditer(response_text):
        header_topic = (match.group(1) or "").strip()
        body = (match.group(2) or "").strip()
        if not body:
            continue

        # Support JSON payload inside [REBUTTAL]...[/REBUTTAL]
        if body.startswith("{") and body.endswith("}"):
            try:
                parsed = json.loads(body)
                if isinstance(parsed, dict):
                    topic = str(
                        parsed.get("topic") or header_topic or parsed.get("file") or "dispute"
                    ).strip()
                    finding = str(parsed.get("finding") or "").strip()
                    reason = str(parsed.get("reason") or parsed.get("reasoning") or "").strip()
                    if finding or reason:
                        raw_urls = parsed.get("evidence_urls")
                        urls = (
                            [str(u).strip() for u in raw_urls if str(u).strip()]
                            if isinstance(raw_urls, list)
                            else _extract_urls(str(parsed.get("evidence") or ""))
                        )
                        rebuttals.append(
                            ReviewRebuttal(
                                topic=topic,
                                file=str(
                                    parsed.get("file")
                                    or (
                                        header_topic
                                        if "/" in header_topic or "." in header_topic
                                        else ""
                                    )
                                ).strip(),
                                finding=finding or topic,
                                reason=reason or finding,
                                evidence_urls=urls,
                                qa_evidence=str(parsed.get("qa_evidence") or "").strip(),
                            )
                        )
                        continue
            except ValueError:
                pass

        fields: Dict[str, str] = {}
        current_key: Optional[str] = None
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            kv = re.match(
                r"^(file|topic|finding|reason|reasoning|evidence|qa[_\s]*evidence)\s*:\s*(.*)$",
                line,
                re.IGNORECASE,
            )
            if kv:
                key = kv.group(1).lower().replace(" ", "_")
                if key == "reasoning":
                    key = "reason"
                current_key = key
                fields[key] = kv.group(2).strip()
            elif current_key:
                fields[current_key] = f"{fields[current_key]} {line}".strip()
            else:
                fields["reason"] = f"{fields.get('reason', '')} {line}".strip()

        finding = fields.get("finding", "").strip()
        reason = fields.get("reason", "").strip()
        if not finding and not reason:
            continue
        evidence_text = fields.get("evidence", "")
        topic = fields.get("topic") or header_topic or fields.get("file") or finding[:80]
        file_val = fields.get("file") or (
            header_topic if ("/" in header_topic or "." in header_topic) else ""
        )
        rebuttals.append(
            ReviewRebuttal(
                topic=topic.strip(),
                file=file_val.strip(),
                finding=finding or topic.strip(),
                reason=reason or finding,
                evidence_urls=_extract_urls(f"{evidence_text} {reason}"),
                qa_evidence=fields.get("qa_evidence", "").strip(),
            )
        )
    return rebuttals


def _summarize_qa_evidence(qa_report: Optional[Dict[str, Any]], explicit_qa: str = "") -> str:
    parts: List[str] = []
    if explicit_qa.strip():
        parts.append(explicit_qa.strip())
    if isinstance(qa_report, dict) and qa_report:
        passed = bool(qa_report.get("passed"))
        compiled = bool(qa_report.get("compiled"))
        built = bool(qa_report.get("built"))
        tests_passed = bool(qa_report.get("tests_passed"))
        tests_run = int(qa_report.get("tests_run") or 0)
        cmd = str(qa_report.get("test_command") or "").strip()
        summary = str(qa_report.get("summary") or "").strip()
        parts.append(
            f"QA Gate: passed={passed}, compiled={compiled}, built={built}, "
            f"tests_passed={tests_passed}, tests_run={tests_run}"
            + (f", command=`{cmd}`" if cmd else "")
            + (f", summary={summary}" if summary else "")
        )
    return " | ".join(parts)


def _has_grounded_evidence(
    official_urls: Sequence[str],
    official_text: str,
    qa_report: Optional[Dict[str, Any]],
) -> bool:
    """Require either authoritative documentation or a passing compiler/QA report."""
    has_auth_url = any(is_authoritative_url(u) for u in official_urls)
    has_qa_pass = bool(isinstance(qa_report, dict) and qa_report.get("passed"))
    has_official_body = bool(official_text and official_text.strip())
    return has_auth_url or has_qa_pass or has_official_body


def resolve_single_dispute(
    rebuttal: ReviewRebuttal,
    *,
    coder_agent: Any,
    reviewer_agent: Any,
    researcher_agent: Any,
    task_description: str,
    generated_files: Dict[str, str],
    qa_report: Optional[Dict[str, Any]] = None,
    tech_context: Optional[Dict[str, Any]] = None,
    task_name: Optional[str] = None,
    max_rounds: Optional[int] = None,
) -> DisputeResolution:
    """Resolve one disputed Reviewer finding through bounded Coder <-> Reviewer discussion."""
    cap = (
        max(1, int(max_rounds))
        if max_rounds is not None
        else max(1, int(getattr(config, "REVIEW_REBUTTAL_MAX_ROUNDS", 5)))
    )
    qa_evidence = _summarize_qa_evidence(qa_report, rebuttal.qa_evidence)

    # Step 1: Consult Researcher for authoritative documentation on the disputed topic
    official_urls: List[str] = [u for u in rebuttal.evidence_urls if is_authoritative_url(u)]
    official_evidence = ""
    if researcher_agent is not None and hasattr(researcher_agent, "consult"):
        try:
            tech_stack: Dict[str, str] = {}
            if isinstance(tech_context, dict):
                for key in ("language", "framework", "build_tool"):
                    val = str(tech_context.get(key) or "").strip()
                    if val:
                        tech_stack[key] = val
            trace = researcher_agent.consult(
                query=(
                    f"Verify disputed code review claim for {rebuttal.topic}: "
                    f"Reviewer finding: {rebuttal.finding}. Coder rebuttal: {rebuttal.reason}"
                ),
                caller_agent="CoderRebuttal",
                stage="review_rebuttal",
                tech_stack=tech_stack or None,
                context_summary=f"{rebuttal.file or rebuttal.topic} | {qa_evidence}"[:300],
                task_name=task_name,
            )
            if trace is not None:
                official_evidence = format_research_context(trace)
                trace_urls = [
                    str(src.get("url") or "").strip()
                    for src in (getattr(trace, "sources", None) or [])
                    if isinstance(src, dict) and src.get("url")
                ]
                official_urls = _dedupe_urls(official_urls, trace_urls)
        except Exception:
            official_evidence = ""

    # Guardrail: reject memory-only rebuttals with zero official docs and zero passing QA proof
    if not _has_grounded_evidence(official_urls, official_evidence, qa_report):
        return DisputeResolution(
            topic=rebuttal.topic,
            file=rebuttal.file,
            finding=rebuttal.finding,
            coder_reason=rebuttal.reason,
            outcome="UPHELD_INSUFFICIENT_EVIDENCE",
            summary=(
                "Rebuttal rejected: neither authoritative official documentation nor a passing "
                "QA build/test report was available to substantiate the dispute."
            ),
            recommended_action=f"Apply the Reviewer's fix for: {rebuttal.finding}",
            rounds_used=0,
            evidence_urls=official_urls,
            qa_evidence=qa_evidence,
            transcript=[],
        )

    transcript: List[Dict[str, Any]] = [
        {
            "round": 0,
            "speaker": "Coder",
            "stance": "REBUT",
            "reasoning": rebuttal.reason,
            "evidence_urls": list(official_urls),
        }
    ]

    # Step 2: Bounded collaborative discussion (max `cap` rounds)
    rounds_used = 0
    for round_idx in range(1, cap + 1):
        rounds_used = round_idx
        rev_turn: RebuttalRoundResponse = reviewer_agent.evaluate_rebuttal_round(
            topic=rebuttal.topic,
            finding=rebuttal.finding,
            round_number=round_idx,
            max_rounds=cap,
            transcript=transcript,
            official_evidence=official_evidence,
            qa_evidence=qa_evidence,
            generated_files=generated_files,
            task_description=task_description,
        )
        official_urls = _dedupe_urls(official_urls, rev_turn.evidence_urls)
        transcript.append(
            {
                "round": round_idx,
                "speaker": "Reviewer",
                "stance": rev_turn.stance,
                "reasoning": rev_turn.reasoning,
                "evidence_urls": list(rev_turn.evidence_urls),
            }
        )
        if rev_turn.stance == "CONCEDE":
            return DisputeResolution(
                topic=rebuttal.topic,
                file=rebuttal.file,
                finding=rebuttal.finding,
                coder_reason=rebuttal.reason,
                outcome="WITHDRAWN_BY_REVIEWER",
                summary=rev_turn.reasoning
                or "Reviewer withdrew the finding after evidence review.",
                recommended_action="Keep existing implementation; finding withdrawn by Reviewer.",
                rounds_used=rounds_used,
                evidence_urls=official_urls,
                qa_evidence=qa_evidence,
                transcript=transcript,
            )

        if round_idx >= cap:
            break

        coder_turn: RebuttalRoundResponse = coder_agent.evaluate_rebuttal_round(
            topic=rebuttal.topic,
            finding=rebuttal.finding,
            round_number=round_idx,
            max_rounds=cap,
            transcript=transcript,
            official_evidence=official_evidence,
            qa_evidence=qa_evidence,
            generated_files=generated_files,
            task_description=task_description,
        )
        official_urls = _dedupe_urls(official_urls, coder_turn.evidence_urls)
        transcript.append(
            {
                "round": round_idx,
                "speaker": "Coder",
                "stance": coder_turn.stance,
                "reasoning": coder_turn.reasoning,
                "evidence_urls": list(coder_turn.evidence_urls),
            }
        )
        if coder_turn.stance == "CONCEDE":
            return DisputeResolution(
                topic=rebuttal.topic,
                file=rebuttal.file,
                finding=rebuttal.finding,
                coder_reason=rebuttal.reason,
                outcome="CONCEDED_BY_CODER",
                summary=coder_turn.reasoning or "Coder conceded after collaborative review.",
                recommended_action=f"Apply the Reviewer's fix for: {rebuttal.finding}",
                rounds_used=rounds_used,
                evidence_urls=official_urls,
                qa_evidence=qa_evidence,
                transcript=transcript,
            )

    # Step 3: Max rounds reached without convergence -> Researcher authoritative tie-breaker
    verdict: Optional[ResearcherArbiterVerdict] = None
    if researcher_agent is not None and hasattr(researcher_agent, "arbitrate_review_dispute"):
        verdict = researcher_agent.arbitrate_review_dispute(
            topic=rebuttal.topic,
            finding=rebuttal.finding,
            coder_reason=rebuttal.reason,
            transcript=transcript,
            official_evidence=official_evidence,
            qa_evidence=qa_evidence,
            tech_context=tech_context,
            task_name=task_name,
        )

    if verdict is not None:
        official_urls = _dedupe_urls(official_urls, verdict.evidence_urls)
        transcript.append(
            {
                "round": rounds_used,
                "speaker": "ResearcherArbiter",
                "stance": verdict.ruling,
                "conclusive": verdict.conclusive,
                "reasoning": verdict.summary,
                "evidence_urls": list(verdict.evidence_urls),
            }
        )
        if verdict.conclusive and verdict.ruling == "WITHDRAW_FINDING":
            return DisputeResolution(
                topic=rebuttal.topic,
                file=rebuttal.file,
                finding=rebuttal.finding,
                coder_reason=rebuttal.reason,
                outcome="WITHDRAWN_BY_RESEARCHER",
                summary=verdict.summary
                or "Researcher ruled to withdraw finding per official docs.",
                recommended_action=verdict.recommended_action
                or "Keep existing implementation per Researcher ruling.",
                rounds_used=rounds_used,
                evidence_urls=official_urls,
                qa_evidence=qa_evidence,
                transcript=transcript,
            )
        if verdict.conclusive and verdict.ruling == "UPHOLD_FINDING":
            return DisputeResolution(
                topic=rebuttal.topic,
                file=rebuttal.file,
                finding=rebuttal.finding,
                coder_reason=rebuttal.reason,
                outcome="UPHELD_BY_RESEARCHER",
                summary=verdict.summary or "Researcher ruled to uphold finding per official docs.",
                recommended_action=verdict.recommended_action
                or f"Apply the Reviewer's fix for: {rebuttal.finding}",
                rounds_used=rounds_used,
                evidence_urls=official_urls,
                qa_evidence=qa_evidence,
                transcript=transcript,
            )

    # Step 4: Inconclusive after max rounds + Researcher -> escalate to user HITL
    return DisputeResolution(
        topic=rebuttal.topic,
        file=rebuttal.file,
        finding=rebuttal.finding,
        coder_reason=rebuttal.reason,
        outcome="NEEDS_USER_DECISION",
        summary=(
            (verdict.summary if verdict is not None and verdict.summary else "")
            or f"Unresolved after {rounds_used} collaborative round(s) and Researcher found no conclusive official guidance."
        ),
        recommended_action="Ask the user whether to withdraw or uphold this finding.",
        rounds_used=rounds_used,
        evidence_urls=official_urls,
        qa_evidence=qa_evidence,
        transcript=transcript,
    )


def apply_user_dispute_decision(
    resolution: DisputeResolution, user_reply: str
) -> DisputeResolution:
    """Apply a user HITL reply ('withdraw', 'uphold', or custom guidance) to a pending dispute."""
    reply = (user_reply or "").strip()
    low = reply.lower()
    if low in ("w", "withdraw", "keep", "coder", "dismiss", "skip", "1"):
        resolution.outcome = "WITHDRAWN_BY_USER"
        resolution.user_guidance = reply or "withdraw"
        resolution.summary = f"User decided to withdraw the finding ({resolution.user_guidance})."
        resolution.recommended_action = "Keep existing implementation per user decision."
    elif low in ("u", "uphold", "fix", "reviewer", "apply", "2"):
        resolution.outcome = "UPHELD_BY_USER"
        resolution.user_guidance = reply or "uphold"
        resolution.summary = f"User decided to uphold the finding ({resolution.user_guidance})."
        resolution.recommended_action = f"Apply the Reviewer's fix for: {resolution.finding}"
    elif reply:
        # Custom user instruction -> treat as actionable fix guidance for Coder
        resolution.outcome = "UPHELD_BY_USER"
        resolution.user_guidance = reply
        resolution.summary = f"User provided custom resolution guidance: {reply}"
        resolution.recommended_action = reply
    else:
        resolution.outcome = "UNRESOLVED_NON_INTERACTIVE"
        resolution.summary = "No user decision supplied for inconclusive dispute."
    resolution.transcript.append(
        {
            "round": resolution.rounds_used,
            "speaker": "User",
            "stance": resolution.outcome,
            "reasoning": resolution.summary,
        }
    )
    return resolution


def format_resolved_disputes_for_reviewer(resolutions: Sequence[DisputeResolution]) -> str:
    """Format resolved disputes so Reviewer does not repeat withdrawn findings."""
    if not resolutions:
        return ""
    lines = [
        "[Resolved Review Disputes (BINDING)]:",
        "Respect the rulings below. Do NOT repeat or reject code for any WITHDRAWN finding.",
    ]
    for item in resolutions:
        status = (
            "WITHDRAWN" if item.is_withdrawn else ("UPHELD" if item.is_upheld else item.outcome)
        )
        urls = f" | Sources: {', '.join(item.evidence_urls[:3])}" if item.evidence_urls else ""
        lines.append(
            f"- [{status}] ({item.outcome}, rounds={item.rounds_used}) {item.topic}: "
            f"Finding='{item.finding}' -> {item.summary}{urls}"
        )
    return "\n".join(lines)


def format_upheld_disputes_for_coder(resolutions: Sequence[DisputeResolution]) -> str:
    """Build a targeted fix nudge for any disputed findings that were upheld."""
    upheld = [r for r in resolutions if r.is_upheld]
    if not upheld:
        return ""
    lines = [
        "The following disputed Reviewer finding(s) were UPHELD after collaborative discussion / "
        "official documentation verification. Apply these fixes now and output the complete updated `[FILE: path]` blocks:"
    ]
    for item in upheld:
        urls = f" (Sources: {', '.join(item.evidence_urls[:3])})" if item.evidence_urls else ""
        lines.append(
            f"- [{item.outcome}] {item.topic}: {item.finding}\n"
            f"  Required action: {item.recommended_action or item.summary}{urls}"
        )
    return "\n".join(lines)
