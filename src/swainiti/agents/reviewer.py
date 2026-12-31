from typing import Any, Dict, List, Optional

from swainiti.agents.base import BaseAgent, apply_grounding_policy
from swainiti.research_trace import format_research_context
from swainiti.schemas import (
    RebuttalRoundInput,
    RebuttalRoundResponse,
    RebuttalStance,
    ReviewInput,
    ReviewOutput,
    parse_json_model,
)
from swainiti.todo import write_todo_file


class ReviewerAgent(BaseAgent):
    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "Reviewer", model_client, repo_path=repo_path, allowed_directory=allowed_directory
        )
        self.last_review_output: Optional[ReviewOutput] = None

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        base = (
            "You are a Senior Reviewer Agent. Your job is to review the code generated for the task "
            "with a strict focus on clean code practices and technical correctness.\n\n"
            "CLEAN CODE AUDITING CRITERIA:\n"
            "1. Readability & Naming: Are variables, functions, and classes descriptively and consistently named?\n"
            "2. Modularity & Design: Is the code modular? Are functions doing only one thing (Single Responsibility)?\n"
            "3. Documentation & Type Hints: Are public interfaces properly documented with docstrings and types?\n"
            "4. Correctness & Quality: Are there syntax errors, logic bugs, swallowed errors, or code duplication?\n"
            "5. Language & Framework Conformance: Verify that the code strictly adheres to the requested programming language, "
            "framework, versions, and build ecosystem in [Technology & Build Context] and any [Version-Specific Reference Examples]. "
            "Flag any incorrect language substitutions or deprecated/incorrect APIs as a critical failure.\n"
            "6. Build Completeness: For bootstrapped projects, verify all required build and wrapper files are present.\n"
            "7. Automated Test Quality & Coverage (MANDATORY): Audit BOTH production source code AND automated test code together. "
            "Verify that tests meaningfully exercise requirements, error paths, and edge cases from the specification. "
            "REJECT missing tests, trivial/no-op assertions (`assert True`), skipped/disabled tests, or tests that mock away the core behavior under test.\n"
            "8. Resolved Review Disputes (BINDING): If `[Resolved Review Disputes (BINDING)]` appears in the prompt, "
            "strictly honor every WITHDRAWN ruling — NEVER repeat or reject code for a finding already withdrawn by "
            "official documentation, Researcher tie-breaker, or User decision.\n\n"
            "OUTPUT FORMAT (JSON ONLY):\n"
            'Return ONLY valid JSON matching `{"approved": true|false, "summary": "...", "findings": [{"severity": "CRITICAL|MAJOR|MINOR|SUGGESTION", "file": "...", "summary": "...", "suggestion": "..."}]}`.\n'
            "- Set `approved: true` when there are NO `CRITICAL` or `MAJOR` defects (you may leave `findings: []` or include non-blocking `MINOR`/`SUGGESTION` notes).\n"
            "- Set `approved: false` ONLY when at least one `CRITICAL` or `MAJOR` defect requires Coder revisions, and list specific actionable findings (file path, issue, and exact fix instruction).\n"
            "- Do NOT block approval (`approved: false`) solely for `MINOR` or `SUGGESTION` style nits when automated tests pass and requirements are met.\n"
            "- Do NOT embed entire rewritten source files inside JSON strings; describe exact fixes cleanly in `findings`."
        )
        gen_files = kwargs.get("generated_files")
        file_keys = gen_files.keys() if isinstance(gen_files, dict) else None
        return self._append_tech_skills(
            base,
            "reviewer",
            task_description=str(kwargs.get("task_description") or ""),
            files=file_keys,
        )

    @staticmethod
    def _is_build_wrapper_boilerplate(filepath: str) -> bool:
        """Return True for generated Maven/Gradle wrapper scripts that add noise to review prompts."""
        norm = str(filepath or "").replace("\\", "/").lstrip("./").lower()
        name = norm.rsplit("/", 1)[-1]
        if name in {"mvnw", "mvnw.cmd", "gradlew", "gradlew.bat"}:
            return True
        return norm.startswith((".mvn/wrapper/", "gradle/wrapper/"))

    def _format_blocks_context(
        self,
        file_blocks: Optional[Dict[str, List[Dict[str, Any]]]],
        included_files: Optional[Dict[str, str]] = None,
    ) -> str:
        if not file_blocks:
            return ""
        formatted = "\n\nTarget File and Line Blocks to Review:\n"
        for filepath, blocks in file_blocks.items():
            if self._is_build_wrapper_boilerplate(filepath):
                continue
            formatted += f"--- FILE: {filepath} ---\n"
            already_in_prompt = bool(included_files and filepath in included_files)
            for block in blocks:
                s_line = block.get("start_line", 1)
                e_line = block.get("end_line", s_line)
                tag = str(block.get("tag", "modified"))
                # Avoid doubling prompt tokens by re-printing entire newly added files
                # that are already included verbatim in `Generated Files to Review` above.
                if already_in_prompt and tag.lower() in {"added", "created", "new"}:
                    formatted += (
                        f"[Block: Lines {s_line}-{e_line} ({tag})] (full file shown above)\n"
                    )
                else:
                    formatted += f"[Block: Lines {s_line}-{e_line} ({tag})]\n"
                    code = block.get("code", "")
                    formatted += f"{code}\n"
        return formatted

    @staticmethod
    def _compact_spec_for_review(plan_or_spec: str, files_chars: int) -> str:
        """Keep the spec concise when reviewing large multi-file codebases."""
        if files_chars <= 14_000 or len(plan_or_spec) <= 4_500:
            return plan_or_spec
        head = plan_or_spec[:2_600].rstrip()
        marker = "## Automated Testing Specification"
        idx = plan_or_spec.find(marker)
        if idx != -1 and idx >= 2_600:
            test_section = plan_or_spec[idx : idx + 1_600].rstrip()
            return f"{head}\n\n[...middle of specification omitted to preserve full file context...]\n\n{test_section}"
        return f"{head}\n\n[...specification truncated to preserve full file context...]"

    def _build_prompt(
        self,
        task_description: str,
        generated_files: Dict[str, str],
        history: Optional[List[str]] = None,
        plan_or_spec: Optional[str] = None,
        file_blocks: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        qa_report: Optional[Dict[str, Any]] = None,
        resolved_disputes: str = "",
    ) -> str:
        history_context = self._format_history(history)
        review_files = {
            fp: content
            for fp, content in generated_files.items()
            if not self._is_build_wrapper_boilerplate(fp)
        }
        effective_review_files = review_files or generated_files
        files_context = self._format_files_context(effective_review_files)
        blocks_context = self._format_blocks_context(
            file_blocks, included_files=effective_review_files
        )
        spec_context = ""
        if plan_or_spec:
            effective_spec = self._compact_spec_for_review(plan_or_spec, len(files_context))
            spec_context = f"\n\nImplementation Plan/Specification:\n{effective_spec}"
        qa_context = ""
        if qa_report:
            qa_context = (
                "\n\nQA Build & Automated Test Verification Report:\n"
                f"- Passed: {qa_report.get('passed')}\n"
                f"- Compiled: {qa_report.get('compiled')} | Built: {qa_report.get('built')} | Tests Passed: {qa_report.get('tests_passed')}\n"
                f"- Tests Run: {qa_report.get('tests_run', 0)} (failures={qa_report.get('failures', 0)}, errors={qa_report.get('errors', 0)})\n"
                f"- Command: {qa_report.get('test_command', '')}\n"
                f"- Summary: {qa_report.get('summary', '')}"
            )

        manifest_lines = [f"- {fp}" for fp in sorted(generated_files.keys())]
        manifest_block = (
            "\n\nGenerated Files Manifest:\n" + "\n".join(manifest_lines) if manifest_lines else ""
        )

        disputes_block = f"\n\n{resolved_disputes.strip()}" if resolved_disputes.strip() else ""

        return (
            f"User Task: {task_description}{history_context}{spec_context}{qa_context}{disputes_block}{manifest_block}\n\n"
            f"Generated Files to Review (Source + Automated Tests):\n{files_context}"
            f"{blocks_context}\n\n"
            "Please review BOTH the production source code and automated test code for correctness, "
            "meaningful test coverage, edge cases, logical bugs, and clean code practices. "
            'Return ONLY valid JSON matching `{"approved": true|false, "summary": "...", "findings": [...]}`.'
        )

    def run(
        self,
        task_description: str,
        generated_files: Dict[str, str],
        history: Optional[List[str]] = None,
        plan_or_spec: Optional[str] = None,
        file_blocks: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        task_name: Optional[str] = None,
        qa_report: Optional[Dict[str, Any]] = None,
        resolved_disputes: str = "",
    ) -> str:
        self._record_agent_run()
        research_trace = self.consult_researcher(
            query=f"Verify official standards, APIs, and best practices for reviewing: {task_description}",
            stage="review",
            context_summary=", ".join(sorted(generated_files.keys())) if generated_files else "",
            task_name=task_name,
        )
        system_instruction = self._build_system_instruction(
            task_description=task_description,
            generated_files=generated_files,
        )
        prompt = self._build_prompt(
            task_description=task_description,
            generated_files=generated_files,
            history=history,
            plan_or_spec=plan_or_spec,
            file_blocks=file_blocks,
            qa_report=qa_report,
            resolved_disputes=resolved_disputes,
        )
        research_context = (
            format_research_context(research_trace) if research_trace is not None else ""
        )
        if research_context:
            prompt = f"{prompt}\n\n{research_context}"
        review_in = ReviewInput(
            task_description=task_description,
            generated_files=generated_files,
            plan_or_spec=plan_or_spec or "",
            history=list(history or []),
            file_blocks=dict(file_blocks or {}),
            qa_report=dict(qa_report) if qa_report else None,
            research_context=research_context,
            resolved_disputes=resolved_disputes,
        )
        parsed_review, raw_response = self._generate_structured(
            input_schema=ReviewInput,
            output_schema=ReviewOutput,
            input_data=review_in,
            system_instruction=system_instruction,
            rendered_prompt=prompt,
            phase="review",
        )
        if parsed_review is not None:
            parsed_review = self._normalize_review_approval(parsed_review)
        self.last_review_output = parsed_review
        response = (
            self.format_review_output(parsed_review) if parsed_review is not None else raw_response
        )
        decision = "APPROVED" if self.is_approved(response) else "REVISIONS_REQUESTED"
        self.record_research_outcome(
            research_trace,
            response,
            task_name=task_name,
            output_artifacts=[f"review:{decision}"],
        )

        if task_name:
            approved = self.is_approved(response)
            status_box = "x" if approved else " "
            todo_text = (
                f"# Todo Progress for task: {task_name} (reviewer)\n"
                f"- [x] Audit code line blocks against clean code guidelines\n"
                f"- [x] Check syntax and logic correctness\n"
                f"- [{status_box}] Review decision: {'APPROVED' if approved else 'REVISIONS_REQUESTED'}\n"
            )
            write_todo_file(self.repo_path, task_name, "reviewer", todo_text)

        return response

    def _format_history(self, history: Optional[List[str]]) -> str:
        if not history:
            return ""
        return "\n\nPrevious Conversation History:\n" + "\n".join(history)

    def _format_files_context(self, files: Dict[str, str]) -> str:
        if not files:
            return ""
        formatted_files = ""
        for filepath, content in files.items():
            formatted_files += f"--- FILE: {filepath} ---\n{content}\n\n"
        return formatted_files

    @staticmethod
    def _normalize_review_approval(review: ReviewOutput) -> ReviewOutput:
        """Approve reviews whose only reported findings are non-blocking MINOR/SUGGESTION nits."""
        if review.approved or not review.findings:
            return review
        blocking = {"CRITICAL", "MAJOR"}
        has_blocking = any(
            str(f.severity or "").strip().upper() in blocking for f in review.findings
        )
        if not has_blocking:
            return review.model_copy(update={"approved": True})
        return review

    @staticmethod
    def format_review_output(review: ReviewOutput) -> str:
        """Render a structured ``ReviewOutput`` into a readable review report for UI/Coder feedback."""
        lines: List[str] = []
        if review.summary:
            lines.append(review.summary.strip())
        if review.findings:
            lines.append("")
            lines.append("Findings:")
            for finding in review.findings:
                loc = f" `{finding.file}`" if finding.file else ""
                suggestion = f" — Fix: {finding.suggestion}" if finding.suggestion else ""
                lines.append(f"- [{finding.severity}]{loc}: {finding.summary}{suggestion}")
        lines.append("")
        lines.append("APPROVED" if review.approved else "REVISIONS_REQUESTED")
        return "\n".join(lines).strip()

    def is_approved(self, response_text: str) -> bool:
        """Parse structured ``ReviewOutput`` JSON or legacy prose to determine approval."""
        parsed = parse_json_model(response_text, ReviewOutput)
        if parsed is not None:
            return bool(parsed.approved)
        upper = (response_text or "").upper()
        if "REVISIONS_REQUESTED" in upper or "NOT APPROVED" in upper:
            return False
        return "APPROVED" in upper

    def evaluate_rebuttal_round(
        self,
        *,
        topic: str,
        finding: str,
        round_number: int,
        max_rounds: int,
        transcript: List[Dict[str, Any]],
        official_evidence: str = "",
        qa_evidence: str = "",
        generated_files: Optional[Dict[str, str]] = None,
        task_description: str = "",
    ) -> RebuttalRoundResponse:
        """Collaboratively evaluate a Coder rebuttal backed by official docs and QA proof."""
        self._record_agent_run()
        system_instruction = apply_grounding_policy(
            "You are the Senior Reviewer Agent participating in a collaborative, evidence-based "
            "review discussion with the Coder Agent.\n"
            "- Examine the Coder's rebuttal, official documentation, and passing compiler/QA report "
            "objectively.\n"
            "- If official documentation and passing compiler/test proof contradict your prior "
            'finding, return `stance: "CONCEDE"` with `requires_code_change: false` to withdraw it.\n'
            "- If the finding still holds based on verified evidence or concrete defects, return "
            '`stance: "MAINTAIN"` with `requires_code_change: true` and explain clearly why.\n'
            'Respond ONLY with JSON matching `{"stance": "CONCEDE|MAINTAIN", "reasoning": "...", '
            '"evidence_urls": [...], "requires_code_change": true|false}`.'
        )
        history_lines = "\n".join(
            f"- Round {t.get('round', 0)} ({t.get('speaker', '?')} | {t.get('stance', '')}): "
            f"{t.get('reasoning', '')}"
            for t in transcript
        )
        prompt = (
            f"Disputed Topic: {topic}\n"
            f"Your Prior Finding: {finding}\n"
            f"Round: {round_number} of {max_rounds}\n\n"
            f"Discussion So Far:\n{history_lines or '- none'}\n\n"
            + (
                f"Official Documentation Evidence:\n{official_evidence}\n\n"
                if official_evidence
                else ""
            )
            + (f"QA / Compiler Proof:\n{qa_evidence}\n\n" if qa_evidence else "")
            + "Decide objectively whether to CONCEDE (withdraw the finding) or MAINTAIN it."
        )
        round_in = RebuttalRoundInput(
            topic=topic,
            finding=finding,
            round_number=round_number,
            max_rounds=max_rounds,
            transcript=list(transcript),
            official_evidence=official_evidence,
            qa_evidence=qa_evidence,
        )
        parsed, raw = self._generate_structured(
            input_schema=RebuttalRoundInput,
            output_schema=RebuttalRoundResponse,
            input_data=round_in,
            system_instruction=system_instruction,
            rendered_prompt=prompt,
            phase="review",
            attempt=round_number,
        )
        if parsed is not None:
            return parsed
        fallback = parse_json_model(raw, RebuttalRoundResponse)
        if fallback is not None:
            return fallback
        stance: RebuttalStance = (
            "CONCEDE"
            if any(k in (raw or "").upper() for k in ("CONCEDE", "WITHDRAW"))
            else "MAINTAIN"
        )
        return RebuttalRoundResponse(
            stance=stance,
            reasoning=(raw or "").strip()[:400],
            requires_code_change=(stance != "CONCEDE"),
        )
