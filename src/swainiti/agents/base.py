import abc
import logging
import os
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

from swainiti import swainiti_config as config
from swainiti.context import get_active_task_context
from swainiti.local_model_selector import resolve_local_model_profile
from swainiti.model_knowledge import resolve_model_backend_and_name
from swainiti.models.adk_bridge import invoke_client_generate, run_adk_structured_agent
from swainiti.models.claude import ClaudeClient
from swainiti.models.gemini import GeminiClient
from swainiti.models.local_llm import LocalOllamaClient
from swainiti.models.usage import ModelUsage, extract_client_usage
from swainiti.research_trace import (
    A2AResearchTrace,
    evaluate_research_fruitfulness,
    update_research_trace_outcome,
)
from swainiti.security.guardrails import load_consumption_budget_from_env
from swainiti.security.injection import UNTRUSTED_DATA_POLICY
from swainiti.security.redaction import redact_secrets
from swainiti.tech_skills import has_detected_skill, render_skill_instructions
from swainiti.telemetry import record_usage_on_current_span
from swainiti.thinking_policy import ThinkingLevel, resolve_thinking_level
from swainiti.token_budget import TokenBudgetResult, enforce_token_budget
from swainiti.workspace import WorkspaceManager

logger = logging.getLogger(__name__)
_TIn = TypeVar("_TIn", bound=BaseModel)
_TOut = TypeVar("_TOut", bound=BaseModel)
_TResult = TypeVar("_TResult")

ANTI_HALLUCINATION_DIRECTIVE = (
    "STRICT GROUNDING & HONESTY POLICY:\n"
    "- NEVER hallucinate, guess, or invent package/crate versions, toolchain component names, "
    "library APIs, CLI flags, config keys, file paths, or command outputs.\n"
    "- Use ONLY facts verified from the workspace, provided context, tool output, or official "
    "verified documentation.\n"
    "- If required information, dependencies, APIs, or a valid approach cannot be verified and "
    "you cannot find a safe way forward, DO NOT fabricate a workaround — explicitly state what "
    "is unknown or blocked and ask the user for clarification or help."
)


def apply_grounding_policy(system_instruction: str) -> str:
    """Append the shared anti-hallucination and untrusted-data hierarchy policy to system prompts."""
    base = (system_instruction or "").rstrip()
    parts: List[str] = [base] if base else []
    if "STRICT GROUNDING & HONESTY POLICY:" not in base:
        parts.append(ANTI_HALLUCINATION_DIRECTIVE)
    if "SECURITY INSTRUCTION HIERARCHY:" not in base:
        parts.append(UNTRUSTED_DATA_POLICY)
    return "\n\n".join(parts)


class BaseAgent(abc.ABC):
    def __init__(
        self,
        name: str,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
        researcher_agent: Optional[Any] = None,
    ):
        self.name = name
        self.model_client = model_client
        self.repo_path = os.path.abspath(repo_path)
        self.allowed_directory = allowed_directory or "."
        self.last_budget_result: Optional[TokenBudgetResult] = None
        self._researcher_agent: Optional[Any] = researcher_agent
        self.research_traces: List[A2AResearchTrace] = []

    def is_local_model(self) -> bool:
        """Return True when this agent is backed by a local LLM client (e.g. Ollama/Gemma)."""
        if self.model_client is None:
            return False
        cls_name = type(self.model_client).__name__.lower()
        return "localgemma" in cls_name or "ollama" in cls_name

    def model_backend_info(self) -> Tuple[str, str]:
        """Return ``(model_backend, model)`` e.g. ``("local", "gemma4:26b-a4b-it-q8_0")``."""
        return resolve_model_backend_and_name(
            self.model_client, is_local_override=self.is_local_model()
        )

    def should_consult_researcher(self, force: bool = False) -> bool:
        """Determine whether this agent should consult ResearcherAgent point-to-point.

        Policy (``SWAINITI_RESEARCHER_MODE``):
        - ``force=True``: always consult
        - ``"off"``: disabled
        - ``"always"``: consult on both local and cloud LLMs
        - ``"auto"`` (default): mandatory on local LLM, optional/skipped on cloud LLMs
        """
        if force:
            return True
        mode = str(getattr(config, "RESEARCHER_MODE", "auto")).strip().lower()
        if mode == "off":
            return False
        if mode == "always":
            return True
        return self.is_local_model()

    def _get_researcher_peer(self) -> Any:
        """Lazily construct a direct peer ResearcherAgent for point-to-point A2A calls."""
        if self._researcher_agent is None:
            from swainiti.agents.researcher import ResearcherAgent

            self._researcher_agent = ResearcherAgent(
                self.model_client,
                repo_path=self.repo_path,
                allowed_directory=self.allowed_directory,
            )
        return self._researcher_agent

    def consult_researcher(
        self,
        query: str,
        *,
        stage: str = "ad_hoc",
        context_summary: str = "",
        task_name: Optional[str] = None,
        force: bool = False,
    ) -> Optional[A2AResearchTrace]:
        """Directly consult ResearcherAgent point-to-point (bypassing the Orchestrator).

        Returns an ``A2AResearchTrace`` when consulted, or ``None`` if skipped by policy.
        """
        if not self.should_consult_researcher(force=force):
            return None
        peer = self._get_researcher_peer()
        backend, model_name = self.model_backend_info()
        try:
            trace: A2AResearchTrace = peer.research(
                query=query,
                caller_agent=self.name,
                stage=stage,
                context_summary=context_summary,
                task_name=task_name,
                model_backend=backend,
                model=model_name,
            )
        except Exception as exc:
            logger.warning(
                "Advisory Researcher consultation failed for %s (%s); continuing without research: %s",
                self.name,
                stage,
                exc,
            )
            return None
        self.research_traces.append(trace)
        return trace

    def record_research_outcome(
        self,
        trace: Optional[A2AResearchTrace],
        caller_output: str,
        *,
        task_name: Optional[str] = None,
        output_artifacts: Optional[List[str]] = None,
    ) -> Optional[A2AResearchTrace]:
        """Record whether a ResearcherAgent consultation was fruitful for the caller's output."""
        if trace is None:
            return None
        evaluated = evaluate_research_fruitfulness(
            trace,
            caller_output,
            output_artifacts=output_artifacts,
        )
        for idx, existing in enumerate(self.research_traces):
            if existing.trace_id == evaluated.trace_id:
                self.research_traces[idx] = evaluated
                break
        update_research_trace_outcome(self.repo_path, task_name, evaluated)
        return evaluated

    @property
    def _workspace(self) -> WorkspaceManager:
        """Return a WorkspaceManager scoped to this agent's repo and allowed directory."""
        return WorkspaceManager(self.repo_path, allowed_directory=self.allowed_directory)

    @property
    def abs_allowed_directory(self) -> str:
        """Returns the absolute path of the allowed directory."""
        return self._workspace.abs_allowed_directory

    @staticmethod
    def _is_windows_drive_path(path: str) -> bool:
        return WorkspaceManager._is_windows_drive_path(path)

    @staticmethod
    def _is_unc_path(path: str) -> bool:
        return WorkspaceManager._is_unc_path(path)

    def _prepare_workspace_path(self, file_path: str) -> Optional[str]:
        """Prepare a path for joining with repo_path, rejecting cross-OS absolute escapes."""
        return self._workspace._prepare_workspace_path(file_path)

    def is_path_in_workspace(self, file_path: str) -> bool:
        """Validates that a resolved path resides strictly inside the workspace repository root."""
        return self._workspace.is_path_in_workspace(file_path)

    def is_path_under_allowed_directory(self, file_path: str) -> bool:
        """Validates that a resolved path resides strictly inside the allowed directory for reading."""
        return self._workspace.is_path_under_allowed_directory(file_path)

    @abc.abstractmethod
    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        """Subclasses must implement this to return the system instructions."""
        pass

    @abc.abstractmethod
    def _build_prompt(self, *args: Any, **kwargs: Any) -> str:
        """Subclasses must implement this to return the user prompt."""
        pass

    def _render_tech_skills(
        self,
        role: str,
        *,
        task_description: str = "",
        files: Optional[Iterable[str]] = None,
    ) -> str:
        """Render stack-specific guidance for ``role`` from the active TaskContext and inputs."""
        active_tc = get_active_task_context()
        tech_context = active_tc.tech_context if active_tc is not None else None
        bootstrap_config = active_tc.bootstrap_config if active_tc is not None else None
        effective_task = task_description or (active_tc.task if active_tc is not None else "")
        return render_skill_instructions(
            role,
            tech_context=tech_context,
            bootstrap_config=bootstrap_config,
            task_description=effective_task,
            files=files,
        )

    def _append_tech_skills(
        self,
        base_instruction: str,
        role: str,
        *,
        task_description: str = "",
        files: Optional[Iterable[str]] = None,
    ) -> str:
        """Append dynamically detected stack guidance and grounding policy to ``base_instruction``."""
        grounded = apply_grounding_policy(base_instruction)
        skill_block = self._render_tech_skills(
            role,
            task_description=task_description,
            files=files,
        )
        if not skill_block:
            return grounded
        return f"{grounded.rstrip()}\n\n{skill_block}"

    def _is_detected_skill(
        self,
        skill_id: str,
        *,
        task_description: str = "",
        files: Optional[Iterable[str]] = None,
    ) -> bool:
        """Return True when ``skill_id`` matches the active TaskContext or inputs."""
        active_tc = get_active_task_context()
        tech_context = active_tc.tech_context if active_tc is not None else None
        bootstrap_config = active_tc.bootstrap_config if active_tc is not None else None
        effective_task = task_description or (active_tc.task if active_tc is not None else "")
        return has_detected_skill(
            skill_id,
            tech_context=tech_context,
            bootstrap_config=bootstrap_config,
            task_description=effective_task,
            files=files,
        )

    def _resolve_context_budget(self) -> int:
        """Resolve the effective context window budget for the active model client."""
        if not config.CONTEXT_BUDGET_ENABLED:
            return 0
        if config.CONTEXT_TOKEN_BUDGET_OVERRIDE is not None:
            return int(config.CONTEXT_TOKEN_BUDGET_OVERRIDE)

        getter = getattr(self.model_client, "get_context_window", None)
        if callable(getter):
            try:
                discovered = getter()
            except Exception:
                discovered = None
            if isinstance(discovered, int) and not isinstance(discovered, bool):
                if discovered > 0:
                    return discovered

        return int(config.CONTEXT_TOKEN_BUDGET)

    def _apply_token_budget(self, prompt: str, system_instruction: str) -> Tuple[str, str, int]:
        """Enforce the resolved context window budget and store ``last_budget_result``."""
        self.last_budget_result = None
        max_context_tokens = self._resolve_context_budget()
        if max_context_tokens <= 0:
            return prompt, system_instruction, max_context_tokens

        budget_result = enforce_token_budget(
            prompt=prompt,
            system_instruction=system_instruction,
            max_context_tokens=max_context_tokens,
            output_reserve_ratio=config.CONTEXT_OUTPUT_RESERVE_RATIO,
        )
        self.last_budget_result = budget_result
        if budget_result.trimmed and budget_result.warning:
            logger.warning("[%s] %s", self.name, budget_result.warning)
        return budget_result.prompt, budget_result.system_instruction, max_context_tokens

    def _resolve_effective_temperature(self, temperature: Optional[float] = None) -> float:
        """Resolve the effective LLM temperature for the active model client."""
        if isinstance(self.model_client, ClaudeClient):
            return config.resolve_llm_temperature(temperature, max_value=1.0)
        if isinstance(self.model_client, GeminiClient):
            return config.resolve_llm_temperature(temperature, max_value=2.0)
        effective = config.resolve_llm_temperature(temperature)
        if isinstance(self.model_client, LocalOllamaClient) and temperature is None:
            profile = resolve_local_model_profile(self.model_client.model)
            if profile.min_temperature is not None:
                effective = max(effective, float(profile.min_temperature))
        return effective

    def _record_agent_run(self) -> None:
        """Record one invocation of this agent on the active TaskContext (even if 0 LLM calls)."""
        active_tc = get_active_task_context()
        if active_tc is not None:
            active_tc.record_agent_run(self.name)

    def _record_model_call(
        self,
        *,
        duration_seconds: float,
        resolved_think: Optional[ThinkingLevel],
        temperature: Optional[float],
        complexity: Optional[str],
        phase: Optional[str],
        max_context_tokens: int,
        usage: Optional[ModelUsage] = None,
        status: str,
        error: str = "",
    ) -> None:
        """Record model-call telemetry on the active TaskContext and OpenTelemetry span."""
        backend_label, resolved_model = self.model_backend_info()
        client_model = resolved_model or str(type(self.model_client).__name__)
        budget = self.last_budget_result
        in_est = budget.estimated_input_tokens if budget is not None else None
        in_tok = usage.input_tokens if usage is not None else (in_est or 0)
        out_tok = usage.output_tokens if usage is not None else 0
        think_tok = usage.thinking_tokens if usage is not None else 0
        tot_tok = usage.total_tokens if usage is not None else (in_tok + out_tok + think_tok)
        usage_src = usage.usage_source if usage is not None else "estimated"
        retries = list(usage.retries) if usage is not None and usage.retries else None

        record_usage_on_current_span(
            agent=self.name,
            model=client_model,
            model_backend=backend_label,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            total_tokens=tot_tok,
            usage_source=usage_src,
            duration_seconds=duration_seconds,
        )

        active_tc = get_active_task_context()
        if active_tc is None:
            return

        active_tc.record_model_call(
            agent=self.name,
            model=client_model,
            provider=type(self.model_client).__name__,
            model_backend=backend_label,
            duration_seconds=duration_seconds,
            thinking_level=(
                resolved_think if isinstance(self.model_client, LocalOllamaClient) else None
            ),
            temperature=temperature,
            complexity=complexity,
            phase=phase,
            input_tokens_est=in_est,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            total_tokens=tot_tok,
            usage_source=usage_src,
            internal_retries=retries,
            context_budget_tokens=max_context_tokens or None,
            trimmed=bool(budget.trimmed) if budget is not None else False,
            status=status,
            error=error,
        )

    def _run_generation_call(
        self,
        *,
        prompt: str,
        system_instruction: str,
        think: Optional[ThinkingLevel],
        temperature: Optional[float],
        complexity: Optional[str],
        phase: Optional[str],
        attempt: int,
        invoke: Callable[[str, str, Optional[ThinkingLevel]], _TResult],
    ) -> _TResult:
        """Apply token budgeting, security checks, resolve thinking level, invoke, and record telemetry."""
        # OWASP LLM06:2026 — enforce configurable per-task token/duration consumption caps.
        budget = load_consumption_budget_from_env()
        if budget.max_tokens > 0 or budget.max_duration_seconds > 0:
            active_ctx = get_active_task_context()
            if active_ctx is not None:
                stats = (
                    active_ctx.execution_stats
                    if isinstance(active_ctx.execution_stats, dict)
                    else {}
                )
                budget.check(
                    total_tokens=int(stats.get("total_tokens") or 0),
                    elapsed_seconds=float(stats.get("total_wall_duration_seconds") or 0.0),
                )

        final_prompt, final_system, max_context_tokens = self._apply_token_budget(
            prompt, system_instruction
        )
        # OWASP LLM02:2026 — scrub accidental secrets before sending prompts to remote cloud LLMs.
        if not isinstance(self.model_client, LocalOllamaClient):
            final_prompt, _ = redact_secrets(final_prompt)
            final_system, _ = redact_secrets(final_system)
        resolved_think = resolve_thinking_level(
            self.name,
            complexity=complexity,
            phase=phase,
            attempt=attempt,
            explicit_override=think,
            global_override=getattr(config, "OLLAMA_THINK", None),
            adaptive_enabled=bool(getattr(config, "OLLAMA_ADAPTIVE_THINKING", True)),
        )
        effective_temp = self._resolve_effective_temperature(temperature)
        t0 = time.monotonic()
        try:
            result = invoke(final_prompt, final_system, resolved_think)
        except Exception as e:
            err_usage = extract_client_usage(
                self.model_client,
                prompt=final_prompt,
                system_instruction=final_system,
                response_text="",
            )
            self._record_model_call(
                duration_seconds=time.monotonic() - t0,
                resolved_think=resolved_think,
                temperature=effective_temp,
                complexity=complexity,
                phase=phase,
                max_context_tokens=max_context_tokens,
                usage=err_usage,
                status="error",
                error=str(e),
            )
            raise RuntimeError(f"Agent {self.name} failed during generation: {e}") from e

        raw_out_text = (
            result[1]
            if isinstance(result, tuple) and len(result) >= 2 and isinstance(result[1], str)
            else (result if isinstance(result, str) else str(result))
        )
        usage = extract_client_usage(
            self.model_client,
            prompt=final_prompt,
            system_instruction=final_system,
            response_text=raw_out_text,
        )
        self._record_model_call(
            duration_seconds=time.monotonic() - t0,
            resolved_think=resolved_think,
            temperature=effective_temp,
            complexity=complexity,
            phase=phase,
            max_context_tokens=max_context_tokens,
            usage=usage,
            status="ok",
        )
        return result

    def _generate(
        self,
        prompt: str,
        system_instruction: str = "",
        *,
        think: Optional[ThinkingLevel] = None,
        temperature: Optional[float] = None,
        complexity: Optional[str] = None,
        phase: Optional[str] = None,
        attempt: int = 1,
    ) -> str:
        """Apply pre-flight token budgeting and invoke the model client."""

        def _invoke(
            final_prompt: str, final_system: str, resolved_think: Optional[ThinkingLevel]
        ) -> str:
            return invoke_client_generate(
                self.model_client,
                final_prompt,
                final_system,
                think=resolved_think if isinstance(self.model_client, LocalOllamaClient) else None,
                temperature=temperature,
            )

        return self._run_generation_call(
            prompt=prompt,
            system_instruction=system_instruction,
            think=think,
            temperature=temperature,
            complexity=complexity,
            phase=phase,
            attempt=attempt,
            invoke=_invoke,
        )

    def _generate_structured(
        self,
        *,
        input_schema: Type[_TIn],
        output_schema: Type[_TOut],
        input_data: _TIn | Dict[str, Any],
        system_instruction: str = "",
        rendered_prompt: Optional[str] = None,
        think: Optional[ThinkingLevel] = None,
        temperature: Optional[float] = None,
        complexity: Optional[str] = None,
        phase: Optional[str] = None,
        attempt: int = 1,
    ) -> Tuple[Optional[_TOut], str]:
        """Validate input/output via ADK ``Agent(input_schema=..., output_schema=...)`` with token budgeting."""
        validated_in = (
            input_data
            if isinstance(input_data, input_schema)
            else input_schema.model_validate(input_data)
        )
        prompt_to_send = (
            rendered_prompt if rendered_prompt is not None else validated_in.model_dump_json()
        )

        def _invoke(
            final_prompt: str, final_system: str, resolved_think: Optional[ThinkingLevel]
        ) -> Tuple[Optional[_TOut], str]:
            return run_adk_structured_agent(
                name=self.name,
                client=self.model_client,
                system_instruction=final_system,
                input_schema=input_schema,
                output_schema=output_schema,
                input_data=validated_in,
                rendered_prompt=final_prompt,
                think=resolved_think,
                temperature=temperature,
            )

        return self._run_generation_call(
            prompt=prompt_to_send,
            system_instruction=system_instruction,
            think=think,
            temperature=temperature,
            complexity=complexity,
            phase=phase,
            attempt=attempt,
            invoke=_invoke,
        )

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Consolidated run method implementing the template pattern.
        Constructs instructions and prompt, then invokes model generation.
        """
        system_instruction = self._build_system_instruction(*args, **kwargs)
        prompt = self._build_prompt(*args, **kwargs)
        return self._generate(prompt, system_instruction)

    def list_files(self, repo_path: Optional[str] = None) -> List[str]:
        return self._workspace.list_files(target_path=repo_path)

    def read_file(self, file_path: str) -> str:
        return self._workspace.read_file(file_path)

    def write_file(self, file_path: str, content: str) -> str:
        return self._workspace.write_file(file_path, content)

    def clean_code_content(self, content: str) -> str:
        content = content.strip()
        while True:
            cleaned = False
            if content.startswith("```"):
                first_line_end = content.find(chr(10))
                if first_line_end != -1:
                    line_content = content[:first_line_end].strip()
                    if line_content.startswith("```"):
                        content = content[first_line_end + 1 :].strip()
                        cleaned = True
            if content.endswith("```"):
                content = content[:-3].strip()
                cleaned = True
            if not cleaned:
                break
        return content

    @staticmethod
    def _infer_single_target_filename(task_description: str) -> Optional[str]:
        """Return the filename if ``task_description`` explicitly mentions one code file."""
        if not task_description:
            return None
        matches = re.findall(
            r"(?<![A-Za-z0-9_./\-])([A-Za-z0-9_./\-]+\.(?:py|js|ts|tsx|jsx|java|kt|go|rs|rb|c|cpp|h|cs|php|sh|html|css|json|ya?ml|toml|xml|md))\b",
            task_description,
        )
        unique = list(dict.fromkeys(m.lstrip("./") for m in matches))
        return unique[0] if len(unique) == 1 else None

    @staticmethod
    def _normalize_parsed_filepath(raw_path: str) -> str:
        """Normalize a parsed file path to a clean workspace-relative POSIX path."""
        cleaned = raw_path.strip().strip("`*_").replace("\\", "/")
        while cleaned.startswith("./"):
            cleaned = cleaned[2:]
        return cleaned.lstrip("/")

    def parse_files(
        self,
        response_text: str,
        fallback_filename: Optional[str] = None,
    ) -> Dict[str, str]:
        pattern = (
            r"\[FILE:\s*`?([^\s\]`]+)`?\s*\][*_`:\s]*(?:\r?\n)*"
            r"```[^\r\n`]*\r?\n(.*?)\r?\n```"
        )
        matches = re.findall(pattern, response_text, re.DOTALL | re.IGNORECASE)
        if not matches:
            fallback_pattern = (
                r"(?m)^(?:#+\s*|[-*]\s*|\*\*)?FILE:\s*`?([^\s`*:\r\n]+)`?[*_`:\s]*"
                r"(?:\r?\n)+```[^\r\n`]*\r?\n(.*?)\r?\n```"
            )
            matches = re.findall(fallback_pattern, response_text, re.DOTALL | re.IGNORECASE)

        files = {}
        for filepath, content in matches:
            norm_path = self._normalize_parsed_filepath(filepath)
            if norm_path:
                files[norm_path] = self.clean_code_content(content)

        if not files and fallback_filename:
            fenced = re.findall(r"```[^\r\n`]*\r?\n(.*?)\r?\n```", response_text, re.DOTALL)
            if len(fenced) == 1 and fenced[0].strip():
                norm_fallback = self._normalize_parsed_filepath(fallback_filename)
                if norm_fallback:
                    files[norm_fallback] = self.clean_code_content(fenced[0])
        return files

    def parse_deletions(self, response_text: str) -> Tuple[List[str], Dict[str, List[str]]]:
        """Parse ``[DELETE: path]`` directives for whole-file or in-file content removal.

        Syntax supported:
        - Whole-file deletion (no fenced block immediately following):
            ``[DELETE: path/to/file.ext]``
        - In-file content deletion (immediately followed by a fenced snippet):
            ``[DELETE: path/to/file.ext]``
            ``````lang
            snippet to remove
            ``````

        Returns ``(file_deletions, content_deletions)`` where ``file_deletions`` is a
        deduplicated list of relative paths to remove and ``content_deletions`` maps
        relative paths to ordered snippets to remove from those files.
        """
        if not response_text:
            return [], {}

        marker_re = re.compile(
            r"\[DELETE:\s*`?([^\s\]`]+)`?\s*\][*_`:\s]*(?:\r?\n|$)",
            re.IGNORECASE,
        )
        fence_re = re.compile(r"\s*```\w*\s*\r?\n(.*?)\r?\n```", re.DOTALL)

        file_deletions: List[str] = []
        content_deletions: Dict[str, List[str]] = {}

        for match in marker_re.finditer(response_text):
            rel_path = match.group(1).strip().replace("\\", "/").lstrip("/")
            if not rel_path:
                continue
            rest = response_text[match.end() :]
            # Check if a fenced snippet immediately follows (allowing blank lines only,
            # stopping if another directive/header starts first).
            fence_match = fence_re.match(rest)
            if fence_match is not None:
                snippet = self.clean_code_content(fence_match.group(1))
                if snippet:
                    content_deletions.setdefault(rel_path, []).append(snippet)
                elif rel_path not in file_deletions:
                    file_deletions.append(rel_path)
            else:
                if rel_path not in file_deletions:
                    file_deletions.append(rel_path)

        return file_deletions, content_deletions
