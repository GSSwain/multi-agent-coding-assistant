import abc
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

from maca import maca_config as config
from maca.context import get_active_task_context
from maca.models.adk_bridge import run_adk_structured_agent
from maca.models.local_gemma import LocalGemmaClient
from maca.research_trace import (
    A2AResearchTrace,
    evaluate_research_fruitfulness,
    update_research_trace_outcome,
)
from maca.thinking_policy import ThinkingLevel, resolve_thinking_level
from maca.token_budget import TokenBudgetResult, enforce_token_budget

logger = logging.getLogger(__name__)
_TIn = TypeVar("_TIn", bound=BaseModel)
_TOut = TypeVar("_TOut", bound=BaseModel)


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

    def should_consult_researcher(self, force: bool = False) -> bool:
        """Determine whether this agent should consult ResearcherAgent point-to-point.

        Policy (``MACA_RESEARCHER_MODE``):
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
            from maca.agents.researcher import ResearcherAgent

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
        trace: A2AResearchTrace = peer.research(
            query=query,
            caller_agent=self.name,
            stage=stage,
            context_summary=context_summary,
            task_name=task_name,
            model_backend="local" if self.is_local_model() else "cloud",
        )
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
    def abs_allowed_directory(self) -> str:
        """Returns the absolute path of the allowed directory."""
        if os.path.isabs(self.allowed_directory):
            return os.path.abspath(self.allowed_directory)
        return os.path.abspath(os.path.join(self.repo_path, self.allowed_directory))

    @staticmethod
    def _is_windows_drive_path(path: str) -> bool:
        stripped = path.strip()
        return len(stripped) >= 2 and stripped[0].isalpha() and stripped[1] == ":"

    @staticmethod
    def _is_unc_path(path: str) -> bool:
        stripped = path.strip()
        return stripped.startswith(("\\\\", "//"))

    def _prepare_workspace_path(self, file_path: str) -> Optional[str]:
        """Prepare a path for joining with repo_path, rejecting cross-OS absolute escapes."""
        stripped = file_path.strip()
        if self._is_unc_path(stripped):
            return None
        if self._is_windows_drive_path(stripped):
            if os.name != "nt":
                return None
            return stripped
        return stripped.replace("\\", "/")

    def is_path_in_workspace(self, file_path: str) -> bool:
        """Validates that a resolved path resides strictly inside the workspace repository root."""
        prepared = self._prepare_workspace_path(file_path)
        if prepared is None:
            return False
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        return self._is_path_safe(abs_path)

    def is_path_under_allowed_directory(self, file_path: str) -> bool:
        """Validates that a resolved path resides strictly inside the allowed directory for reading."""
        prepared = self._prepare_workspace_path(file_path)
        if prepared is None:
            return False
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        if not self._is_path_safe(abs_path):
            return False
        try:
            real_allowed = os.path.realpath(self.abs_allowed_directory)
            real_path = os.path.realpath(abs_path)
            common = os.path.commonpath([real_allowed, real_path])
            return common == real_allowed
        except Exception:
            return False

    @abc.abstractmethod
    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        """Subclasses must implement this to return the system instructions."""
        pass

    @abc.abstractmethod
    def _build_prompt(self, *args: Any, **kwargs: Any) -> str:
        """Subclasses must implement this to return the user prompt."""
        pass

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

    def _generate(
        self,
        prompt: str,
        system_instruction: str = "",
        *,
        think: Optional[ThinkingLevel] = None,
        complexity: Optional[str] = None,
        phase: Optional[str] = None,
        attempt: int = 1,
    ) -> str:
        """Apply pre-flight token budgeting and invoke the model client."""
        final_prompt = prompt
        final_system = system_instruction
        self.last_budget_result = None

        max_context_tokens = self._resolve_context_budget()
        if max_context_tokens > 0:
            budget_result = enforce_token_budget(
                prompt=prompt,
                system_instruction=system_instruction,
                max_context_tokens=max_context_tokens,
                output_reserve_ratio=config.CONTEXT_OUTPUT_RESERVE_RATIO,
            )
            self.last_budget_result = budget_result
            final_prompt = budget_result.prompt
            final_system = budget_result.system_instruction
            if budget_result.trimmed and budget_result.warning:
                logger.warning("[%s] %s", self.name, budget_result.warning)

        resolved_think = resolve_thinking_level(
            self.name,
            complexity=complexity,
            phase=phase,
            attempt=attempt,
            explicit_override=think,
            global_override=getattr(config, "OLLAMA_THINK", None),
            adaptive_enabled=bool(getattr(config, "OLLAMA_ADAPTIVE_THINKING", True)),
        )

        client_model = str(
            getattr(self.model_client, "model", None)
            or getattr(self.model_client, "model_name", None)
            or type(self.model_client).__name__
        )
        client_provider = type(self.model_client).__name__
        t0 = time.monotonic()
        try:
            if isinstance(self.model_client, LocalGemmaClient) and resolved_think is not None:
                output = str(
                    self.model_client.generate(final_prompt, final_system, think=resolved_think)
                )
            else:
                output = str(self.model_client.generate(final_prompt, final_system))
        except Exception as e:
            active_tc = get_active_task_context()
            if active_tc is not None:
                active_tc.record_model_call(
                    agent=self.name,
                    model=client_model,
                    provider=client_provider,
                    duration_seconds=time.monotonic() - t0,
                    thinking_level=resolved_think
                    if isinstance(self.model_client, LocalGemmaClient)
                    else None,
                    complexity=complexity,
                    phase=phase,
                    input_tokens_est=(
                        self.last_budget_result.estimated_input_tokens
                        if self.last_budget_result is not None
                        else None
                    ),
                    context_budget_tokens=max_context_tokens or None,
                    trimmed=bool(
                        self.last_budget_result.trimmed
                        if self.last_budget_result is not None
                        else False
                    ),
                    status="error",
                    error=str(e),
                )
            raise RuntimeError(f"Agent {self.name} failed during generation: {e}") from e

        active_tc = get_active_task_context()
        if active_tc is not None:
            active_tc.record_model_call(
                agent=self.name,
                model=client_model,
                provider=client_provider,
                duration_seconds=time.monotonic() - t0,
                thinking_level=resolved_think
                if isinstance(self.model_client, LocalGemmaClient)
                else None,
                complexity=complexity,
                phase=phase,
                input_tokens_est=(
                    self.last_budget_result.estimated_input_tokens
                    if self.last_budget_result is not None
                    else None
                ),
                context_budget_tokens=max_context_tokens or None,
                trimmed=bool(
                    self.last_budget_result.trimmed
                    if self.last_budget_result is not None
                    else False
                ),
                status="ok",
            )
        return output

    def _generate_structured(
        self,
        *,
        input_schema: Type[_TIn],
        output_schema: Type[_TOut],
        input_data: _TIn | Dict[str, Any],
        system_instruction: str = "",
        rendered_prompt: Optional[str] = None,
        think: Optional[ThinkingLevel] = None,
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
        final_prompt = prompt_to_send
        final_system = system_instruction
        self.last_budget_result = None

        max_context_tokens = self._resolve_context_budget()
        if max_context_tokens > 0:
            budget_result = enforce_token_budget(
                prompt=prompt_to_send,
                system_instruction=system_instruction,
                max_context_tokens=max_context_tokens,
                output_reserve_ratio=config.CONTEXT_OUTPUT_RESERVE_RATIO,
            )
            self.last_budget_result = budget_result
            final_prompt = budget_result.prompt
            final_system = budget_result.system_instruction
            if budget_result.trimmed and budget_result.warning:
                logger.warning("[%s] %s", self.name, budget_result.warning)

        resolved_think = resolve_thinking_level(
            self.name,
            complexity=complexity,
            phase=phase,
            attempt=attempt,
            explicit_override=think,
            global_override=getattr(config, "OLLAMA_THINK", None),
            adaptive_enabled=bool(getattr(config, "OLLAMA_ADAPTIVE_THINKING", True)),
        )
        client_model = str(
            getattr(self.model_client, "model", None)
            or getattr(self.model_client, "model_name", None)
            or type(self.model_client).__name__
        )
        client_provider = type(self.model_client).__name__
        t0 = time.monotonic()
        try:
            parsed, raw_output = run_adk_structured_agent(
                name=self.name,
                client=self.model_client,
                system_instruction=final_system,
                input_schema=input_schema,
                output_schema=output_schema,
                input_data=validated_in,
                rendered_prompt=final_prompt,
                think=resolved_think,
            )
        except Exception as e:
            active_tc = get_active_task_context()
            if active_tc is not None:
                active_tc.record_model_call(
                    agent=self.name,
                    model=client_model,
                    provider=client_provider,
                    duration_seconds=time.monotonic() - t0,
                    thinking_level=resolved_think
                    if isinstance(self.model_client, LocalGemmaClient)
                    else None,
                    complexity=complexity,
                    phase=phase,
                    input_tokens_est=(
                        self.last_budget_result.estimated_input_tokens
                        if self.last_budget_result is not None
                        else None
                    ),
                    context_budget_tokens=max_context_tokens or None,
                    trimmed=bool(
                        self.last_budget_result.trimmed
                        if self.last_budget_result is not None
                        else False
                    ),
                    status="error",
                    error=str(e),
                )
            raise RuntimeError(f"Agent {self.name} failed during generation: {e}") from e

        active_tc = get_active_task_context()
        if active_tc is not None:
            active_tc.record_model_call(
                agent=self.name,
                model=client_model,
                provider=client_provider,
                duration_seconds=time.monotonic() - t0,
                thinking_level=resolved_think
                if isinstance(self.model_client, LocalGemmaClient)
                else None,
                complexity=complexity,
                phase=phase,
                input_tokens_est=(
                    self.last_budget_result.estimated_input_tokens
                    if self.last_budget_result is not None
                    else None
                ),
                context_budget_tokens=max_context_tokens or None,
                trimmed=bool(
                    self.last_budget_result.trimmed
                    if self.last_budget_result is not None
                    else False
                ),
                status="ok",
            )
        return parsed, raw_output

    def run(self, *args: Any, **kwargs: Any) -> str:
        """Consolidated run method implementing the template pattern.
        Constructs instructions and prompt, then invokes model generation.
        """
        system_instruction = self._build_system_instruction(*args, **kwargs)
        prompt = self._build_prompt(*args, **kwargs)
        return self._generate(prompt, system_instruction)

    def _is_path_safe(self, abs_path: str) -> bool:
        """Validates that a resolved path resides inside the repository root."""
        try:
            real_repo = os.path.realpath(self.repo_path)
            real_path = os.path.realpath(abs_path)
            common = os.path.commonpath([real_repo, real_path])
            return common == real_repo
        except Exception:
            return False

    def list_files(self, repo_path: Optional[str] = None) -> List[str]:
        target_path = os.path.abspath(repo_path) if repo_path else self.abs_allowed_directory
        if not self._is_path_safe(target_path):
            return []

        files_list = []
        for root, dirs, files in os.walk(target_path):
            # Ignore git and hidden directories
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "node_modules"]
            for file in files:
                if not file.startswith("."):
                    rel_path = os.path.relpath(os.path.join(root, file), self.repo_path)
                    files_list.append(rel_path.replace("\\", "/"))
        return files_list

    def read_file(self, file_path: str) -> str:
        prepared = self._prepare_workspace_path(file_path)
        if prepared is None:
            return f"Error: Path {file_path} escapes repository root {self.repo_path}"
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        if not self._is_path_safe(abs_path):
            return f"Error: Path {file_path} escapes repository root {self.repo_path}"
        rel_clean = os.path.relpath(abs_path, self.repo_path).replace("\\", "/")
        is_maca_internal = rel_clean == ".maca" or rel_clean.startswith(".maca/")
        if not is_maca_internal and not self.is_path_under_allowed_directory(prepared):
            return f"Error: Path {file_path} is outside allowed directory {self.allowed_directory}"
        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            return f"Error reading file {file_path}: {e}"

    def write_file(self, file_path: str, content: str) -> str:
        prepared = self._prepare_workspace_path(file_path)
        if prepared is None:
            return f"Error: Path {file_path} escapes repository root {self.repo_path}"
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        if not self._is_path_safe(abs_path):
            return f"Error: Path {file_path} escapes repository root {self.repo_path}"
        try:
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            with open(abs_path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Successfully wrote to {file_path}"
        except Exception as e:
            return f"Error writing to {file_path}: {e}"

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

    def parse_files(
        self,
        response_text: str,
        fallback_filename: Optional[str] = None,
    ) -> Dict[str, str]:
        pattern = r"\[FILE:\s*`?([^\s\]`]+)`?\s*\][*_`:\s]*(?:\r?\n)*```\w*\s*\r?\n(.*?)\r?\n```"
        matches = re.findall(pattern, response_text, re.DOTALL)
        if not matches:
            fallback_pattern = (
                r"(?m)^(?:#+\s*|[-*]\s*|\*\*)?FILE:\s*`?([^\s`*:\r\n]+)`?[*_`:\s]*"
                r"(?:\r?\n)+```\w*\s*\r?\n(.*?)\r?\n```"
            )
            matches = re.findall(fallback_pattern, response_text, re.DOTALL)

        files = {}
        for filepath, content in matches:
            files[filepath.strip()] = self.clean_code_content(content)

        if not files and fallback_filename:
            fenced = re.findall(r"```\w*\s*\r?\n(.*?)\r?\n```", response_text, re.DOTALL)
            if len(fenced) == 1 and fenced[0].strip():
                files[fallback_filename.strip()] = self.clean_code_content(fenced[0])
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
