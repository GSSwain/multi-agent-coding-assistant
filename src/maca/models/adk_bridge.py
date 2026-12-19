"""Google ADK 2 BaseLlm bridge for MACA structured input/output agents.

Wraps MACA's model clients (``LocalGemmaClient``, ``GeminiClient``, ``ClaudeClient``,
and test mocks) behind ADK's ``BaseLlm`` so control and triage agents can use
ADK ``Agent(input_schema=..., output_schema=...)`` backed by Pydantic v2 models
while forwarding ``output_schema`` natively to:
- Ollama ``/api/generate`` ``format`` (JSON Schema grammar decoding)
- Gemini ``generationConfig.responseMimeType`` + ``responseSchema``
- Claude ``output_config.format.json_schema``
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import re
from typing import Any, AsyncGenerator, Coroutine, Optional, Tuple, Type, TypeVar

from google.adk.agents import Agent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from pydantic import BaseModel, ConfigDict

from maca.models.claude import ClaudeClient
from maca.models.gemini import GeminiClient
from maca.models.local_gemma import LocalGemmaClient
from maca.models.usage import extract_client_usage
from maca.schemas import parse_json_model
from maca.thinking_policy import ThinkingLevel

TIn = TypeVar("TIn", bound=BaseModel)
TOut = TypeVar("TOut", bound=BaseModel)

_ADK_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")


def _safe_adk_agent_name(name: str) -> str:
    cleaned = _ADK_IDENT_RE.sub("_", (name or "maca_agent").strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"maca_{cleaned or 'agent'}"
    return cleaned


def _client_accepts_kwarg(client: Any, kwarg: str) -> bool:
    """Return True when ``client.generate`` explicitly declares ``kwarg``."""
    gen = getattr(client, "generate", None)
    if gen is None:
        return False
    # Never inspect MagicMock **kwargs blindly: explicit real clients or explicit params only.
    if type(client).__module__.startswith("unittest.mock"):
        return False
    try:
        sig = inspect.signature(gen)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters


def invoke_client_generate(
    client: Any,
    prompt: str,
    system_instruction: str = "",
    *,
    think: Optional[ThinkingLevel] = None,
    response_schema: Optional[Any] = None,
    temperature: Optional[float] = None,
) -> str:
    """Invoke a MACA model client, forwarding ``think``, ``response_schema``, and ``temperature`` when supported."""
    kwargs: dict[str, Any] = {}
    if isinstance(client, LocalGemmaClient):
        if think is not None:
            kwargs["think"] = think
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
        if temperature is not None:
            kwargs["temperature"] = temperature
    elif isinstance(client, (GeminiClient, ClaudeClient)):
        if response_schema is not None:
            kwargs["response_schema"] = response_schema
        if temperature is not None:
            kwargs["temperature"] = temperature
    else:
        if think is not None and _client_accepts_kwarg(client, "think"):
            kwargs["think"] = think
        if response_schema is not None and _client_accepts_kwarg(client, "response_schema"):
            kwargs["response_schema"] = response_schema
        if temperature is not None and _client_accepts_kwarg(client, "temperature"):
            kwargs["temperature"] = temperature

    if kwargs:
        return str(client.generate(prompt, system_instruction, **kwargs))
    return str(client.generate(prompt, system_instruction))


def _extract_request_texts(llm_request: LlmRequest) -> Tuple[str, str]:
    """Extract ``(user_prompt, system_instruction)`` from an ADK ``LlmRequest``."""
    sys_parts: list[str] = []
    if llm_request.config and llm_request.config.system_instruction:
        raw_sys = llm_request.config.system_instruction
        if isinstance(raw_sys, str):
            sys_parts.append(raw_sys)
        elif hasattr(raw_sys, "parts") and raw_sys.parts:
            for part in raw_sys.parts:
                if getattr(part, "text", None):
                    sys_parts.append(str(part.text))
        elif isinstance(raw_sys, list):
            for item in raw_sys:
                if isinstance(item, str):
                    sys_parts.append(item)
                else:
                    item_text = getattr(item, "text", None)
                    if item_text:
                        sys_parts.append(str(item_text))

    user_parts: list[str] = []
    for content in llm_request.contents or []:
        if getattr(content, "role", None) in (None, "user"):
            for part in getattr(content, "parts", None) or []:
                if getattr(part, "text", None):
                    user_parts.append(str(part.text))

    return "\n\n".join(user_parts).strip(), "\n\n".join(sys_parts).strip()


class MacaAdkLlm(BaseLlm):
    """ADK 2 ``BaseLlm`` adapter wrapping a MACA model client."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Any
    think: Optional[ThinkingLevel] = None
    temperature: Optional[float] = None
    rendered_prompt: Optional[str] = None
    system_override: Optional[str] = None
    last_response_schema: Optional[Any] = None
    last_raw_response: str = ""

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        req_prompt, req_system = _extract_request_texts(llm_request)
        effective_prompt = self.rendered_prompt if self.rendered_prompt is not None else req_prompt
        effective_system = self.system_override if self.system_override is not None else req_system
        response_schema = (
            llm_request.config.response_schema if llm_request.config is not None else None
        )
        req_temp = (
            getattr(llm_request.config, "temperature", None)
            if llm_request.config is not None
            else None
        )
        effective_temp = self.temperature if self.temperature is not None else req_temp
        self.last_response_schema = response_schema

        raw_text = invoke_client_generate(
            self.client,
            effective_prompt,
            effective_system,
            think=self.think,
            response_schema=response_schema,
            temperature=effective_temp,
        )
        self.last_raw_response = raw_text
        usage = extract_client_usage(
            self.client,
            prompt=effective_prompt,
            system_instruction=effective_system,
            response_text=raw_text,
            consume=False,
        )
        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=raw_text)],
            ),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=usage.input_tokens,
                candidates_token_count=usage.output_tokens,
                thoughts_token_count=usage.thinking_tokens or None,
                total_token_count=usage.total_tokens,
            ),
        )


def _run_coro_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """Run an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def run_adk_structured_agent(
    *,
    name: str,
    client: Any,
    system_instruction: str,
    input_schema: Type[TIn],
    output_schema: Type[TOut],
    input_data: TIn | dict[str, Any],
    rendered_prompt: Optional[str] = None,
    think: Optional[ThinkingLevel] = None,
    temperature: Optional[float] = None,
) -> Tuple[Optional[TOut], str]:
    """Execute a single structured turn via ADK ``Agent(input_schema=..., output_schema=...)``.

    - Validates ``input_data`` with Pydantic ``input_schema`` both eagerly and inside ADK's node.
    - When ``rendered_prompt`` is provided (hybrid mode for code-bearing agents), ADK validates
      the structured input payload while the LLM receives the unescaped prompt (zero JSON-escaping
      token bloat for multi-file source code and tracebacks).
    - Forwards ``output_schema`` via ADK's ``LlmRequest.config.response_schema`` to the backend's
      native structured-output parameter (Ollama ``format``, Gemini ``responseSchema``, Claude
      ``output_config``).
    - Returns ``(validated_output_or_none, raw_text)`` so callers can fall back cleanly if a
      mock or legacy model emits non-JSON prose.
    """
    validated_in = (
        input_data
        if isinstance(input_data, input_schema)
        else input_schema.model_validate(input_data)
    )
    model_label = str(
        getattr(client, "model", None)
        or getattr(client, "model_name", None)
        or type(client).__name__
    )
    adk_llm = MacaAdkLlm(
        model=model_label,
        client=client,
        think=think,
        temperature=temperature,
        rendered_prompt=rendered_prompt,
        system_override=system_instruction,
    )
    adk_agent = Agent(
        name=_safe_adk_agent_name(name),
        model=adk_llm,
        static_instruction=system_instruction,
        input_schema=input_schema,
        output_schema=output_schema,
    )

    # Pass the full validated JSON payload so ADK enforces input_schema on every field.
    input_json = validated_in.model_dump_json()

    async def _execute() -> str:
        runner = InMemoryRunner(agent=adk_agent, app_name="maca_structured")
        session = await runner.session_service.create_session(
            app_name="maca_structured", user_id="maca"
        )
        final_text = ""
        async for event in runner.run_async(
            user_id="maca",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text=input_json)],
            ),
        ):
            if event.content and event.content.parts:
                chunks = [
                    str(part.text) for part in event.content.parts if getattr(part, "text", None)
                ]
                if chunks:
                    final_text = "".join(chunks)
        return final_text or adk_llm.last_raw_response

    raw_text = str(_run_coro_sync(_execute()) or "")
    parsed = parse_json_model(raw_text, output_schema)
    return parsed, raw_text
