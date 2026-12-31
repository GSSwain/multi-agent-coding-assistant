import time

from swainiti import swainiti_config as config
from swainiti.context import get_active_task_context
from swainiti.model_knowledge import resolve_model_backend_and_name
from swainiti.models.adk_bridge import run_adk_structured_agent
from swainiti.models.local_llm import LocalOllamaClient
from swainiti.models.usage import extract_client_usage
from swainiti.schemas import TaskClassificationInput, TaskClassificationOutput
from swainiti.telemetry import record_usage_on_current_span
from swainiti.thinking_policy import resolve_thinking_level

FRAMEWORK_KEYWORDS = [
    "spring",
    "spring boot",
    "springboot",
    "spring-boot",
    "maven",
    "gradle",
    "pom.xml",
    "build.gradle",
    "quarkus",
    "micronaut",
    "react",
    "vue",
    "angular",
    "svelte",
    "next.js",
    "nextjs",
    "nuxt",
    "nestjs",
    "rails",
    "ruby on rails",
    "laravel",
    "asp.net",
    ".net",
    "dotnet",
    "blazor",
    "microservice",
    "web server",
    "flask",
    "django",
    "fastapi",
    "express",
    "gin",
    "actix",
    "rocket",
]


class ComplexityEvaluator:
    def __init__(self):
        self.gemma_client = LocalOllamaClient()
        self.last_reason: str = ""

    def evaluate(self, prompt):
        self.last_reason = ""
        active_tc = get_active_task_context()
        if active_tc is not None:
            active_tc.record_agent_run("ComplexityEvaluator")
        prompt_lower = prompt.lower()
        is_framework_task = any(kw in prompt_lower for kw in FRAMEWORK_KEYWORDS)

        # 1. Try evaluating with local Gemma via ADK input_schema + output_schema
        try:
            system_instruction = (
                "You are an AI task routing agent. Classify the user task into one of: "
                "SIMPLE, MEDIUM, COMPLEX, VERY_COMPLEX. "
                'Return ONLY valid JSON matching {"complexity": "...", "reason": "..."}.'
            )
            gemma_prompt = (
                "Categories:\n"
                "- SIMPLE: Single-file scripts, basic utility functions, simple algorithms, CLI formatting.\n"
                "- MEDIUM: Small modular script (1-2 files), basic unit tests, simple CLI tools.\n"
                "- COMPLEX: Application frameworks (Spring Boot, Django, React, NestJS, Rails), multi-file projects, third-party libraries/build tools (Maven, Gradle, npm), APIs, DB integration, web servers, scrapers.\n"
                "- VERY_COMPLEX: Multi-threaded DB from scratch, AST parser, distributed system, cryptography, compilers.\n\n"
                "Rule: Any task requesting an application framework project (e.g. Spring Boot, Django, Rails, React) or build scaffolding (Maven, Gradle, npm) is COMPLEX, never SIMPLE, even for hello-world or starter apps.\n\n"
                f"Input JSON: {TaskClassificationInput(task_description=prompt, is_framework_hint=is_framework_task).model_dump_json()}"
            )
            think_level = resolve_thinking_level(
                "ComplexityEvaluator",
                phase="classify",
                global_override=getattr(config, "OLLAMA_THINK", None),
                adaptive_enabled=bool(getattr(config, "OLLAMA_ADAPTIVE_THINKING", True)),
            )
            t0 = time.monotonic()
            parsed_out, raw_response = run_adk_structured_agent(
                name="ComplexityEvaluator",
                client=self.gemma_client,
                system_instruction=system_instruction,
                input_schema=TaskClassificationInput,
                output_schema=TaskClassificationOutput,
                input_data=TaskClassificationInput(
                    task_description=prompt,
                    is_framework_hint=is_framework_task,
                ),
                rendered_prompt=gemma_prompt,
                think=think_level,
            )
            elapsed = time.monotonic() - t0
            usage = extract_client_usage(
                self.gemma_client,
                prompt=gemma_prompt,
                system_instruction=system_instruction,
                response_text=raw_response,
            )
            backend_label, resolved_model = resolve_model_backend_and_name(self.gemma_client)
            model_name = resolved_model or str(getattr(self.gemma_client, "model", "gemma"))
            record_usage_on_current_span(
                agent="ComplexityEvaluator",
                model=model_name,
                model_backend=backend_label,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                thinking_tokens=usage.thinking_tokens,
                total_tokens=usage.total_tokens,
                usage_source=usage.usage_source,
                duration_seconds=elapsed,
            )
            active_tc = get_active_task_context()
            if active_tc is not None:
                active_tc.record_model_call(
                    agent="ComplexityEvaluator",
                    model=model_name,
                    provider=type(self.gemma_client).__name__,
                    model_backend=backend_label,
                    duration_seconds=elapsed,
                    thinking_level=think_level
                    if isinstance(self.gemma_client, LocalOllamaClient)
                    else None,
                    temperature=config.resolve_llm_temperature(),
                    phase="classify",
                    input_tokens_est=usage.input_tokens,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    thinking_tokens=usage.thinking_tokens,
                    total_tokens=usage.total_tokens,
                    usage_source=usage.usage_source,
                    internal_retries=list(usage.retries) if usage.retries else None,
                    status="ok",
                )

            if parsed_out is not None:
                parsed_val = str(parsed_out.complexity)
                llm_reason = str(getattr(parsed_out, "reason", "") or "").strip()
                if parsed_val == "SIMPLE" and is_framework_task:
                    self.last_reason = "Promoted from SIMPLE to COMPLEX due to application framework/build scaffolding."
                    return "COMPLEX"
                self.last_reason = llm_reason or f"Classified as {parsed_val} by TaskClassifier."
                return parsed_val

            # Backwards-compatible fallback when a mock/legacy client returns plain text
            response = raw_response.strip().upper()
            for candidate in ("VERY_COMPLEX", "COMPLEX", "MEDIUM", "SIMPLE"):
                if candidate in response:
                    if candidate == "SIMPLE" and is_framework_task:
                        self.last_reason = "Promoted from SIMPLE to COMPLEX due to application framework/build scaffolding."
                        return "COMPLEX"
                    self.last_reason = f"Classified as {candidate} by TaskClassifier."
                    return candidate
        except Exception:
            pass

        # 2. Heuristic fallback
        return self._heuristic_evaluate(prompt)

    def _heuristic_evaluate(self, prompt):
        prompt_lower = prompt.lower()

        # Very Complex Indicators
        very_complex_keywords = [
            "distributed",
            "concurrency",
            "multi-thread",
            "thread-safe",
            "acid",
            "replicat",
            "ast parser",
            "lexer",
            "compiler",
            "interpreter",
            "cryptography",
            "blockchain",
            "transaction log",
            "race condition",
            "consensus",
            "raft",
            "paxos",
            "from scratch",
        ]
        if any(kw in prompt_lower for kw in very_complex_keywords):
            self.last_reason = (
                "Matched VERY_COMPLEX heuristic (concurrency/compiler/distributed/crypto)."
            )
            return "VERY_COMPLEX"

        # Framework and application scaffolding are always at least COMPLEX
        if any(kw in prompt_lower for kw in FRAMEWORK_KEYWORDS):
            self.last_reason = "Matched application framework/build scaffolding heuristic."
            return "COMPLEX"

        # Complex Indicators
        complex_keywords = [
            "database",
            "sql",
            "api",
            "scraper",
            "beautifulsoup",
            "selenium",
            "web server",
            "flask",
            "django",
            "fastapi",
            "express",
            "multi-file",
            "integration",
            "docker",
            "pipeline",
            "regex",
            "pandas",
            "matplotlib",
            "microservice",
            "rest api",
            "restful",
            "crud",
        ]
        if any(kw in prompt_lower for kw in complex_keywords) or len(prompt.split()) > 40:
            self.last_reason = "Matched COMPLEX heuristic (multi-file/API/DB/scope size)."
            return "COMPLEX"

        # Default to SIMPLE or MEDIUM
        if len(prompt.split()) > 15:
            self.last_reason = "Matched MEDIUM heuristic (moderate prompt scope)."
            return "MEDIUM"
        self.last_reason = "Matched SIMPLE heuristic (concise single-unit task)."
        return "SIMPLE"
