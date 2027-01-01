"""Model training-cutoff awareness, coverage evaluation, and build-system completeness rules.

Evaluates whether the active model client was trained on the target technology
versions in ``TaskContext`` and supplies non-hardcoded, build-system-complete
scaffolding requirements (such as Gradle Wrapper ``gradlew``/``gradlew.bat``,
Maven Wrapper ``mvnw``/``mvnw.cmd``, Node ``package.json``/lockfile setup,
Python ``pyproject.toml``, Go ``go.mod``, and Rust ``Cargo.toml``).
"""

import os
import re
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

MODEL_KNOWLEDGE_CUTOFF_ENV = "SWAINITI_MODEL_KNOWLEDGE_CUTOFF"

# Conservative known model-family knowledge cutoffs (YYYY-MM-DD) used only when a
# model backend does not report explicit metadata and no env override is supplied.
# Unknown models return None so Swainiti conservatively provides official examples.
_MODEL_FAMILY_CUTOFFS: Tuple[Tuple[str, date], ...] = (
    ("gemma4", date(2026, 3, 1)),
    ("gemma3", date(2025, 3, 1)),
    ("gemma2", date(2024, 6, 1)),
    ("qwen4", date(2026, 6, 1)),
    ("qwen3.8", date(2026, 4, 1)),
    ("qwen3.6", date(2026, 3, 1)),
    ("qwen3.5", date(2025, 11, 1)),
    ("qwen3", date(2025, 4, 1)),
    ("qwen2.5-coder", date(2024, 11, 1)),
    ("qwen2.5", date(2024, 9, 1)),
    ("phi4-reasoning", date(2025, 5, 1)),
    ("phi-4-reasoning", date(2025, 5, 1)),
    ("phi4-mini-reasoning", date(2025, 5, 1)),
    ("phi-4-mini-reasoning", date(2025, 5, 1)),
    ("phi4-mini", date(2025, 2, 1)),
    ("phi4", date(2024, 12, 1)),
    ("phi-4", date(2024, 12, 1)),
    ("gpt-oss", date(2024, 6, 1)),
    ("granite4", date(2025, 7, 1)),
    ("granite3", date(2025, 2, 1)),
    ("llama4", date(2024, 8, 1)),
    ("llama3.3", date(2023, 12, 1)),
    ("llama3.2", date(2023, 12, 1)),
    ("llama3.1", date(2023, 12, 1)),
    ("deepseek-r1", date(2025, 1, 1)),
    ("deepseek-coder-v2", date(2024, 6, 1)),
    ("deepseek-v3", date(2024, 12, 1)),
    ("devstral-small-2", date(2025, 11, 1)),
    ("devstral-2", date(2025, 11, 1)),
    ("devstral", date(2025, 5, 1)),
    ("ministral-3", date(2025, 11, 1)),
    ("mistral-small3.2", date(2025, 5, 1)),
    ("magistral", date(2025, 5, 1)),
    ("mistral", date(2024, 5, 1)),
    ("gemini-4", date(2026, 3, 1)),
    ("gemini-3", date(2025, 11, 1)),
    ("gemini-2.5", date(2025, 3, 1)),
    ("gemini-2.0", date(2024, 8, 1)),
    ("gemini-1.5", date(2024, 4, 1)),
    ("claude-opus-5-5", date(2026, 6, 1)),
    ("claude-opus-4-8", date(2026, 3, 1)),
    ("claude-sonnet-4", date(2025, 3, 1)),
    ("claude-opus-4", date(2025, 3, 1)),
    ("claude-3-7", date(2024, 10, 1)),
    ("claude-3-5", date(2024, 4, 1)),
)


def parse_iso_date(raw: Optional[str]) -> Optional[date]:
    """Parse ``YYYY-MM-DD``, ``YYYY-MM``, or an ISO-8601 timestamp into a ``date``."""
    text = (raw or "").strip()
    if not text:
        return None
    match = re.match(r"^(\d{4})-(\d{2})(?:-(\d{2}))?", text)
    if not match:
        return None
    year = int(match.group(1))
    month = int(match.group(2))
    day = int(match.group(3) or "1")
    try:
        return date(year, month, day)
    except ValueError:
        return None


def resolve_model_knowledge_cutoff(
    model_id: str = "",
    *,
    metadata_date: Optional[str] = None,
    env_override: Optional[str] = None,
) -> Optional[date]:
    """Resolve the training knowledge cutoff date for ``model_id``.

    Precedence:
    1. Explicit ``env_override`` or ``SWAINITI_MODEL_KNOWLEDGE_CUTOFF`` environment variable
    2. Live backend metadata date (e.g. Ollama ``/api/show`` release metadata)
    3. Known model-family table prefix match
    4. ``None`` (unknown -> conservatively treated as needing examples)
    """
    raw_override = (
        env_override
        if env_override is not None
        else os.environ.get(MODEL_KNOWLEDGE_CUTOFF_ENV, "").strip()
    )
    if raw_override:
        parsed_override = parse_iso_date(raw_override)
        if parsed_override is not None:
            return parsed_override

    if metadata_date:
        parsed_meta = parse_iso_date(metadata_date)
        if parsed_meta is not None:
            return parsed_meta

    norm_id = (model_id or "").strip().lower()
    if not norm_id:
        return None
    for prefix, cutoff in _MODEL_FAMILY_CUTOFFS:
        if prefix in norm_id:
            return cutoff
    return None


def get_client_model_info(model_client: Any) -> Tuple[str, Optional[date], bool]:
    """Extract ``(model_id, knowledge_cutoff, is_local_model)`` from a model client."""
    if model_client is None:
        return "unknown", resolve_model_knowledge_cutoff(""), False

    cls_name = type(model_client).__name__.lower()
    is_local = "localgemma" in cls_name or "localllm" in cls_name or "ollama" in cls_name
    model_id = str(getattr(model_client, "model", "") or type(model_client).__name__)

    cutoff: Optional[date] = None
    getter = getattr(model_client, "get_knowledge_cutoff", None)
    if callable(getter):
        try:
            raw_cutoff = getter()
        except Exception:
            raw_cutoff = None
        if isinstance(raw_cutoff, date):
            cutoff = raw_cutoff
        elif isinstance(raw_cutoff, str):
            cutoff = parse_iso_date(raw_cutoff)
    if cutoff is None:
        cutoff = resolve_model_knowledge_cutoff(model_id)
    return model_id, cutoff, is_local


def resolve_model_backend_and_name(
    model_client: Any, *, is_local_override: Optional[bool] = None
) -> Tuple[str, str]:
    """Return ``(model_backend, model)`` for structured trace & telemetry recording.

    Examples:
        - ``("local", "gemma4:26b-a4b-it-q8_0")``
        - ``("local", "qwen4:35b-a3b")``
        - ``("cloud", "gemini-2.5-pro")``
        - ``("cloud", "claude-sonnet-4-6")``
        - ``("cloud", "")`` when a stub client exposes no concrete model ID
        - ``("unknown", "")`` when ``model_client`` is ``None``
    """
    if model_client is None:
        return "unknown", ""

    model_id, _, detected_local = get_client_model_info(model_client)
    is_local = detected_local if is_local_override is None else bool(is_local_override)
    backend = "local" if is_local else "cloud"

    raw_model = str(
        getattr(model_client, "model", None) or getattr(model_client, "model_name", None) or ""
    ).strip()
    if raw_model:
        return backend, raw_model
    if model_id and model_id.lower() not in ("unknown", type(model_client).__name__.lower()):
        return backend, model_id
    return backend, ""


@dataclass(frozen=True)
class ModelCoverageReport:
    """Result of comparing active model training cutoff against technology versions in context."""

    model_id: str
    model_knowledge_cutoff: Optional[str]
    needs_examples: bool
    post_cutoff_technologies: List[str] = field(default_factory=list)
    uncertain_technologies: List[str] = field(default_factory=list)
    covered_technologies: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_model_tech_coverage(
    *,
    model_id: str,
    model_cutoff: Optional[date],
    tech_versions: Dict[str, Dict[str, str]],
    is_local_model: bool = False,
) -> ModelCoverageReport:
    """Check whether the active model was trained on the target technology versions.

    ``tech_versions`` maps technology slug -> ``{"version": "...", "release_date": "YYYY-MM-DD"}``.
    When a technology's release date is strictly after ``model_cutoff``, or when the
    model cutoff or technology release date cannot be verified, ``needs_examples`` is True.
    """
    cutoff_str = model_cutoff.isoformat() if model_cutoff is not None else None
    post_cutoff: List[str] = []
    uncertain: List[str] = []
    covered: List[str] = []

    for tech_key, meta in sorted(tech_versions.items()):
        if not isinstance(meta, dict):
            continue
        version = str(meta.get("version") or "").strip()
        rel_date = parse_iso_date(str(meta.get("release_date") or ""))
        label = f"{tech_key} {version}".strip() if version else tech_key

        if model_cutoff is None:
            uncertain.append(label)
        elif rel_date is None:
            # Cannot verify release date against cutoff; be conservative on local models
            # or whenever an explicit version was resolved.
            if is_local_model or version:
                uncertain.append(label)
            else:
                covered.append(label)
        elif rel_date > model_cutoff:
            post_cutoff.append(label)
        else:
            covered.append(label)

    needs_examples = bool(post_cutoff or uncertain)
    if post_cutoff:
        reason = (
            f"Model '{model_id}' (cutoff: {cutoff_str or 'unknown'}) predates target tech release(s): "
            + ", ".join(post_cutoff)
            + ". Injecting official version-specific examples."
        )
    elif uncertain:
        reason = (
            f"Model '{model_id}' (cutoff: {cutoff_str or 'unknown'}) cannot verify training coverage for: "
            + ", ".join(uncertain)
            + ". Injecting official version-specific examples."
        )
    elif covered:
        reason = (
            f"Model '{model_id}' (cutoff: {cutoff_str}) covers target tech release(s): "
            + ", ".join(covered)
            + "."
        )
    else:
        reason = f"No target technology versions to compare for model '{model_id}'."

    return ModelCoverageReport(
        model_id=model_id,
        model_knowledge_cutoff=cutoff_str,
        needs_examples=needs_examples,
        post_cutoff_technologies=post_cutoff,
        uncertain_technologies=uncertain,
        covered_technologies=covered,
        reason=reason,
    )


def get_build_system_requirements(
    *,
    build_tool: str = "",
    language: str = "",
    framework: str = "",
    package_manager: str = "",
    bundler: str = "",
    build_tool_version: str = "",
) -> Dict[str, Any]:
    """Return complete, buildable project scaffolding & wrapper requirements for a stack.

    Ensures every bootstrapped project covers full build-system ergonomics (e.g. Gradle
    Wrapper ``gradlew``/``gradlew.bat`` + ``gradle-wrapper.properties``, Maven Wrapper
    ``mvnw``/``mvnw.cmd`` + ``maven-wrapper.properties``, Node ``package.json`` scripts
    & ``tsconfig.json``, Python ``pyproject.toml``, Go ``go.mod``, Rust ``Cargo.toml``)
    without hardcoding stale version numbers.
    """
    combined = " ".join(
        part.strip().lower()
        for part in (build_tool, language, framework, package_manager, bundler)
        if part and part.strip()
    )

    if "gradle" in combined:
        is_groovy = "groovy" in combined
        build_file = "build.gradle" if is_groovy else "build.gradle.kts"
        settings_file = "settings.gradle" if is_groovy else "settings.gradle.kts"
        ver_note = f" (Gradle {build_tool_version})" if build_tool_version else ""
        return {
            "build_system": "Gradle",
            "required_files": [
                build_file,
                settings_file,
                "gradlew",
                "gradlew.bat",
                "gradle/wrapper/gradle-wrapper.properties",
            ],
            "build_commands": ["./gradlew build", "./gradlew test"],
            "requirements": [
                f"Generate complete Gradle build files (`{build_file}` and `{settings_file}`) configured for the target language/runtime version{ver_note}.",
                "When configuring JUnit 5 (`useJUnitPlatform()`) on Gradle 8+/9+, explicitly declare `testRuntimeOnly(\"org.junit.platform:junit-platform-launcher\")` (Kotlin DSL) or `testRuntimeOnly 'org.junit.platform:junit-platform-launcher'` (Groovy DSL) so the Gradle test executor can load the JUnit Platform.",
                "Include full Gradle Wrapper setup: executable Unix `gradlew`, Windows `gradlew.bat`, and `gradle/wrapper/gradle-wrapper.properties` pinning the distributionUrl to the resolved Gradle version (and document generating/refreshing `gradle/wrapper/gradle-wrapper.jar` via `gradle wrapper` if binary jar is not checked in).",
                "Ensure `./gradlew test` and `./gradlew build` work cleanly from the repository root with standard `src/main/...` and `src/test/...` directory layouts.",
            ],
        }

    if "maven" in combined or "pom.xml" in combined:
        ver_note = f" (Maven {build_tool_version})" if build_tool_version else ""
        return {
            "build_system": "Maven",
            "required_files": [
                "pom.xml",
                "mvnw",
                "mvnw.cmd",
                ".mvn/wrapper/maven-wrapper.properties",
            ],
            "build_commands": ["./mvnw test", "./mvnw verify"],
            "requirements": [
                f"Generate a complete root `pom.xml` declaring parent/dependencies, compiler/toolchain version, and test plugins{ver_note}.",
                "Include full Maven Wrapper setup: executable Unix `mvnw`, Windows `mvnw.cmd`, and `.mvn/wrapper/maven-wrapper.properties` pinning the resolved Maven distributionUrl.",
                "Ensure `./mvnw test` and `./mvnw verify` run cleanly from the repository root with standard `src/main/...` and `src/test/...` layouts.",
            ],
        }

    if any(
        kw in combined
        for kw in (
            "next",
            "react",
            "vite",
            "typescript",
            "javascript",
            "node",
            "npm",
            "pnpm",
            "yarn",
            "bun",
            "express",
            "nestjs",
            "vue",
            "angular",
        )
    ):
        pm = "npm"
        for candidate in ("pnpm", "yarn", "bun", "npm"):
            if candidate in combined:
                pm = candidate
                break
        is_ts = "javascript" not in combined or "typescript" in combined
        req_files = ["package.json", ".gitignore"]
        if is_ts:
            req_files.append("tsconfig.json")
        if "next" in combined:
            req_files.append("next.config.ts" if is_ts else "next.config.mjs")
        elif "vite" in combined:
            req_files.append("vite.config.ts" if is_ts else "vite.config.js")
        run_prefix = f"{pm} run" if pm == "npm" else pm
        return {
            "build_system": f"Node ({pm})",
            "required_files": req_files,
            "build_commands": [f"{pm} install", f"{run_prefix} build", f"{run_prefix} test"],
            "requirements": [
                f"Generate a complete root `package.json` with `scripts` (`dev`, `build`, `test`, `lint`), `engines`, `packageManager` (for Corepack/`{pm}` reproducibility), and exact resolved dependencies.",
                *(
                    ["Include strict `tsconfig.json` and typed framework config."]
                    if is_ts
                    else ["Include clean ESM framework config."]
                ),
                f"Ensure `{pm} install`, `{run_prefix} build`, and `{run_prefix} test` execute cleanly from the project root.",
            ],
        }

    if any(
        kw in combined
        for kw in ("python", "fastapi", "django", "flask", "pytest", "uv", "poetry", "pip", "hatch")
    ):
        pm = "uv" if "uv" in combined else "poetry" if "poetry" in combined else "pip"
        build_cmds = (
            ["uv sync", "uv run pytest"]
            if pm == "uv"
            else ["poetry install", "poetry run pytest"]
            if pm == "poetry"
            else ["python -m pip install -e .[dev]", "pytest"]
        )
        return {
            "build_system": f"Python ({pm})",
            "required_files": ["pyproject.toml", ".python-version", ".gitignore"],
            "build_commands": build_cmds,
            "requirements": [
                "Generate a PEP 621 `pyproject.toml` with `[build-system]`, `[project]` metadata, `requires-python`, runtime dependencies, and dev/test dependencies.",
                "Include `.python-version` (matching the resolved Python version) and idiomatic package + `tests/` structure.",
                f"Ensure reproducible environment setup and test execution via `{' && '.join(build_cmds)}`.",
            ],
        }

    if (
        any(kw in combined for kw in ("golang", "go ", " go", "gin", "echo", "fiber"))
        or combined == "go"
    ):
        return {
            "build_system": "Go Modules",
            "required_files": ["go.mod", "Makefile", ".gitignore"],
            "build_commands": ["go build ./...", "go test ./..."],
            "requirements": [
                "Generate root `go.mod` declaring module path, resolved Go toolchain version, and dependencies.",
                "Include a `Makefile` with standard `build`, `test`, and `lint` targets plus idiomatic Go package layout and `*_test.go` unit tests.",
            ],
        }

    if any(kw in combined for kw in ("rust", "cargo", "axum", "actix", "rocket", "tokio")):
        return {
            "build_system": "Cargo",
            "required_files": ["Cargo.toml", ".gitignore"],
            "build_commands": ["cargo build", "cargo test"],
            "requirements": [
                "Generate root `Cargo.toml` with package metadata, resolved Rust edition (and optional `rust-version` MSRV), and verified crate dependencies.",
                'Do NOT generate `rust-toolchain.toml` unless explicitly requested; if requested, use `channel = "stable"` and only valid rustup components (e.g. `rustfmt`, `clippy`) — never invent component names like `rust-std-lib`.',
                "Ensure `cargo build` and `cargo test` succeed cleanly from the workspace root.",
            ],
        }

    if any(
        kw in combined for kw in ("dotnet", ".net", "c#", "csharp", "asp.net", "aspnet", "blazor")
    ):
        return {
            "build_system": ".NET CLI (dotnet)",
            "required_files": ["global.json", "*.sln", "*.csproj", ".gitignore"],
            "build_commands": ["dotnet restore", "dotnet build", "dotnet test"],
            "requirements": [
                "Generate solution (`*.sln`), project (`*.csproj` targeting the resolved `netX.0` TFM), and `global.json` pinning the resolved .NET SDK version.",
                "Include an xUnit/NUnit test project wired into the solution so `dotnet build` and `dotnet test` pass cleanly from the workspace root.",
            ],
        }

    if any(kw in combined for kw in ("ruby", "rails", "sinatra", "hanami", "bundler")):
        is_rails = "rails" in combined
        req_files = ["Gemfile", ".ruby-version", ".gitignore"] + (
            ["bin/rails", "bin/setup", "Rakefile"] if is_rails else ["Rakefile"]
        )
        cmds = ["bundle install", "bin/rails test" if is_rails else "bundle exec rspec"]
        return {
            "build_system": "Bundler (Ruby)",
            "required_files": req_files,
            "build_commands": cmds,
            "requirements": [
                "Generate root `Gemfile` declaring Ruby version and dependencies, `.ruby-version`, and `Rakefile` (plus `bin/rails`/`bin/setup` binstubs for Rails).",
                f"Ensure reproducible setup and test execution via `{' && '.join(cmds)}`.",
            ],
        }

    if any(kw in combined for kw in ("php", "laravel", "symfony", "composer")):
        is_laravel = "laravel" in combined
        req_files = ["composer.json", "phpunit.xml", ".gitignore"] + (
            ["artisan"] if is_laravel else []
        )
        return {
            "build_system": "Composer (PHP)",
            "required_files": req_files,
            "build_commands": ["composer install", "vendor/bin/phpunit"],
            "requirements": [
                "Generate root `composer.json` specifying PHP version constraints, PSR-4 autoloading, dependencies, and test scripts, plus `phpunit.xml`.",
                "Ensure `composer install` and `vendor/bin/phpunit` (or `php artisan test`) execute cleanly from the workspace root.",
            ],
        }

    if any(kw in combined for kw in ("elixir", "phoenix", "mix")):
        return {
            "build_system": "Mix (Elixir)",
            "required_files": ["mix.exs", ".tool-versions", ".gitignore"],
            "build_commands": ["mix deps.get", "mix compile", "mix test"],
            "requirements": [
                "Generate root `mix.exs` specifying the resolved Elixir version constraint, application config, and dependencies, plus `.tool-versions`.",
                "Ensure `mix deps.get`, `mix compile`, and `mix test` succeed cleanly from the workspace root.",
            ],
        }

    if any(kw in combined for kw in ("dart", "flutter", "pubspec")):
        is_flutter = "flutter" in combined
        tool = "flutter" if is_flutter else "dart"
        return {
            "build_system": f"{tool.title()} Pub",
            "required_files": ["pubspec.yaml", "analysis_options.yaml", ".gitignore"],
            "build_commands": [f"{tool} pub get", f"{tool} test"],
            "requirements": [
                "Generate root `pubspec.yaml` pinning the resolved SDK constraint and dependencies, plus `analysis_options.yaml`.",
                f"Ensure `{tool} pub get` and `{tool} test` run cleanly from the workspace root.",
            ],
        }

    if any(kw in combined for kw in ("swift", "vapor")):
        return {
            "build_system": "Swift Package Manager",
            "required_files": ["Package.swift", ".gitignore"],
            "build_commands": ["swift build", "swift test"],
            "requirements": [
                "Generate root `Package.swift` specifying swift-tools-version, targets, and dependencies.",
                "Ensure `swift build` and `swift test` pass cleanly from the workspace root.",
            ],
        }

    return {
        "build_system": build_tool or "Standard",
        "required_files": [],
        "build_commands": [],
        "requirements": [
            "Generate all build manifests, wrapper scripts (when applicable), toolchain version pins, configuration files, entrypoints, and test setup needed to build and test the project cleanly from the workspace root."
        ],
    }
