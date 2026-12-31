"""LLM-assisted (with deterministic fallback) Dev Container image selector for Swainiti.

Zero third-party dependencies (pure Python stdlib) so ``swainiti-docker-devcontainer.{sh,ps1}``
can execute it directly on the host — or extract it from the ``swainiti`` container image —
whenever a target workspace has no running Dev Container and no ``.devcontainer/devcontainer.json``.

Supply-chain guardrail:
- LLM recommendations are strictly constrained to a curated allowlist of official
  multi-arch container image repositories (``gradle``, ``maven``, ``eclipse-temurin``,
  ``node``, ``python``, ``golang``, ``rust``, ``mcr.microsoft.com/dotnet/sdk``,
  ``mcr.microsoft.com/devcontainers/*``, ``ruby``, ``php``, ``composer``, ``elixir``,
  ``swift``) with strict tag syntax validation.
- If local Ollama is offline, times out, or suggests an unallowlisted image, selection
  falls back cleanly to deterministic workspace/prompt heuristics.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

STACK_PRESET_IMAGES: Dict[str, str] = {
    "java": "gradle:jdk25",
    "gradle": "gradle:jdk25",
    "maven": "maven:3-eclipse-temurin-25",
    "node": "node:22-bookworm-slim",
    "ts": "node:22-bookworm-slim",
    "go": "golang:1.24-bookworm",
    "golang": "golang:1.24-bookworm",
    "rust": "rust:1-slim-bookworm",
    "python": "python:3.12-slim-bookworm",
    "dotnet": "mcr.microsoft.com/dotnet/sdk:9.0",
    "ruby": "ruby:3.4-slim-bookworm",
    "php": "php:8.4-cli-bookworm",
    "elixir": "elixir:1.18-slim",
    "swift": "swift:6.0-bookworm",
    "base": "mcr.microsoft.com/devcontainers/base:bookworm",
}

ALLOWED_OFFICIAL_REPOS: FrozenSet[str] = frozenset(
    {
        "gradle",
        "maven",
        "eclipse-temurin",
        "node",
        "python",
        "golang",
        "rust",
        "ruby",
        "php",
        "composer",
        "elixir",
        "swift",
        "mcr.microsoft.com/dotnet/sdk",
        "mcr.microsoft.com/devcontainers/base",
        "mcr.microsoft.com/devcontainers/java",
        "mcr.microsoft.com/devcontainers/javascript-node",
        "mcr.microsoft.com/devcontainers/typescript-node",
        "mcr.microsoft.com/devcontainers/python",
        "mcr.microsoft.com/devcontainers/go",
        "mcr.microsoft.com/devcontainers/rust",
        "mcr.microsoft.com/devcontainers/dotnet",
        "mcr.microsoft.com/devcontainers/php",
        "mcr.microsoft.com/devcontainers/ruby",
    }
)

_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_INLINE_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_MANIFEST_FILES = (
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "settings.gradle",
    "settings.gradle.kts",
    "package.json",
    "pyproject.toml",
    "requirements.txt",
    "go.mod",
    "Cargo.toml",
    "Gemfile",
    "composer.json",
    "mix.exs",
    "Package.swift",
)
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
    "ALL_PROXY",
    "all_proxy",
)

_LLM_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "image": {"type": "string"},
        "stack": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["image", "stack", "reason"],
}


@dataclass(frozen=True)
class DevContainerImageSelection:
    image: str
    stack: str
    source: str  # "override" | "preset" | "llm" | "heuristic"
    reason: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "image": self.image,
            "stack": self.stack,
            "source": self.source,
            "reason": self.reason,
        }


def is_allowed_devcontainer_image(image_ref: str) -> bool:
    """Return True only when ``image_ref`` uses an allowlisted official repo and safe tag."""
    raw = (image_ref or "").strip()
    if not raw or any(ch.isspace() for ch in raw) or "@" in raw or ":" not in raw:
        return False
    repo, tag = raw.rsplit(":", 1)
    repo = repo.strip().lower()
    tag = tag.strip()
    if repo not in ALLOWED_OFFICIAL_REPOS:
        return False
    return _SAFE_TAG_RE.match(tag) is not None


def _open_local_url(req: urllib.request.Request, timeout: float) -> Any:
    has_proxy = any(bool(os.environ.get(var, "").strip()) for var in _PROXY_ENV_VARS)
    try:
        host = (urllib.parse.urlparse(req.full_url).hostname or "").strip().lower()
    except Exception:
        host = ""
    if has_proxy and host in _LOOPBACK_HOSTS:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _normalize_ollama_url(raw: str) -> str:
    cleaned = (raw or "").strip() or "http://127.0.0.1:11434"
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    cleaned = cleaned.replace("host.docker.internal", "127.0.0.1")
    return cleaned.rstrip("/")


def _collect_workspace_snapshot(workspace: Path) -> Tuple[List[str], Dict[str, str]]:
    """Collect top-level filenames and small bounded manifest excerpts for LLM classification."""
    if not workspace.is_dir():
        return [], {}
    try:
        entries = sorted(p.name for p in workspace.iterdir() if not p.name.startswith("."))[:40]
    except OSError:
        entries = []

    snippets: Dict[str, str] = {}
    for name in _MANIFEST_FILES:
        path = workspace / name
        if path.is_file():
            try:
                snippets[name] = path.read_text(encoding="utf-8", errors="replace")[:1800]
            except OSError:
                pass
    # Also detect .NET project files (*.csproj / *.fsproj).
    for ext in ("*.csproj", "*.fsproj"):
        for proj in sorted(workspace.glob(ext))[:2]:
            try:
                snippets[proj.name] = proj.read_text(encoding="utf-8", errors="replace")[:1800]
            except OSError:
                pass
    return entries, snippets


def heuristic_select_devcontainer_image(
    workspace: Path,
    prompt: str = "",
) -> DevContainerImageSelection:
    """Deterministic fallback selector based on workspace manifests and prompt keywords."""
    if workspace.is_dir():
        if (workspace / "build.gradle").is_file() or (workspace / "build.gradle.kts").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["java"],
                stack="java",
                source="heuristic",
                reason="Detected Gradle build file in workspace.",
            )
        if (workspace / "pom.xml").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["maven"],
                stack="maven",
                source="heuristic",
                reason="Detected pom.xml in workspace.",
            )
        if (workspace / "package.json").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["node"],
                stack="node",
                source="heuristic",
                reason="Detected package.json in workspace.",
            )
        if (workspace / "go.mod").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["go"],
                stack="go",
                source="heuristic",
                reason="Detected go.mod in workspace.",
            )
        if (workspace / "Cargo.toml").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["rust"],
                stack="rust",
                source="heuristic",
                reason="Detected Cargo.toml in workspace.",
            )
        if list(workspace.glob("*.csproj")) or list(workspace.glob("*.fsproj")):
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["dotnet"],
                stack="dotnet",
                source="heuristic",
                reason="Detected .NET project file in workspace.",
            )
        if (workspace / "Gemfile").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["ruby"],
                stack="ruby",
                source="heuristic",
                reason="Detected Gemfile in workspace.",
            )
        if (workspace / "composer.json").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["php"],
                stack="php",
                source="heuristic",
                reason="Detected composer.json in workspace.",
            )
        if (workspace / "mix.exs").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["elixir"],
                stack="elixir",
                source="heuristic",
                reason="Detected mix.exs in workspace.",
            )
        if (workspace / "pyproject.toml").is_file() or (workspace / "requirements.txt").is_file():
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES["python"],
                stack="python",
                source="heuristic",
                reason="Detected Python project manifest in workspace.",
            )

    blob = (prompt or "").lower()
    keyword_rules = (
        (("maven", "pom.xml"), "maven", "Prompt mentions Maven."),
        (("spring", "gradle", "java", "kotlin"), "java", "Prompt mentions Java/Gradle/Spring."),
        (
            ("typescript", "node", "express", "npm", "react", "next.js", "nestjs"),
            "node",
            "Prompt mentions Node.js/TypeScript.",
        ),
        (("golang", "go.mod", "go rest", "go api"), "go", "Prompt mentions Go."),
        (("rust", "cargo", "actix", "axum"), "rust", "Prompt mentions Rust/Cargo."),
        (("dotnet", ".net", "c#", "aspnet", "csproj"), "dotnet", "Prompt mentions .NET/C#."),
        (("ruby", "rails", "gemfile"), "ruby", "Prompt mentions Ruby."),
        (("php", "laravel", "symfony", "composer"), "php", "Prompt mentions PHP."),
        (("elixir", "phoenix", "mix.exs"), "elixir", "Prompt mentions Elixir."),
    )
    for keywords, stack_key, why in keyword_rules:
        if any(kw in blob for kw in keywords):
            return DevContainerImageSelection(
                image=STACK_PRESET_IMAGES[stack_key],
                stack=stack_key,
                source="heuristic",
                reason=why,
            )

    return DevContainerImageSelection(
        image=STACK_PRESET_IMAGES["python"],
        stack="python",
        source="heuristic",
        reason="Defaulted to Python 3.12 Dev Container image.",
    )


def _discover_ollama_model(ollama_url: str, explicit_model: str = "") -> Optional[str]:
    if explicit_model.strip():
        return explicit_model.strip()
    try:
        req = urllib.request.Request(f"{ollama_url}/api/tags", method="GET")
        with _open_local_url(req, timeout=2.0) as resp:
            if int(getattr(resp, "status", 200)) != 200:
                return None
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = data.get("models") if isinstance(data, dict) else None
        if isinstance(models, list) and models:
            # Prefer a smaller/faster installed model if multiple exist for sub-2s classification.
            def _size(item: Dict[str, Any]) -> int:
                val = item.get("size")
                return int(val) if isinstance(val, int) and val > 0 else 10**15

            ranked = sorted(
                (m for m in models if isinstance(m, dict) and str(m.get("name") or "").strip()),
                key=_size,
            )
            if ranked:
                return str(ranked[0]["name"]).strip()
    except Exception:
        return None
    return None


def _verify_image_manifest(image_ref: str) -> bool:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return True
    try:
        proc = subprocess.run(
            [docker_bin, "manifest", "inspect", image_ref],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        return proc.returncode == 0
    except Exception:
        return True


def llm_select_devcontainer_image(
    workspace: Path,
    prompt: str = "",
    *,
    ollama_url: str = "",
    model: str = "",
    timeout_seconds: float = 8.0,
    verify_manifest: bool = False,
) -> Optional[DevContainerImageSelection]:
    """Query local Ollama (``think=false``, JSON schema) for an allowlisted official Dev Container image."""
    base_url = _normalize_ollama_url(
        ollama_url or os.environ.get("OLLAMA_API_URL") or os.environ.get("OLLAMA_HOST") or ""
    )
    chosen_model = _discover_ollama_model(
        base_url,
        explicit_model=model or os.environ.get("OLLAMA_MODEL", ""),
    )
    if not chosen_model:
        return None

    entries, snippets = _collect_workspace_snapshot(workspace)
    allowed_list = ", ".join(sorted(ALLOWED_OFFICIAL_REPOS))
    user_payload = {
        "top_level_files": entries,
        "manifest_snippets": snippets,
        "task_prompt": (prompt or "")[:1000],
    }
    llm_prompt = (
        "Pick the single best official multi-arch (linux/amd64 + linux/arm64) Docker toolchain "
        "image for building and running tests for this project.\n"
        f"You MUST use one of these official repositories ONLY: {allowed_list}.\n"
        "Match any pinned language/JDK/Node/Python/.NET version shown in manifest_snippets "
        "(e.g., Java 11 Maven -> maven:3-eclipse-temurin-11, Java 21 Maven -> maven:3-eclipse-temurin-21, "
        "Java 25 Gradle -> gradle:jdk25, Node/TypeScript -> node:22-bookworm-slim, "
        "Python -> python:3.12-slim-bookworm, Go -> golang:1.24-bookworm, Rust -> rust:1-slim-bookworm, "
        ".NET 9 -> mcr.microsoft.com/dotnet/sdk:9.0).\n"
        "Respond with JSON matching {image, stack, reason}.\n\n"
        f"Project Context:\n{json.dumps(user_payload, indent=2)}"
    )

    body = json.dumps(
        {
            "model": chosen_model,
            "prompt": llm_prompt,
            "stream": False,
            "think": False,
            "format": _LLM_RESPONSE_SCHEMA,
            "options": {"temperature": 0.0, "num_predict": 200},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/generate",
        data=body,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with _open_local_url(req, timeout=timeout_seconds) as resp:
            if int(getattr(resp, "status", 200)) != 200:
                return None
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None

    text = str(raw.get("response") or "").strip() if isinstance(raw, dict) else ""
    text = _INLINE_THINK_RE.sub("", text).strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None

    image = str(parsed.get("image") or "").strip()
    stack = str(parsed.get("stack") or "custom").strip().lower() or "custom"
    reason = str(parsed.get("reason") or "Selected by local LLM.").strip()[:200]

    if not is_allowed_devcontainer_image(image):
        return None
    if verify_manifest and not _verify_image_manifest(image):
        return None

    return DevContainerImageSelection(
        image=image,
        stack=stack,
        source="llm",
        reason=reason,
    )


def select_devcontainer_image(
    workspace: Path,
    prompt: str = "",
    *,
    stack: str = "auto",
    override_image: str = "",
    use_llm: bool = True,
    ollama_url: str = "",
    model: str = "",
    verify_manifest: bool = False,
) -> DevContainerImageSelection:
    """Resolve the ephemeral Dev Container image: explicit override -> preset -> LLM -> heuristic."""
    if override_image.strip():
        return DevContainerImageSelection(
            image=override_image.strip(),
            stack=stack.strip().lower() or "custom",
            source="override",
            reason="Explicit --devcontainer-image override.",
        )

    preset = (stack or "auto").strip().lower()
    if preset != "auto":
        if preset not in STACK_PRESET_IMAGES:
            valid = "|".join(sorted(STACK_PRESET_IMAGES.keys()))
            raise ValueError(f"Unknown --stack preset '{preset}' (use auto|{valid}).")
        return DevContainerImageSelection(
            image=STACK_PRESET_IMAGES[preset],
            stack=preset,
            source="preset",
            reason=f"Explicit --stack {preset} preset.",
        )

    if use_llm:
        llm_choice = llm_select_devcontainer_image(
            workspace,
            prompt,
            ollama_url=ollama_url,
            model=model,
            verify_manifest=verify_manifest,
        )
        if llm_choice is not None:
            return llm_choice

    return heuristic_select_devcontainer_image(workspace, prompt)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Select a supply-chain-safe Dev Container toolchain image (LLM + heuristic fallback)."
    )
    parser.add_argument("--workspace", default=".", help="Host workspace directory.")
    parser.add_argument("--prompt", default="", help="Optional Swainiti task prompt text.")
    parser.add_argument(
        "--stack",
        default="auto",
        help="Stack preset (auto|java|maven|node|python|go|rust|dotnet|ruby|php|elixir|swift|base).",
    )
    parser.add_argument("--override-image", default="", help="Explicit image override.")
    parser.add_argument("--ollama-url", default="", help="Optional Ollama base URL.")
    parser.add_argument("--model", default="", help="Optional Ollama model override.")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM classification and use deterministic heuristics only.",
    )
    parser.add_argument(
        "--verify-manifest",
        action="store_true",
        help="Verify LLM-selected image tag exists via `docker manifest inspect`.",
    )
    parser.add_argument("--json", action="store_true", help="Output selection as JSON.")
    args = parser.parse_args(argv)

    try:
        selection = select_devcontainer_image(
            Path(args.workspace).resolve(),
            prompt=args.prompt,
            stack=args.stack,
            override_image=args.override_image,
            use_llm=not args.no_llm,
            ollama_url=args.ollama_url,
            model=args.model,
            verify_manifest=args.verify_manifest,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(selection.to_dict()))
    else:
        print(selection.image)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
