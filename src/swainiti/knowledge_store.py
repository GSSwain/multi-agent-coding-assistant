"""Global researched technology knowledge store for Swainiti.

Persists researched technology versions, release dates, recommended defaults,
build/wrapper requirements, official documentation links, and version-specific
examples globally under ``~/.swainiti/knowledge/`` (overridable via
``SWAINITI_KNOWLEDGE_DIR``) with a configurable 24-hour TTL
(``SWAINITI_KNOWLEDGE_TTL_HOURS``).
"""

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from swainiti.security.guardrails import validate_knowledge_entry_data

KNOWLEDGE_DIR_ENV = "SWAINITI_KNOWLEDGE_DIR"
KNOWLEDGE_TTL_HOURS_ENV = "SWAINITI_KNOWLEDGE_TTL_HOURS"
DEFAULT_KNOWLEDGE_TTL_HOURS = 24.0

_TECH_ALIASES: Dict[str, str] = {
    "springboot": "spring-boot",
    "spring boot": "spring-boot",
    "spring_boot": "spring-boot",
    "spring framework": "spring-framework",
    "spring_framework": "spring-framework",
    "next.js": "nextjs",
    "next": "nextjs",
    "node.js": "nodejs",
    "node": "nodejs",
    "vue.js": "vue",
    "vuejs": "vue",
    "nuxt.js": "nuxt",
    "nuxtjs": "nuxt",
    "sveltekit": "sveltekit",
    "svelte-kit": "sveltekit",
    "nest.js": "nestjs",
    "express.js": "express",
    "expressjs": "express",
    "golang": "go",
    "postgresql": "postgres",
    "ts": "typescript",
    "js": "javascript",
    "py": "python",
    "c#": "dotnet",
    "csharp": "dotnet",
    ".net": "dotnet",
    "asp.net": "dotnet",
    "aspnet": "dotnet",
    "asp-net": "dotnet",
    "aspnet-core": "dotnet",
    "ruby on rails": "rails",
    "ruby-on-rails": "rails",
    "actix": "actix-web",
    "gin-gonic": "gin",
}


def normalize_tech_key(name: str) -> str:
    """Normalize a technology/framework name into a safe canonical slug."""
    raw = (name or "").strip().lower()
    if not raw:
        return ""
    if raw in _TECH_ALIASES:
        return _TECH_ALIASES[raw]
    slug = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    return _TECH_ALIASES.get(slug, slug)


def get_knowledge_dir(knowledge_dir: Optional[str] = None) -> Path:
    """Resolve the global knowledge directory (default: ``~/.swainiti/knowledge``)."""
    if knowledge_dir:
        return Path(knowledge_dir).expanduser()
    env_override = os.environ.get(KNOWLEDGE_DIR_ENV, "").strip()
    if env_override:
        return Path(env_override).expanduser()
    return Path.home() / ".swainiti" / "knowledge"


def get_knowledge_ttl_hours(ttl_hours: Optional[float] = None) -> float:
    """Resolve the cache TTL in hours (default: 24.0)."""
    if ttl_hours is not None:
        return max(0.0, float(ttl_hours))
    raw = os.environ.get(KNOWLEDGE_TTL_HOURS_ENV, "").strip()
    if raw:
        try:
            parsed = float(raw)
            if parsed >= 0:
                return parsed
        except ValueError:
            pass
    return DEFAULT_KNOWLEDGE_TTL_HOURS


@dataclass(frozen=True)
class KnowledgeEntry:
    """Immutable researched knowledge record for a single technology or framework."""

    technology: str
    display_name: str
    ecosystem: str = "general"
    latest_version: str = ""
    lts_version: str = ""
    release_date: str = ""
    recommended_defaults: Dict[str, Any] = field(default_factory=dict)
    build_requirements: List[str] = field(default_factory=list)
    official_sources: List[Dict[str, str]] = field(default_factory=list)
    examples: Dict[str, str] = field(default_factory=dict)
    summary: str = ""
    refreshed_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize entry to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Optional["KnowledgeEntry"]:
        """Deserialize an entry safely; returns None on malformed input."""
        if not isinstance(data, dict):
            return None
        tech = normalize_tech_key(str(data.get("technology") or ""))
        if not tech:
            return None
        display_name = str(data.get("display_name") or tech).strip()
        ecosystem = str(data.get("ecosystem") or "general").strip()
        latest_version = str(data.get("latest_version") or "").strip()
        lts_version = str(data.get("lts_version") or "").strip()
        release_date = str(data.get("release_date") or "").strip()
        raw_defaults = data.get("recommended_defaults")
        recommended_defaults = dict(raw_defaults) if isinstance(raw_defaults, dict) else {}
        raw_build_reqs = data.get("build_requirements")
        build_requirements = (
            [str(item).strip() for item in raw_build_reqs if str(item).strip()]
            if isinstance(raw_build_reqs, list)
            else []
        )
        raw_sources = data.get("official_sources")
        official_sources: List[Dict[str, str]] = []
        if isinstance(raw_sources, list):
            for src in raw_sources:
                if isinstance(src, dict):
                    official_sources.append({str(k): str(v) for k, v in src.items()})
        raw_examples = data.get("examples")
        examples: Dict[str, str] = {}
        if isinstance(raw_examples, dict):
            for k, v in raw_examples.items():
                if isinstance(k, str) and isinstance(v, str) and v.strip():
                    examples[k.strip().lower()] = v.strip()
        summary = str(data.get("summary") or "").strip()
        refreshed_at = str(data.get("refreshed_at") or "").strip()
        return cls(
            technology=tech,
            display_name=display_name,
            ecosystem=ecosystem,
            latest_version=latest_version,
            lts_version=lts_version,
            release_date=release_date,
            recommended_defaults=recommended_defaults,
            build_requirements=build_requirements,
            official_sources=official_sources,
            examples=examples,
            summary=summary,
            refreshed_at=refreshed_at,
        )


def _entry_file_path(tech_key: str, knowledge_dir: Optional[str] = None) -> Optional[Path]:
    slug = normalize_tech_key(tech_key)
    if not slug or "/" in slug or "\\" in slug or ".." in slug:
        return None
    root = get_knowledge_dir(knowledge_dir).resolve()
    target = (root / f"{slug}.json").resolve()
    try:
        if os.path.commonpath([str(root), str(target)]) != str(root):
            return None
    except ValueError:
        return None
    return target


def _parse_iso_timestamp(ts: str) -> Optional[datetime]:
    raw = (ts or "").strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def is_knowledge_fresh(
    entry: Optional[KnowledgeEntry],
    *,
    ttl_hours: Optional[float] = None,
    now: Optional[datetime] = None,
) -> bool:
    """Return True when ``entry`` exists and its ``refreshed_at`` age is within ``ttl_hours``."""
    if entry is None:
        return False
    refreshed = _parse_iso_timestamp(entry.refreshed_at)
    if refreshed is None:
        return False
    current = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    effective_ttl = get_knowledge_ttl_hours(ttl_hours)
    if effective_ttl <= 0:
        return False
    age = current - refreshed
    if age < timedelta(seconds=0):
        # Clock skew: treat mildly future timestamps as fresh
        return True
    return age < timedelta(hours=effective_ttl)


def load_knowledge(
    tech_key: str,
    *,
    knowledge_dir: Optional[str] = None,
) -> Optional[KnowledgeEntry]:
    """Load a persisted knowledge entry for ``tech_key`` from ``~/.swainiti/knowledge/``."""
    target = _entry_file_path(tech_key, knowledge_dir=knowledge_dir)
    if target is None or not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    ok, _errors = validate_knowledge_entry_data(raw)
    if not ok:
        return None
    return KnowledgeEntry.from_dict(raw)


def save_knowledge(
    entry: KnowledgeEntry,
    *,
    knowledge_dir: Optional[str] = None,
) -> Path:
    """Atomically write ``entry`` to ``~/.swainiti/knowledge/<technology>.json``."""
    slug = normalize_tech_key(entry.technology)
    if not slug:
        raise ValueError(f"Invalid technology key: {entry.technology!r}")
    target = _entry_file_path(slug, knowledge_dir=knowledge_dir)
    if target is None:
        raise ValueError(f"Unsafe knowledge path for technology: {entry.technology!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = entry.to_dict()
    data["technology"] = slug
    if not data.get("refreshed_at"):
        data["refreshed_at"] = datetime.now(timezone.utc).isoformat()
    ok, errors = validate_knowledge_entry_data(data)
    if not ok:
        raise ValueError(
            f"Refusing to persist unsafe knowledge entry '{slug}': {'; '.join(errors)}"
        )
    payload = json.dumps(data, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".knowledge-{slug}-",
        suffix=".tmp",
        dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def list_knowledge(*, knowledge_dir: Optional[str] = None) -> List[KnowledgeEntry]:
    """List all valid persisted knowledge entries in ``~/.swainiti/knowledge/``."""
    root = get_knowledge_dir(knowledge_dir)
    if not root.is_dir():
        return []
    entries: List[KnowledgeEntry] = []
    for path in sorted(root.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        parsed = KnowledgeEntry.from_dict(raw)
        if parsed is not None:
            entries.append(parsed)
    return entries


def delete_knowledge(
    tech_key: str,
    *,
    knowledge_dir: Optional[str] = None,
) -> bool:
    """Remove a persisted knowledge entry if present. Returns True when deleted."""
    target = _entry_file_path(tech_key, knowledge_dir=knowledge_dir)
    if target is None or not target.is_file():
        return False
    try:
        target.unlink()
        return True
    except OSError:
        return False
