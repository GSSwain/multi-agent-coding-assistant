"""Agentic read-only brownfield codebase explorer and change localizer (#104).

Searches across the entire repository (beyond the first-40-file static repo map),
inspects candidate files on demand within strict workspace sandbox boundaries,
traces related callers and existing test files, detects ambiguity requiring HITL
clarification, and returns a grounded ``BrownfieldLocalizationOutput``.
"""

from __future__ import annotations

import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from swainiti.agents.base import BaseAgent
from swainiti.repo_summarizer import _BINARY_EXTENSIONS, _CODE_EXTENSIONS
from swainiti.schemas import (
    BrownfieldLocalizationOutput,
    CodebaseExploreTurnInput,
    CodebaseExploreTurnOutput,
)
from swainiti.security.redaction import is_sensitive_secret_path
from swainiti.test_runner import is_test_file_path
from swainiti.workspace import WorkspaceManager

logger = logging.getLogger(__name__)

_EXPLORE_STOPWORDS: Set[str] = {
    "about",
    "add",
    "after",
    "all",
    "also",
    "and",
    "any",
    "are",
    "before",
    "being",
    "between",
    "both",
    "bug",
    "build",
    "but",
    "can",
    "change",
    "changes",
    "code",
    "codebase",
    "create",
    "current",
    "does",
    "each",
    "edit",
    "existing",
    "feature",
    "file",
    "files",
    "fix",
    "for",
    "from",
    "function",
    "get",
    "have",
    "implement",
    "into",
    "just",
    "keep",
    "like",
    "make",
    "method",
    "modify",
    "more",
    "need",
    "new",
    "not",
    "now",
    "only",
    "our",
    "out",
    "over",
    "please",
    "project",
    "refactor",
    "remove",
    "repo",
    "repository",
    "service",
    "should",
    "some",
    "support",
    "system",
    "task",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "these",
    "this",
    "those",
    "through",
    "update",
    "use",
    "used",
    "using",
    "want",
    "when",
    "where",
    "which",
    "while",
    "with",
    "without",
    "work",
    "write",
}

_SYMBOL_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:public|private|protected|async|pub(?:\([^)]*\))?)?\s*"
    r"(?:class|interface|enum|record|struct|trait|type|def|func|fn|function)\s+([A-Za-z_]\w*)"
)


@dataclass(frozen=True)
class CodeSearchHit:
    """Ranked repository search match for brownfield change localization."""

    path: str
    score: float
    is_test: bool
    matched_terms: Tuple[str, ...]
    line_snippets: Tuple[str, ...]


def extract_search_keywords(task_description: str, max_terms: int = 12) -> List[str]:
    """Extract high-signal identifiers, paths, endpoints, and domain keywords from a prompt."""
    text = str(task_description or "")
    terms: List[str] = []
    seen: Set[str] = set()

    def _add(tok: str) -> None:
        clean = tok.strip("`'\".,;:()[]{}<>!?/")
        low = clean.lower()
        if len(low) < 3 or low in _EXPLORE_STOPWORDS or low in seen:
            return
        seen.add(low)
        terms.append(clean)

    # 1. Explicit file paths, module names, or backticked identifiers
    for match in re.finditer(r"`([^`\n]{2,80})`", text):
        _add(match.group(1))
    for match in re.finditer(
        r"\b[\w./-]+\.(?:py|java|kt|go|rs|ts|tsx|js|jsx|yml|yaml|toml|json|sql|xml)\b", text
    ):
        _add(match.group(0))
    # 2. HTTP route paths like /api/v1/orders or /health
    for match in re.finditer(r"(?<!\w)/[a-zA-Z0-9_/{}-]{2,40}", text):
        for seg in match.group(0).split("/"):
            if seg and not seg.startswith("{"):
                _add(seg)
    # 3. CamelCase / snake_case / kebab-case identifiers (and split parts)
    for match in re.finditer(r"\b[A-Za-z][A-Za-z0-9_-]{2,48}\b", text):
        raw = match.group(0)
        if "_" in raw or "-" in raw or any(c.isupper() for c in raw[1:]):
            _add(raw)
            for part in re.split(r"[_-]+|(?<=[a-z])(?=[A-Z])", raw):
                _add(part)
        else:
            _add(raw)

    return terms[:max_terms]


def build_directory_tree(repo_files: Sequence[str], max_dirs: int = 60) -> str:
    """Build a compact multi-module directory overview showing directory file counts & key files."""
    if not repo_files:
        return "(empty repository)"

    by_dir: Dict[str, List[str]] = defaultdict(list)
    for rel_path in repo_files:
        norm = str(rel_path).replace("\\", "/").lstrip("/")
        if norm.startswith(".swainiti/") or "/.swainiti/" in norm:
            continue
        parent = os.path.dirname(norm) or "."
        by_dir[parent].append(os.path.basename(norm))

    lines: List[str] = []
    sorted_dirs = sorted(by_dir.keys(), key=lambda d: (d.count("/"), d))
    for idx, directory in enumerate(sorted_dirs):
        if idx >= max_dirs:
            lines.append(f"... ({len(sorted_dirs) - max_dirs} more directories)")
            break
        files = sorted(by_dir[directory])
        preview = ", ".join(files[:6])
        if len(files) > 6:
            preview += f", ... (+{len(files) - 6} more)"
        lines.append(f"- {directory}/ ({len(files)} files): {preview}")
    return "\n".join(lines)


def _is_searchable_text_file(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("/")
    if norm.startswith(".swainiti/") or "/.swainiti/" in norm:
        return False
    if is_sensitive_secret_path(norm):
        return False
    ext = os.path.splitext(norm)[1].lower()
    if ext in _BINARY_EXTENSIONS:
        return False
    return True


def search_codebase(
    workspace: WorkspaceManager,
    repo_files: Sequence[str],
    terms: Sequence[str],
    *,
    max_matches: int = 25,
    max_files_scanned: int = 500,
    max_snippets_per_file: int = 3,
) -> List[CodeSearchHit]:
    """Search across all repository source/config/test files for ``terms`` and rank hits."""
    clean_terms = [str(t).strip().lower() for t in terms if len(str(t).strip()) >= 2]
    if not clean_terms or not repo_files:
        return []

    # Prioritize code files first if repo exceeds max_files_scanned
    code_candidates: List[str] = []
    other_candidates: List[str] = []
    for fp in repo_files:
        if not _is_searchable_text_file(fp):
            continue
        ext = os.path.splitext(fp)[1].lower()
        if ext in _CODE_EXTENSIONS:
            code_candidates.append(fp)
        else:
            other_candidates.append(fp)
    candidates = (code_candidates + other_candidates)[:max_files_scanned]

    hits: List[CodeSearchHit] = []
    for rel_path in candidates:
        norm_l = rel_path.replace("\\", "/").lower()
        path_score = 0.0
        matched_set: Set[str] = set()
        for term in clean_terms:
            if term in norm_l:
                path_score += 8.0
                matched_set.add(term)

        content = workspace.read_file(rel_path)
        if not content or content.startswith("Error"):
            if path_score > 0:
                hits.append(
                    CodeSearchHit(
                        path=rel_path,
                        score=path_score,
                        is_test=is_test_file_path(rel_path),
                        matched_terms=tuple(sorted(matched_set)),
                        line_snippets=(),
                    )
                )
            continue

        content_l = content.lower()
        present_in_content = [term for term in clean_terms if term in content_l]
        if not present_in_content and path_score == 0.0:
            continue

        body_score = 0.0
        snippets: List[str] = []
        for lineno, line in enumerate(content.splitlines(), start=1):
            line_l = line.lower()
            line_hits = [term for term in present_in_content if term in line_l]
            if not line_hits:
                continue
            matched_set.update(line_hits)
            is_sym_def = bool(_SYMBOL_DEF_RE.match(line))
            body_score += (4.0 if is_sym_def else 1.5) * len(line_hits)
            if len(snippets) < max_snippets_per_file:
                snippets.append(f"L{lineno}: {line.strip()[:120]}")
            if body_score >= 40.0 and len(snippets) >= max_snippets_per_file:
                break

        total_score = path_score + body_score + (3.0 * len(matched_set))
        if total_score > 0:
            hits.append(
                CodeSearchHit(
                    path=rel_path,
                    score=round(total_score, 2),
                    is_test=is_test_file_path(rel_path),
                    matched_terms=tuple(sorted(matched_set)),
                    line_snippets=tuple(snippets),
                )
            )

    hits.sort(key=lambda h: (-h.score, h.is_test, h.path))
    return hits[:max_matches]


def format_search_hits(hits: Sequence[CodeSearchHit], max_items: int = 20) -> str:
    """Format ranked ``CodeSearchHit`` items concisely for LLM inspection."""
    if not hits:
        return "(no direct keyword matches)"
    lines: List[str] = []
    for hit in hits[:max_items]:
        kind = "TEST" if hit.is_test else "SRC"
        terms_str = ", ".join(hit.matched_terms[:5])
        lines.append(f"- [{kind}] {hit.path} (score={hit.score:.1f}, terms={terms_str})")
        for snip in hit.line_snippets[:2]:
            lines.append(f"    {snip}")
    return "\n".join(lines)


def read_bounded_excerpt(
    workspace: WorkspaceManager,
    rel_path: str,
    *,
    start_line: int = 1,
    max_lines: int = 100,
    max_chars: int = 3600,
) -> str:
    """Read a bounded, line-numbered file excerpt strictly inside the allowed workspace."""
    raw = workspace.read_file(rel_path)
    if not raw or raw.startswith("Error"):
        return ""
    all_lines = raw.splitlines()
    start_idx = max(0, int(start_line) - 1)
    end_idx = min(len(all_lines), start_idx + max(1, int(max_lines)))
    numbered = [
        f"L{idx}: {line}"
        for idx, line in enumerate(all_lines[start_idx:end_idx], start=start_idx + 1)
    ]
    text = "\n".join(numbered)
    if end_idx < len(all_lines):
        text += f"\n... ({len(all_lines) - end_idx} more lines)"
    if len(text) > max_chars:
        text = text[: max_chars - 24].rstrip() + "\n... (excerpt truncated)"
    return text


def find_related_tests_and_callers(
    workspace: WorkspaceManager,
    repo_files: Sequence[str],
    target_files: Sequence[str],
    *,
    max_refs: int = 6,
    max_tests: int = 6,
) -> Tuple[List[str], List[str]]:
    """Locate existing caller/reference files and related test files for ``target_files``."""
    target_set = {fp.replace("\\", "/").lstrip("/") for fp in target_files if fp}
    if not target_set or not repo_files:
        return [], []

    stems: List[str] = []
    for fp in target_set:
        stem = os.path.splitext(os.path.basename(fp))[0]
        if len(stem) >= 3 and stem.lower() not in {
            "init",
            "__init__",
            "main",
            "index",
            "mod",
            "lib",
        }:
            stems.append(stem)

    if not stems:
        return [], []

    # 1. Direct filename match for tests (e.g. OrderService -> OrderServiceTest, invoice -> test_invoice)
    test_hits: List[str] = []
    seen_tests: Set[str] = set()
    stems_lower = [s.lower() for s in stems]
    for fp in repo_files:
        norm = fp.replace("\\", "/").lstrip("/")
        if norm in target_set or not is_test_file_path(norm):
            continue
        base_l = os.path.basename(norm).lower()
        if any(s in base_l for s in stems_lower):
            if norm not in seen_tests:
                seen_tests.add(norm)
                test_hits.append(norm)

    # 2. Content search for callers and additional tests importing/referencing target stems
    hits = search_codebase(
        workspace,
        [fp for fp in repo_files if fp.replace("\\", "/").lstrip("/") not in target_set],
        stems,
        max_matches=max_refs + max_tests + 6,
    )
    ref_hits: List[str] = []
    seen_refs: Set[str] = set()
    for hit in hits:
        norm = hit.path.replace("\\", "/").lstrip("/")
        if hit.is_test:
            if norm not in seen_tests and len(test_hits) < max_tests:
                seen_tests.add(norm)
                test_hits.append(norm)
        else:
            if norm not in seen_refs and len(ref_hits) < max_refs:
                seen_refs.add(norm)
                ref_hits.append(norm)

    return ref_hits[:max_refs], test_hits[:max_tests]


def _derive_target_modules(paths: Sequence[str], max_items: int = 6) -> List[str]:
    modules: List[str] = []
    for fp in paths:
        norm = fp.replace("\\", "/").lstrip("/")
        parts = norm.split("/")
        if len(parts) >= 2:
            mod = (
                "/".join(parts[:2])
                if parts[0] in ("src", "packages", "services", "modules", "apps")
                and len(parts) >= 3
                else parts[0]
            )
        else:
            mod = "."
        if mod not in modules:
            modules.append(mod)
        if len(modules) >= max_items:
            break
    return modules


def fallback_localize_brownfield(
    *,
    task_description: str,
    workspace: WorkspaceManager,
    repo_files: Sequence[str],
    initial_hits: Optional[Sequence[CodeSearchHit]] = None,
) -> BrownfieldLocalizationOutput:
    """Deterministic brownfield localization fallback when LLM exploration is unavailable."""
    keywords = extract_search_keywords(task_description)
    hits = (
        list(initial_hits)
        if initial_hits is not None
        else search_codebase(workspace, repo_files, keywords, max_matches=25)
    )
    src_hits = [h.path for h in hits if not h.is_test][:6]
    test_hits = [h.path for h in hits if h.is_test][:6]

    ref_files, linked_tests = find_related_tests_and_callers(workspace, repo_files, src_hits[:4])
    all_tests: List[str] = []
    for tf in list(linked_tests) + list(test_hits):
        if tf not in all_tests:
            all_tests.append(tf)

    return BrownfieldLocalizationOutput(
        understood_intent=str(task_description or "").strip(),
        target_modules=_derive_target_modules(src_hits or all_tests),
        target_files=src_hits[:5],
        new_files=[],
        reference_files=[rf for rf in ref_files if rf not in src_hits][:6],
        related_test_files=all_tests[:6],
        conventions_observed=[],
        ambiguous=False,
        clarifying_questions=[],
        confidence="MEDIUM" if src_hits else "LOW",
    )


def format_localization_context(
    localization: Optional[Dict[str, Any]],
    *,
    workspace: Optional[WorkspaceManager] = None,
    include_excerpts: bool = False,
    max_excerpt_chars: int = 2400,
) -> str:
    """Render structured brownfield localization findings into a prompt section for downstream agents."""
    if not isinstance(localization, dict) or not localization:
        return ""

    lines: List[str] = ["[Codebase Localization & Brownfield Scope]:"]
    intent = str(localization.get("understood_intent") or "").strip()
    if intent:
        lines.append(f"- Understood Intent: {intent}")
    for label, key in (
        ("Target Modules", "target_modules"),
        ("Target Files to Modify ([MODIFY])", "target_files"),
        ("Proposed New Files ([NEW])", "new_files"),
        ("Read-Only Reference / Caller Files ([REFERENCE])", "reference_files"),
        ("Existing Related Test Files (preserve & extend)", "related_test_files"),
    ):
        vals = localization.get(key)
        if isinstance(vals, list) and vals:
            lines.append(f"- {label}: " + ", ".join(str(v) for v in vals[:10]))

    conventions = localization.get("conventions_observed")
    if isinstance(conventions, list) and conventions:
        lines.append("- Observed Repo Conventions:")
        for conv in conventions[:6]:
            lines.append(f"  - {conv}")

    clarifications = localization.get("user_clarifications")
    if isinstance(clarifications, list) and clarifications:
        lines.append("- User Clarifications (Authoritative):")
        for item in clarifications:
            if isinstance(item, dict):
                q = str(item.get("question") or "").strip()
                a = str(item.get("answer") or "").strip()
                if q and a:
                    lines.append(f"  - Q: {q} -> A: {a}")
            elif str(item).strip():
                lines.append(f"  - {item}")

    if include_excerpts and workspace is not None:
        target_files = list(localization.get("target_files") or [])[:4]
        ref_files = list(localization.get("reference_files") or [])[:2]
        budget = max_excerpt_chars
        excerpt_blocks: List[str] = []
        for rel_path in target_files + ref_files:
            if budget <= 200:
                break
            excerpt = read_bounded_excerpt(
                workspace, str(rel_path), max_lines=60, max_chars=min(1200, budget)
            )
            if excerpt:
                block = f"### {rel_path}\n{excerpt}"
                excerpt_blocks.append(block)
                budget -= len(block)
        if excerpt_blocks:
            lines.append("\n[Inspected Target & Reference Excerpts]:")
            lines.extend(excerpt_blocks)

    return "\n".join(lines) if len(lines) > 1 else ""


class CodebaseExplorerAgent(BaseAgent):
    """Explores an existing brownfield repository (read-only) to localize where a change belongs."""

    def __init__(
        self,
        model_client: Any,
        repo_path: str = ".",
        allowed_directory: Optional[str] = None,
    ):
        super().__init__(
            "CodebaseExplorer",
            model_client,
            repo_path=repo_path,
            allowed_directory=allowed_directory,
        )

    def _build_system_instruction(self, *args: Any, **kwargs: Any) -> str:
        mode = str(kwargs.get("mode") or "localize")
        if mode == "explore":
            return (
                "You are Swainiti's Read-Only Brownfield Codebase Explorer.\n"
                "Given the user's request, repository directory tree, tech stack, and initial search hits, "
                "decide which specific repository files to inspect and/or which symbol/keyword queries to run "
                "to pinpoint EXACTLY where the change belongs across a multi-module codebase.\n"
                "Rules:\n"
                "1. Request ONLY existing relative file paths visible in the tree/search hits (max 6 files).\n"
                "2. Request targeted symbol/route/class/function search_terms (max 6 terms) when needed.\n"
                "3. Set `done=true` if the current evidence already clearly identifies target files, callers, and tests.\n"
                "4. Return strictly valid JSON matching `CodebaseExploreTurnOutput`."
            )
        return (
            "You are Swainiti's Brownfield Change Localization Agent.\n"
            "Synthesize the inspected repository files, search hits, and directory structure into a "
            "precise, grounded localization plan BEFORE any code is written.\n"
            "Rules:\n"
            "1. Only list REAL existing repository paths in `target_files`, `reference_files`, and `related_test_files`.\n"
            "2. Put proposed new files (following existing package/module directory conventions) in `new_files`.\n"
            "3. Include key callers/interfaces in `reference_files` and existing tests to run/extend in `related_test_files`.\n"
            "4. Set `ambiguous=true` and provide up to 3 concise `clarifying_questions` ONLY when there is genuine "
            "ambiguity in user intent, target module, or breaking vs backward-compatible behavior.\n"
            "5. Return strictly valid JSON matching `BrownfieldLocalizationOutput`."
        )

    def _build_prompt(self, *args: Any, **kwargs: Any) -> str:
        return str(kwargs.get("rendered_prompt") or "")

    @staticmethod
    def _validate_existing_paths(
        paths: Sequence[str], valid_map: Dict[str, str], *, limit: int = 8
    ) -> List[str]:
        out: List[str] = []
        for raw in paths:
            norm = str(raw or "").strip().replace("\\", "/").lstrip("/")
            matched = valid_map.get(norm)
            if matched and matched not in out:
                out.append(matched)
            if len(out) >= limit:
                break
        return out

    def explore(
        self,
        task_description: str,
        repo_files: Sequence[str],
        *,
        tech_context: Optional[Dict[str, Any]] = None,
        max_turns: int = 2,
    ) -> BrownfieldLocalizationOutput:
        """Run bounded read-only codebase exploration and return grounded change localization."""
        self._record_agent_run()
        ws = WorkspaceManager(self.repo_path, allowed_directory=self.allowed_directory)
        valid_files = [fp for fp in repo_files if _is_searchable_text_file(fp)]
        valid_map = {fp.replace("\\", "/").lstrip("/"): fp for fp in valid_files}

        initial_keywords = extract_search_keywords(task_description)
        all_hits = search_codebase(ws, valid_files, initial_keywords, max_matches=25)

        if self.model_client is None or not valid_files:
            return fallback_localize_brownfield(
                task_description=task_description,
                workspace=ws,
                repo_files=valid_files,
                initial_hits=all_hits,
            )

        dir_tree = build_directory_tree(valid_files, max_dirs=60)
        tech_summary = ""
        if isinstance(tech_context, dict) and tech_context:
            parts = [
                f"{k}={tech_context.get(k)}"
                for k in ("language", "framework", "build_tool", "test_framework")
                if tech_context.get(k)
            ]
            if tech_context.get("monorepo_packages"):
                parts.append(
                    "packages=" + ",".join(str(p) for p in tech_context["monorepo_packages"][:8])
                )
            tech_summary = ", ".join(parts)

        inspected_contents: Dict[str, str] = {}
        # Pre-inspect top 3 initial source hits so Turn 1 already sees concrete code context
        for hit in all_hits:
            if len(inspected_contents) >= 3:
                break
            if not hit.is_test:
                excerpt = read_bounded_excerpt(ws, hit.path, max_lines=70, max_chars=2400)
                if excerpt:
                    inspected_contents[hit.path] = excerpt

        hit_by_path: Dict[str, CodeSearchHit] = {h.path: h for h in all_hits}

        for turn in range(1, max(1, int(max_turns)) + 1):
            hits_text = format_search_hits(
                sorted(hit_by_path.values(), key=lambda h: (-h.score, h.is_test, h.path))
            )
            inspected_block = "\n\n".join(
                f"### {fp}\n{body}" for fp, body in list(inspected_contents.items())[:8]
            )
            turn_input = CodebaseExploreTurnInput(
                task_description=task_description,
                directory_tree=dir_tree,
                tech_context_summary=tech_summary,
                search_hits=hits_text,
                inspected_files=sorted(inspected_contents.keys()),
                turn=turn,
            )
            rendered = (
                f"User Task: {task_description}\n"
                + (f"Tech Stack: {tech_summary}\n" if tech_summary else "")
                + f"\n## Repository Directory Tree ({len(valid_files)} files)\n{dir_tree}\n\n"
                f"## Current Search Hits\n{hits_text}\n\n"
                + (f"## Inspected File Excerpts\n{inspected_block}\n\n" if inspected_block else "")
                + f"Exploration Turn {turn}/{max_turns}: Request additional `search_terms` and/or "
                "`read_files` to confirm exact change locations, or set `done=true`."
            )
            try:
                turn_out, _ = self._generate_structured(
                    input_schema=CodebaseExploreTurnInput,
                    output_schema=CodebaseExploreTurnOutput,
                    input_data=turn_input,
                    system_instruction=self._build_system_instruction(mode="explore"),
                    rendered_prompt=rendered,
                    phase="plan",
                )
            except Exception as exc:
                logger.warning("CodebaseExplorer turn %d failed (%s); falling back.", turn, exc)
                break

            if turn_out is None:
                break

            new_evidence = False
            if turn_out.search_terms:
                extra_hits = search_codebase(
                    ws, valid_files, turn_out.search_terms[:6], max_matches=18
                )
                for h in extra_hits:
                    prev = hit_by_path.get(h.path)
                    if prev is None or h.score > prev.score:
                        hit_by_path[h.path] = h
                        new_evidence = True

            for raw_fp in turn_out.read_files[:6]:
                norm = str(raw_fp).strip().replace("\\", "/").lstrip("/")
                matched = valid_map.get(norm)
                if matched and matched not in inspected_contents and len(inspected_contents) < 10:
                    excerpt = read_bounded_excerpt(ws, matched, max_lines=90, max_chars=2800)
                    if excerpt:
                        inspected_contents[matched] = excerpt
                        new_evidence = True

            if turn_out.done or not new_evidence:
                break

        # Final synthesis turn -> BrownfieldLocalizationOutput
        ranked_hits = sorted(hit_by_path.values(), key=lambda h: (-h.score, h.is_test, h.path))
        hits_text = format_search_hits(ranked_hits, max_items=24)
        inspected_block = "\n\n".join(
            f"### {fp}\n{body}" for fp, body in list(inspected_contents.items())[:10]
        )
        synth_input = CodebaseExploreTurnInput(
            task_description=task_description,
            directory_tree=dir_tree,
            tech_context_summary=tech_summary,
            search_hits=hits_text,
            inspected_files=sorted(inspected_contents.keys()),
            turn=max_turns + 1,
        )
        synth_prompt = (
            f"User Task: {task_description}\n"
            + (f"Tech Stack: {tech_summary}\n" if tech_summary else "")
            + f"\n## Repository Directory Tree ({len(valid_files)} files)\n{dir_tree}\n\n"
            f"## Ranked Repository Search Hits\n{hits_text}\n\n"
            + (f"## Inspected File Excerpts\n{inspected_block}\n\n" if inspected_block else "")
            + "Produce the final grounded `BrownfieldLocalizationOutput` JSON identifying where the "
            "change belongs, existing files to modify, reference callers, related tests, observed "
            "conventions, and any genuine ambiguity requiring user clarification."
        )
        try:
            localized, _ = self._generate_structured(
                input_schema=CodebaseExploreTurnInput,
                output_schema=BrownfieldLocalizationOutput,
                input_data=synth_input,
                system_instruction=self._build_system_instruction(mode="localize"),
                rendered_prompt=synth_prompt,
                phase="plan",
            )
        except Exception as exc:
            logger.warning(
                "CodebaseExplorer synthesis failed (%s); using deterministic fallback.", exc
            )
            localized = None

        if localized is None:
            return fallback_localize_brownfield(
                task_description=task_description,
                workspace=ws,
                repo_files=valid_files,
                initial_hits=ranked_hits,
            )

        # Ground all claimed existing paths against real repository files and enrich callers/tests
        target_files = self._validate_existing_paths(localized.target_files, valid_map, limit=8)
        reference_files = self._validate_existing_paths(
            localized.reference_files, valid_map, limit=8
        )
        related_tests = self._validate_existing_paths(
            localized.related_test_files, valid_map, limit=8
        )
        if not target_files:
            fallback = fallback_localize_brownfield(
                task_description=task_description,
                workspace=ws,
                repo_files=valid_files,
                initial_hits=ranked_hits,
            )
            target_files = fallback.target_files

        auto_refs, auto_tests = find_related_tests_and_callers(ws, valid_files, target_files)
        for rf in auto_refs:
            if rf not in target_files and rf not in reference_files and len(reference_files) < 8:
                reference_files.append(rf)
        for tf in auto_tests:
            if tf not in related_tests and len(related_tests) < 8:
                related_tests.append(tf)

        clean_new = [
            str(fp).strip().replace("\\", "/").lstrip("/")
            for fp in localized.new_files
            if str(fp).strip() and str(fp).strip().replace("\\", "/").lstrip("/") not in valid_map
        ][:8]

        return BrownfieldLocalizationOutput(
            understood_intent=localized.understood_intent.strip() or task_description.strip(),
            target_modules=localized.target_modules[:6]
            or _derive_target_modules(target_files + clean_new),
            target_files=target_files,
            new_files=clean_new,
            reference_files=reference_files,
            related_test_files=related_tests,
            conventions_observed=localized.conventions_observed[:8],
            ambiguous=bool(localized.ambiguous and localized.clarifying_questions),
            clarifying_questions=localized.clarifying_questions[:3],
            confidence=localized.confidence,
        )
