import difflib
import hashlib
import json
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from swainiti.security.guardrails import validate_safe_output_path
from swainiti.security.redaction import is_sensitive_secret_path, redact_secrets, redact_structure


class WorkspaceManager:
    """Manages workspace file interactions, repository exploration, diff line block tracking,

    progress metadata under .swainiti, and sandbox safety.
    """

    def __init__(self, repo_path: str = ".", allowed_directory: Optional[str] = None):
        self.repo_path = os.path.abspath(repo_path)
        self.swainiti_dir = os.path.join(self.repo_path, ".swainiti")
        self.allowed_directory = allowed_directory or "."

    @staticmethod
    def generate_task_slug(task_description: str) -> str:
        """Generate a safe, collision-resistant task directory slug (max 30 chars).

        For short task names (<= 24 chars), returns the clean alphanumeric slug directly.
        For longer descriptions, appends a 6-character SHA-256 hash suffix to prevent
        truncation collisions across tasks that share the same prefix.
        """
        raw_slug = "".join(c if c.isalnum() else "-" for c in task_description).strip("-").lower()
        while "--" in raw_slug:
            raw_slug = raw_slug.replace("--", "-")
        if not raw_slug:
            return "default"
        if len(task_description) <= 24 and len(raw_slug) <= 24:
            return raw_slug
        task_hash = hashlib.sha256(task_description.encode("utf-8")).hexdigest()[:6]
        prefix = raw_slug[:23].rstrip("-")
        return f"{prefix}-{task_hash}"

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

    @staticmethod
    def normalize_relative_path(rel_path: str) -> str:
        """Normalize a relative workspace path to forward slashes without leading separators."""
        return rel_path.strip().replace("\\", "/").lstrip("/")

    def _prepare_workspace_path(self, rel_path: str) -> Optional[str]:
        """Prepare a path for joining with repo_path, rejecting cross-OS absolute escapes."""
        stripped = rel_path.strip()
        if self._is_unc_path(stripped):
            return None
        if self._is_windows_drive_path(stripped):
            if os.name != "nt":
                return None
            return stripped
        return stripped.replace("\\", "/")

    def is_path_safe(self, abs_path: str) -> bool:
        """Validates that a resolved path resides strictly inside the repository root."""
        try:
            real_repo = os.path.realpath(self.repo_path)
            real_path = os.path.realpath(abs_path)
            common = os.path.commonpath([real_repo, real_path])
            return common == real_repo
        except Exception:
            return False

    def is_path_in_workspace(self, rel_path: str) -> bool:
        """Validates that a resolved path resides strictly inside the workspace repository root."""
        prepared = self._prepare_workspace_path(rel_path)
        if prepared is None:
            return False
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        return self.is_path_safe(abs_path)

    def is_path_under_allowed_directory(self, rel_path: str) -> bool:
        """Validates that a path resides strictly inside the allowed directory."""
        prepared = self._prepare_workspace_path(rel_path)
        if prepared is None:
            return False
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        if not self.is_path_safe(abs_path):
            return False
        try:
            real_allowed = os.path.realpath(self.abs_allowed_directory)
            real_path = os.path.realpath(abs_path)
            common = os.path.commonpath([real_allowed, real_path])
            return common == real_allowed
        except Exception:
            return False

    _IGNORED_LIST_DIRS = frozenset(
        {
            "node_modules",
            "__pycache__",
            "target",
            "build",
            "dist",
            "out",
            "venv",
            "coverage",
        }
    )

    def list_files(self, target_path: Optional[str] = None) -> List[str]:
        """List all non-hidden, non-ignored files in the repository under allowed_directory."""
        base_dir = os.path.abspath(target_path) if target_path else self.abs_allowed_directory
        if not self.is_path_safe(base_dir):
            return []

        files_list = []
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = sorted(
                d for d in dirs if not d.startswith(".") and d not in self._IGNORED_LIST_DIRS
            )
            for file in sorted(files):
                if not file.startswith("."):
                    rel_path = os.path.relpath(os.path.join(root, file), self.repo_path)
                    norm_rel = rel_path.replace("\\", "/")
                    if is_sensitive_secret_path(norm_rel):
                        continue
                    files_list.append(norm_rel)
        return files_list

    def read_file(self, rel_path: str) -> str:
        """Read file contents safely within workspace and allowed_directory bounds."""
        prepared = self._prepare_workspace_path(rel_path)
        if prepared is None:
            return f"Error: Path {rel_path} escapes repository root {self.repo_path}"
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        if not self.is_path_safe(abs_path):
            return f"Error: Path {rel_path} escapes repository root {self.repo_path}"
        clean_rel = os.path.relpath(abs_path, self.repo_path).replace("\\", "/")
        is_swainiti_internal = clean_rel == ".swainiti" or clean_rel.startswith(".swainiti/")
        if not is_swainiti_internal and is_sensitive_secret_path(clean_rel):
            return f"Error: Access blocked for sensitive secret file: {rel_path}"
        if not is_swainiti_internal and not self.is_path_under_allowed_directory(prepared):
            return f"Error: Path {rel_path} is outside allowed directory {self.allowed_directory}"
        try:
            with open(abs_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            return f"Error reading file {rel_path}: {e}"

    def is_path_deletable(self, rel_path: str) -> bool:
        """Return True only when ``rel_path`` may be safely deleted inside the approved workspace.

        Blocks path traversal, cross-OS absolute/UNC paths, paths outside ``allowed_directory``,
        the repository root itself, and protected metadata directories (``.git`` and ``.swainiti``).
        """
        if not rel_path or self._is_unc_path(rel_path) or self._is_windows_drive_path(rel_path):
            return False
        prepared = self._prepare_workspace_path(rel_path)
        if prepared is None:
            return False
        clean_rel = self.normalize_relative_path(prepared)
        if not clean_rel or clean_rel in {".", ".."} or ".." in clean_rel.split("/"):
            return False
        top_part = clean_rel.split("/", 1)[0].lower()
        if top_part in {".git", ".swainiti"}:
            return False
        abs_path = os.path.abspath(os.path.join(self.repo_path, clean_rel))
        if not self.is_path_safe(abs_path):
            return False
        if os.path.realpath(abs_path) == os.path.realpath(self.repo_path):
            return False
        return self.is_path_under_allowed_directory(clean_rel)

    @staticmethod
    def apply_content_deletion(existing_content: str, snippet: str) -> Tuple[str, bool]:
        """Remove ``snippet`` from ``existing_content`` safely.

        Tries exact match first, then normalized line-ending / trailing-whitespace match.
        Returns ``(updated_content, changed)``.
        """
        if not existing_content or not snippet:
            return existing_content, False

        norm_content = existing_content.replace("\r\n", "\n")
        norm_snippet = snippet.replace("\r\n", "\n")

        if norm_snippet in norm_content:
            updated = norm_content.replace(norm_snippet, "", 1)
            updated = updated.replace("\n\n\n", "\n\n")
            return updated, True

        # Fallback: match contiguous stripped lines when indentation/trailing spaces differ
        content_lines = norm_content.splitlines(keepends=True)
        snippet_lines = [line.strip() for line in norm_snippet.strip().splitlines()]
        if not snippet_lines:
            return existing_content, False

        n = len(snippet_lines)
        for idx in range(len(content_lines) - n + 1):
            window = [content_lines[idx + j].strip() for j in range(n)]
            if window == snippet_lines:
                remaining = content_lines[:idx] + content_lines[idx + n :]
                updated = "".join(remaining).replace("\n\n\n", "\n\n")
                return updated, True

        return existing_content, False

    def delete_file(self, rel_path: str) -> str:
        """Delete a file safely within the approved workspace directory."""
        if not self.is_path_deletable(rel_path):
            return f"Error: Deletion blocked outside approved workspace or in protected directory: {rel_path}"
        clean_rel = self.normalize_relative_path(rel_path)
        abs_path = os.path.abspath(os.path.join(self.repo_path, clean_rel))
        if not os.path.exists(abs_path):
            return f"Already absent: {clean_rel}"
        if os.path.isdir(abs_path):
            return f"Error: Refusing to delete directory via file directive: {clean_rel}"
        try:
            os.remove(abs_path)
            return f"Successfully deleted {clean_rel}"
        except Exception as e:
            return f"Error deleting {clean_rel}: {e}"

    def remove_from_staging(self, task_name: str, rel_paths: Sequence[str]) -> List[str]:
        """Remove deleted relative paths from ``.swainiti/<task>/staging`` safely."""
        staging_dir = self.get_staging_dir(task_name)
        if not os.path.exists(staging_dir):
            return []
        real_staging = os.path.realpath(staging_dir)
        removed: List[str] = []
        for rel_path in rel_paths:
            if not self.is_path_deletable(rel_path):
                continue
            clean_rel = self.normalize_relative_path(rel_path)
            abs_staging = os.path.abspath(os.path.join(staging_dir, clean_rel))
            try:
                real_target = os.path.realpath(abs_staging)
                if os.path.commonpath([real_staging, real_target]) != real_staging:
                    continue
                if os.path.isfile(abs_staging):
                    os.remove(abs_staging)
                    removed.append(clean_rel)
            except OSError:
                continue
        return removed

    def apply_deletions(
        self, deleted_paths: Sequence[str], sandbox_read_only: bool = False
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """Apply approved whole-file deletions on disk, enforcing strict workspace safety."""
        summary_records: List[Dict[str, Any]] = []
        deleted_count = 0
        seen: set[str] = set()

        for rel_path in deleted_paths:
            clean_rel = self.normalize_relative_path(rel_path)
            if clean_rel in seen:
                continue
            seen.add(clean_rel)

            if not self.is_path_deletable(rel_path):
                summary_records.append(
                    self._make_record(rel_path, "Failed: Deletion blocked by sandbox", safe=False)
                )
                continue

            abs_path = os.path.abspath(os.path.join(self.repo_path, clean_rel))
            if not os.path.exists(abs_path):
                continue

            if sandbox_read_only:
                summary_records.append(self._make_record(clean_rel, "Deleted (Dry-Run)", 0))
                continue

            res = self.delete_file(clean_rel)
            if res.startswith("Successfully deleted"):
                deleted_count += 1
                summary_records.append(self._make_record(clean_rel, "Deleted", 0))
            else:
                summary_records.append(self._make_record(clean_rel, f"Failed: {res}", safe=False))

        return deleted_count, summary_records

    def write_file(self, rel_path: str, content: str) -> str:
        """Write file contents safely within the workspace."""
        prepared = self._prepare_workspace_path(rel_path)
        if prepared is None:
            return f"Error: Path {rel_path} escapes repository root {self.repo_path}"
        abs_path = os.path.abspath(os.path.join(self.repo_path, prepared))
        if not self.is_path_safe(abs_path):
            return f"Error: Path {rel_path} escapes repository root {self.repo_path}"
        clean_rel = os.path.relpath(abs_path, self.repo_path).replace("\\", "/")
        is_swainiti_internal = clean_rel == ".swainiti" or clean_rel.startswith(".swainiti/")
        if not is_swainiti_internal:
            ok, reason = validate_safe_output_path(clean_rel)
            if not ok:
                return f"Error: Write blocked ({reason})"
        try:
            os.makedirs(os.path.dirname(abs_path), exist_ok=True)
            with open(abs_path, "w", encoding="utf-8") as f:
                f.write(content)
            return f"Successfully wrote to {rel_path}"
        except Exception as e:
            return f"Error writing to {rel_path}: {e}"

    def compute_file_blocks(
        self, files: Dict[str, str], existing_contents: Optional[Dict[str, str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Compute the file and line blocks modified or added in each file."""
        file_blocks: Dict[str, List[Dict[str, Any]]] = {}
        normalized_existing: Dict[str, str] = {}
        if existing_contents:
            for k, v in existing_contents.items():
                normalized_existing[self.normalize_relative_path(k)] = v

        for rel_path, new_content in files.items():
            clean_rel_path = self.normalize_relative_path(rel_path)
            new_lines = new_content.splitlines(keepends=True)

            old_content = ""
            if normalized_existing and clean_rel_path in normalized_existing:
                old_content = normalized_existing[clean_rel_path]
            else:
                existing = self.read_file(clean_rel_path)
                if not existing.startswith("Error"):
                    old_content = existing

            if not old_content:
                # Completely new file
                file_blocks[clean_rel_path] = [
                    {
                        "start_line": 1,
                        "end_line": max(1, len(new_lines)),
                        "tag": "created",
                        "code": new_content,
                    }
                ]
            else:
                old_lines = old_content.splitlines(keepends=True)
                matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
                blocks: List[Dict[str, Any]] = []

                for tag, i1, i2, j1, j2 in matcher.get_opcodes():
                    if tag != "equal":
                        start_line = j1 + 1
                        end_line = max(j1 + 1, j2)
                        code_snippet = "".join(new_lines[j1:j2])
                        blocks.append(
                            {
                                "start_line": start_line,
                                "end_line": end_line,
                                "tag": tag,
                                "code": code_snippet,
                            }
                        )

                if not blocks:
                    blocks = [
                        {
                            "start_line": 1,
                            "end_line": max(1, len(new_lines)),
                            "tag": "full",
                            "code": new_content,
                        }
                    ]

                file_blocks[clean_rel_path] = blocks

        return file_blocks

    @staticmethod
    def _make_record(path: str, action: str, size: int = 0, *, safe: bool = True) -> Dict[str, Any]:
        return {"path": path, "action": action, "size": str(size), "safe": safe}

    def apply_changes(
        self, generated_files: Dict[str, str], sandbox_read_only: bool = False
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """Apply a batch of generated files to disk, enforcing sandbox safety.

        Returns (written_count, summary_records).
        """
        summary_records: List[Dict[str, Any]] = []
        written_count = 0

        for rel_path, content in generated_files.items():
            if self._is_unc_path(rel_path) or self._is_windows_drive_path(rel_path):
                summary_records.append(
                    self._make_record(rel_path, "Failed: Sandbox escape blocked", safe=False)
                )
                continue
            clean_rel_path = self.normalize_relative_path(rel_path)
            abs_path = os.path.abspath(os.path.join(self.repo_path, clean_rel_path))

            if not self.is_path_safe(abs_path):
                summary_records.append(
                    self._make_record(rel_path, "Failed: Sandbox escape blocked", safe=False)
                )
                continue

            action = "Modified" if os.path.exists(abs_path) else "Created"
            if sandbox_read_only:
                summary_records.append(
                    self._make_record(clean_rel_path, f"{action} (Dry-Run)", len(content))
                )
                continue

            res = self.write_file(clean_rel_path, content)
            if "Successfully" in res:
                written_count += 1
                summary_records.append(self._make_record(clean_rel_path, action, len(content)))
            else:
                summary_records.append(
                    self._make_record(clean_rel_path, f"Failed: {res}", safe=False)
                )

        return written_count, summary_records

    def get_task_dir(self, task_name: str) -> str:
        """Returns the absolute path to the task's metadata directory: .swainiti/<task>."""
        safe_task = (
            "".join(c if c.isalnum() else "-" for c in task_name[:30]).strip("-").lower()
            or "default"
        )
        return os.path.join(self.swainiti_dir, safe_task)

    def get_staging_dir(self, task_name: str) -> str:
        """Returns the absolute path to the task's staging directory: .swainiti/<task>/staging."""
        return os.path.join(self.get_task_dir(task_name), "staging")

    def flush_to_staging(
        self, task_name: str, files: Dict[str, str], *, prune_stale: bool = False
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """Flush a batch of generated or updated files to the task's staging directory.

        This checkpoints progress to disk incrementally without touching the main workspace.
        When ``prune_stale=True`` (used for full-snapshot flushes before review, rollback,
        or promotion), removes leftover files in staging that are not part of ``files``
        so stale artifacts from earlier runs or rolled-back attempts cannot be promoted.
        """
        staging_dir = self.get_staging_dir(task_name)
        os.makedirs(staging_dir, exist_ok=True)
        real_staging = os.path.realpath(staging_dir)
        summary_records: List[Dict[str, Any]] = []
        written_count = 0
        expected_paths: set[str] = set()

        for rel_path, content in files.items():
            if self._is_unc_path(rel_path) or self._is_windows_drive_path(rel_path):
                summary_records.append(
                    self._make_record(rel_path, "Failed: Staging escape blocked", safe=False)
                )
                continue
            clean_rel_path = self.normalize_relative_path(rel_path)
            abs_staging_path = os.path.abspath(os.path.join(staging_dir, clean_rel_path))

            try:
                real_target = os.path.realpath(abs_staging_path)
                if os.path.commonpath([real_staging, real_target]) != real_staging:
                    summary_records.append(
                        self._make_record(
                            clean_rel_path, "Failed: Staging escape blocked", safe=False
                        )
                    )
                    continue
            except Exception as exc:
                summary_records.append(
                    self._make_record(
                        clean_rel_path, f"Failed: Staging escape blocked ({exc})", safe=False
                    )
                )
                continue

            try:
                os.makedirs(os.path.dirname(abs_staging_path), exist_ok=True)
                with open(abs_staging_path, "w", encoding="utf-8") as f:
                    f.write(content)
                written_count += 1
                expected_paths.add(clean_rel_path)
                summary_records.append(self._make_record(clean_rel_path, "Staged", len(content)))
            except Exception as exc:
                summary_records.append(
                    self._make_record(clean_rel_path, f"Failed: {exc}", safe=False)
                )

        if prune_stale and os.path.isdir(staging_dir):
            self._prune_stale_staging_files(task_name, staging_dir, real_staging, expected_paths)

        return written_count, summary_records

    def _prune_stale_staging_files(
        self, task_name: str, staging_dir: str, real_staging: str, expected_paths: set[str]
    ) -> None:
        """Delete staged files absent from ``expected_paths`` and prune empty directories."""
        for existing_rel in self.list_staging_files(task_name):
            if existing_rel in expected_paths:
                continue
            abs_stale = os.path.abspath(os.path.join(staging_dir, existing_rel))
            try:
                within_staging = (
                    os.path.commonpath([real_staging, os.path.realpath(abs_stale)]) == real_staging
                )
                if within_staging and os.path.isfile(abs_stale):
                    os.remove(abs_stale)
            except OSError:
                continue

        for dirpath, dirnames, filenames in os.walk(staging_dir, topdown=False):
            if dirpath == staging_dir or dirnames or filenames:
                continue
            try:
                os.rmdir(dirpath)
            except OSError:
                pass

    _STAGING_SKIP_DIRS = frozenset(
        {
            "__pycache__",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            ".gradle",
            "node_modules",
            ".git",
        }
    )
    _STAGING_SKIP_FILES = frozenset({".DS_Store", "Thumbs.db"})
    _STAGING_SKIP_SUFFIXES = (".pyc", ".pyo")

    def list_staging_files(self, task_name: str) -> List[str]:
        """List all relative file paths currently staged under .swainiti/<task>/staging."""
        staging_dir = self.get_staging_dir(task_name)
        if not os.path.exists(staging_dir):
            return []

        staged_list = []
        for root, dirnames, files in os.walk(staging_dir):
            dirnames[:] = [d for d in dirnames if d not in self._STAGING_SKIP_DIRS]
            for file in files:
                if file in self._STAGING_SKIP_FILES or file.endswith(self._STAGING_SKIP_SUFFIXES):
                    continue
                abs_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_path, staging_dir).replace("\\", "/")
                staged_list.append(rel_path)
        return sorted(staged_list)

    def read_staging_file(self, task_name: str, rel_path: str) -> str:
        """Read a file from the task's staging directory."""
        if self._is_unc_path(rel_path) or self._is_windows_drive_path(rel_path):
            return f"Error reading staged file {rel_path}: staging escape blocked"
        clean_rel = self.normalize_relative_path(rel_path)
        staging_dir = self.get_staging_dir(task_name)
        abs_path = os.path.abspath(os.path.join(staging_dir, clean_rel))
        try:
            real_staging = os.path.realpath(staging_dir)
            real_target = os.path.realpath(abs_path)
            if os.path.commonpath([real_staging, real_target]) != real_staging:
                return f"Error reading staged file {rel_path}: staging escape blocked"
            with open(abs_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception as e:
            return f"Error reading staged file {rel_path}: {e}"

    def promote_staging_files(
        self, task_name: str, sandbox_read_only: bool = False, clean_staging: bool = True
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """Promote (move) all staged files from .swainiti/<task>/staging into the real workspace repository.

        Enforces sandbox permissions and safety checks, and removes the temporary staging
        directory after promotion so approved files live in the target directory.
        """
        staging_dir = self.get_staging_dir(task_name)
        if not os.path.exists(staging_dir):
            return 0, []

        staged_files: Dict[str, str] = {}
        for rel_path in self.list_staging_files(task_name):
            content = self.read_staging_file(task_name, rel_path)
            if not content.startswith("Error reading staged file"):
                staged_files[rel_path] = content

        written_count, records = self.apply_changes(
            staged_files, sandbox_read_only=sandbox_read_only
        )
        if clean_staging and not sandbox_read_only and self.is_path_safe(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)
        return written_count, records

    def cleanup_tasks(
        self, max_age_days: Optional[float] = None, staging_only: bool = False
    ) -> Tuple[int, List[str]]:
        """Remove old task directories or staging subdirectories under .swainiti/.

        Returns (removed_count, removed_relative_paths).
        """
        if not os.path.exists(self.swainiti_dir):
            return 0, []

        cutoff: Optional[float] = None
        if max_age_days is not None:
            cutoff = time.time() - (max_age_days * 86400.0)

        removed_paths: List[str] = []
        for entry in sorted(os.listdir(self.swainiti_dir)):
            task_dir = os.path.join(self.swainiti_dir, entry)
            if not os.path.isdir(task_dir) or not self.is_path_safe(task_dir):
                continue

            if cutoff is not None:
                try:
                    mtime = os.path.getmtime(task_dir)
                    if mtime >= cutoff:
                        continue
                except OSError:
                    continue

            target_to_remove = os.path.join(task_dir, "staging") if staging_only else task_dir
            if os.path.exists(target_to_remove) and self.is_path_safe(target_to_remove):
                shutil.rmtree(target_to_remove, ignore_errors=True)
                rel_removed = os.path.relpath(target_to_remove, self.repo_path)
                removed_paths.append(rel_removed.replace("\\", "/"))

        return len(removed_paths), removed_paths

    def cleanup_task(
        self, task_name: str, *, staging_only: bool = False
    ) -> Tuple[bool, Optional[str]]:
        """Remove a single task's WIP directory (or staging subdir) under ``.swainiti/``.

        Returns ``(removed, relative_path_or_none)``.
        """
        if not task_name or not os.path.exists(self.swainiti_dir):
            return False, None
        task_dir = self.get_task_dir(task_name)
        target = os.path.join(task_dir, "staging") if staging_only else task_dir
        try:
            real_swainiti = os.path.realpath(self.swainiti_dir)
            real_target = os.path.realpath(target)
            if real_target == real_swainiti:
                return False, None
            if os.path.commonpath([real_swainiti, real_target]) != real_swainiti:
                return False, None
        except Exception:
            return False, None
        if not os.path.exists(target) or not self.is_path_safe(target):
            return False, None
        shutil.rmtree(target, ignore_errors=True)
        rel_removed = os.path.relpath(target, self.repo_path).replace("\\", "/")
        return True, rel_removed

    def record_task_progress(
        self,
        task_id: str,
        stage: str,
        details: Dict[str, Any],
        task_description: str = "",
    ) -> str:
        """Persist structured progress in .swainiti/<task>/ metadata files."""
        safe_task = "".join(c if c.isalnum() else "-" for c in task_id[:30]).strip("-").lower()
        if not safe_task:
            safe_task = "default"
        task_dir = os.path.join(self.swainiti_dir, safe_task)
        os.makedirs(task_dir, exist_ok=True)
        meta_file = os.path.join(task_dir, "task.json")
        progress_md_file = os.path.join(task_dir, "progress.md")

        task_data: Dict[str, Any] = {
            "task_id": task_id,
            "task_description": task_description,
            "stages": {},
            "current_stage": stage,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

        # Check new path or legacy flat path
        legacy_meta = os.path.join(self.swainiti_dir, f"task-{task_id}.json")
        read_meta = (
            meta_file
            if os.path.exists(meta_file)
            else (legacy_meta if os.path.exists(legacy_meta) else None)
        )
        if read_meta:
            try:
                with open(read_meta, "r", encoding="utf-8") as f:
                    existing_data = json.load(f)
                    if isinstance(existing_data, dict):
                        task_data["stages"] = existing_data.get("stages", {})
                        if not task_description:
                            task_data["task_description"] = existing_data.get(
                                "task_description", ""
                            )
            except Exception:
                pass

        task_data["stages"][stage] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **details,
        }
        task_data["current_stage"] = stage
        ctx_payload = details.get("context")
        if isinstance(ctx_payload, dict):
            if isinstance(ctx_payload.get("execution_stats"), dict):
                task_data["execution_stats"] = ctx_payload["execution_stats"]
            if isinstance(ctx_payload.get("model_calls"), list):
                task_data["model_calls"] = ctx_payload["model_calls"]
            if isinstance(ctx_payload.get("attempt_history"), list):
                task_data["attempt_history"] = ctx_payload["attempt_history"]

        # Redact any accidental secrets before persisting task metadata (OWASP LLM02:2026).
        safe_task_data = redact_structure(task_data)

        # Write JSON meta file
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(safe_task_data, f, indent=2)

        # Write human-readable progress markdown
        md_lines = [
            f"# Task Progress: {task_data.get('task_description', task_id)}",
            "",
            f"- **Current Stage:** `{stage}`",
            f"- **Last Updated:** {task_data['updated_at']}",
            "",
            "## Stages Overview",
        ]
        for s_name, s_info in task_data["stages"].items():
            status = s_info.get("status", "COMPLETED")
            md_lines.append(f"- **{s_name.upper()}**: `{status}` ({s_info.get('timestamp')})")
            if "files" in s_info:
                md_lines.append(f"  - Files: {', '.join(s_info['files'])}")
            if "file" in s_info:
                md_lines.append(f"  - Document: `{s_info['file']}`")
            if isinstance(s_info.get("subtasks"), list) and s_info["subtasks"]:
                md_lines.append("  - Sub-Tasks (DAG):")
                for st in s_info["subtasks"]:
                    if isinstance(st, dict):
                        st_id = st.get("id", "?")
                        st_comp = st.get("complexity", "SIMPLE")
                        st_model = st.get("model_name", "unknown")
                        st_status = st.get("status", "completed")
                        st_title = st.get("title", "")
                        md_lines.append(
                            f"    - `{st_id}` (`{st_comp}` -> `{st_model}`): `{st_status}` — {st_title}"
                        )

        exec_stats = task_data.get("execution_stats")
        if isinstance(exec_stats, dict) and (
            exec_stats.get("total_model_calls")
            or exec_stats.get("stage_summary")
            or exec_stats.get("attempt_history")
        ):
            md_lines.extend(self._format_execution_summary_markdown(exec_stats))

        safe_progress_md, _ = redact_secrets("\n".join(md_lines) + "\n")
        with open(progress_md_file, "w", encoding="utf-8") as f:
            f.write(safe_progress_md)

        return meta_file

    @staticmethod
    def _format_stage_summary_table(
        stage_summary: Dict[str, Any],
        *,
        wall_dur: float,
        total_calls: int,
        tot_in: int,
        tot_out: int,
        tot_think: int,
        tot_all: int,
    ) -> List[str]:
        lines = [
            "",
            "### Stage Summary",
            "| Stage | Wall Time | LLM Calls | Attempts | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        total_attempts = 0
        for s_info in stage_summary.values():
            if not isinstance(s_info, dict):
                continue
            label = str(s_info.get("label") or s_info.get("stage") or "unknown")
            s_wall = float(s_info.get("wall_duration_seconds") or 0.0)
            s_calls = int(s_info.get("model_calls") or 0)
            s_att = len(s_info.get("attempts") or [])
            total_attempts += s_att
            s_in = int(s_info.get("input_tokens") or 0)
            s_out = int(s_info.get("output_tokens") or 0)
            s_think = int(s_info.get("thinking_tokens") or 0)
            s_tot = int(s_info.get("total_tokens") or 0)
            lines.append(
                f"| {label} | {s_wall:.2f}s | {s_calls} | {s_att} | {s_in:,} | {s_out:,} | {s_think:,} | {s_tot:,} |"
            )
        lines.append(
            f"| **Grand Total** | **{wall_dur:.2f}s** | **{total_calls}** | **{total_attempts}** | "
            f"**{tot_in:,}** | **{tot_out:,}** | **{tot_think:,}** | **{tot_all:,}** |"
        )
        return lines

    @staticmethod
    def _format_agent_breakdown_table(
        agent_summary: Dict[str, Any],
        *,
        total_runs: int,
        total_calls: int,
        tot_in: int,
        tot_out: int,
        tot_think: int,
        tot_all: int,
        model_dur: float,
    ) -> List[str]:
        lines = [
            "",
            "### Per-Agent Breakdown",
            "| Agent | Runs | LLM Calls | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Duration |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        sum_runs = 0
        for ag_name, ag_info in agent_summary.items():
            if not isinstance(ag_info, dict):
                continue
            ag_llm = int(ag_info.get("llm_calls") or ag_info.get("calls") or 0)
            ag_runs = int(ag_info.get("runs") or ag_llm)
            sum_runs += ag_runs
            lines.append(
                f"| {ag_name} | {ag_runs} | {ag_llm} | "
                f"{int(ag_info.get('input_tokens') or 0):,} | "
                f"{int(ag_info.get('output_tokens') or 0):,} | "
                f"{int(ag_info.get('thinking_tokens') or 0):,} | "
                f"{int(ag_info.get('total_tokens') or 0):,} | "
                f"{float(ag_info.get('duration_seconds') or 0.0):.2f}s |"
            )
        lines.append(
            f"| **Grand Total** | **{total_runs or sum_runs}** | **{total_calls}** | **{tot_in:,}** | **{tot_out:,}** | "
            f"**{tot_think:,}** | **{tot_all:,}** | **{model_dur:.2f}s** |"
        )
        return lines

    @staticmethod
    def _format_attempt_timing_table(attempt_history: List[Any]) -> List[str]:
        lines = [
            "",
            "### Per-Attempt Timing",
            "| Stage | Attempt | Agent | Status | LLM Calls | Duration | Model Time | Tool/Test Time | Tokens |",
            "| :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        att_calls_total = att_tok_total = 0
        att_dur_total = att_model_total = att_tool_total = 0.0
        for att in attempt_history:
            if not isinstance(att, dict):
                continue
            att_agents = att.get("agents")
            agent_col = (
                ", ".join(str(a) for a in att_agents if a)
                if isinstance(att_agents, list) and att_agents
                else "-"
            )
            a_calls = int(att.get("model_calls") or 0)
            a_dur = float(att.get("duration_seconds") or 0.0)
            a_mod = float(att.get("model_duration_seconds") or 0.0)
            a_tool = float(att.get("tool_duration_seconds") or 0.0)
            a_tok = int(att.get("total_tokens") or 0)
            att_calls_total += a_calls
            att_dur_total += a_dur
            att_model_total += a_mod
            att_tool_total += a_tool
            att_tok_total += a_tok
            lines.append(
                f"| {att.get('stage', '')} | {int(att.get('attempt') or 1)} | {agent_col} | "
                f"`{att.get('status', '')}` | {a_calls} | "
                f"{a_dur:.2f}s | {a_mod:.2f}s | {a_tool:.2f}s | {a_tok:,} |"
            )
        lines.append(
            f"| **Grand Total** | - | - | - | **{att_calls_total}** | "
            f"**{att_dur_total:.2f}s** | **{att_model_total:.2f}s** | "
            f"**{att_tool_total:.2f}s** | **{att_tok_total:,}** |"
        )
        return lines

    @classmethod
    def _format_execution_summary_markdown(cls, exec_stats: Dict[str, Any]) -> List[str]:
        """Render concise stage, agent, and attempt token/timing tables for ``progress.md``."""
        total_calls = int(exec_stats.get("total_model_calls") or 0)
        total_runs = int(exec_stats.get("total_agent_runs") or 0)
        wall_dur = float(
            exec_stats.get("total_wall_duration_seconds")
            or exec_stats.get("total_model_duration_seconds")
            or 0.0
        )
        model_dur = float(exec_stats.get("total_model_duration_seconds") or 0.0)
        tot_in = int(exec_stats.get("total_input_tokens") or 0)
        tot_out = int(exec_stats.get("total_output_tokens") or 0)
        tot_think = int(exec_stats.get("total_thinking_tokens") or 0)
        tot_all = int(exec_stats.get("total_tokens") or 0)
        runs_part = f" (`{total_runs}` agent run(s))" if total_runs else ""
        lines: List[str] = [
            "",
            "## Execution Summary",
            f"- **Grand Total:** `{total_calls}` LLM call(s){runs_part} | Wall: `{wall_dur:.2f}s` "
            f"(Model: `{model_dur:.2f}s`) | Tokens: `{tot_all:,}` "
            f"(in=`{tot_in:,}`, out=`{tot_out:,}`, thinking=`{tot_think:,}`)",
        ]

        stage_summary = exec_stats.get("stage_summary")
        if isinstance(stage_summary, dict) and stage_summary:
            lines.extend(
                cls._format_stage_summary_table(
                    stage_summary,
                    wall_dur=wall_dur,
                    total_calls=total_calls,
                    tot_in=tot_in,
                    tot_out=tot_out,
                    tot_think=tot_think,
                    tot_all=tot_all,
                )
            )

        agent_summary = exec_stats.get("agent_summary") or exec_stats.get("tokens_by_agent")
        if isinstance(agent_summary, dict) and agent_summary:
            lines.extend(
                cls._format_agent_breakdown_table(
                    agent_summary,
                    total_runs=total_runs,
                    total_calls=total_calls,
                    tot_in=tot_in,
                    tot_out=tot_out,
                    tot_think=tot_think,
                    tot_all=tot_all,
                    model_dur=model_dur,
                )
            )

        attempt_history = exec_stats.get("attempt_history")
        if isinstance(attempt_history, list) and attempt_history:
            lines.extend(cls._format_attempt_timing_table(attempt_history))

        return lines
