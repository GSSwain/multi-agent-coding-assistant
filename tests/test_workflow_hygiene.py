"""Unit tests for shift-left GitHub Actions workflow and script hygiene checks (#136)."""

from __future__ import annotations

import importlib.util
import io
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "local" / "scripts" / "check_workflows.py"


def _load_check_workflows_module():
    spec = importlib.util.spec_from_file_location("check_workflows", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_workflows"] = mod
    spec.loader.exec_module(mod)
    return mod


check_workflows = _load_check_workflows_module()


class TestWorkflowHygiene(unittest.TestCase):
    def _write_workflow(self, tmpdir: Path, name: str, content: str) -> Path:
        wf_path = tmpdir / name
        wf_path.write_text(content, encoding="utf-8")
        return wf_path

    def test_valid_workflows_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wf_top = self._write_workflow(
                root,
                "top.yml",
                """
name: Top Permissions
on:
  pull_request:
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
""",
            )
            wf_empty = self._write_workflow(
                root,
                "empty_perms.yml",
                """
name: Empty Permissions
on: push
permissions: {}
jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - run: echo ok
""",
            )
            wf_read_all = self._write_workflow(
                root,
                "read_all.yml",
                """
name: Read All
on: workflow_dispatch
permissions: read-all
jobs:
  check:
    runs-on: ubuntu-latest
    steps:
      - run: echo ok
""",
            )
            wf_job_level = self._write_workflow(
                root,
                "job_level.yml",
                """
name: Job Permissions
on:
  workflow_call:
jobs:
  test:
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - uses: actions/checkout@v7
  report:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      issues: write
    steps:
      - run: echo report
""",
            )

            for wf in (wf_top, wf_empty, wf_read_all, wf_job_level):
                self.assertEqual(check_workflows.check_workflow_file(wf), [])

    def test_invalid_yaml_and_non_mapping_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_yaml = self._write_workflow(root, "broken.yml", "name: [unterminated\n")
            list_root = self._write_workflow(root, "list_root.yml", "- item1\n- item2\n")

            bad_errors = check_workflows.check_workflow_file(bad_yaml)
            self.assertTrue(bad_errors)
            self.assertIn("invalid YAML", bad_errors[0])

            list_errors = check_workflows.check_workflow_file(list_root)
            self.assertTrue(list_errors)
            self.assertIn("YAML mapping", list_errors[0])

    def test_missing_permissions_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_all = self._write_workflow(
                root,
                "missing.yml",
                """
name: Missing Permissions
on: pull_request
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
""",
            )
            partial_jobs = self._write_workflow(
                root,
                "partial.yml",
                """
name: Partial Job Permissions
on: pull_request
jobs:
  first:
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - run: echo ok
  second:
    runs-on: ubuntu-latest
    steps:
      - run: echo missing
""",
            )

            err_all = check_workflows.check_workflow_file(missing_all)
            self.assertEqual(len(err_all), 1)
            self.assertIn("missing explicit 'permissions:'", err_all[0])

            err_partial = check_workflows.check_workflow_file(partial_jobs)
            self.assertEqual(len(err_partial), 1)
            self.assertIn("second", err_partial[0])
            self.assertIn("missing explicit 'permissions:'", err_partial[0])

    def test_write_all_permissions_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            top_write_all = self._write_workflow(
                root,
                "top_write_all.yml",
                """
name: Write All Top
on: push
permissions: write-all
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - run: echo hi
""",
            )
            job_write_all = self._write_workflow(
                root,
                "job_write_all.yml",
                """
name: Write All Job
on: push
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    permissions: write-all
    steps:
      - run: echo hi
""",
            )

            top_errors = check_workflows.check_workflow_file(top_write_all)
            self.assertTrue(top_errors)
            self.assertIn("write-all", top_errors[0])

            job_errors = check_workflows.check_workflow_file(job_write_all)
            self.assertTrue(job_errors)
            self.assertIn("write-all", job_errors[0])

    def test_unsafe_pull_request_target_checkout_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [
                (
                    "prt_mapping.yml",
                    """
name: Unsafe PRT Mapping
on:
  pull_request_target:
    types: [opened]
permissions:
  contents: read
jobs:
  unsafe:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout PR head
        uses: actions/checkout@v4
        with:
          ref: ${{ github.event.pull_request.head.sha }}
""",
                ),
                (
                    "prt_list.yml",
                    """
name: Unsafe PRT List
on: [push, pull_request_target]
permissions:
  contents: read
jobs:
  unsafe:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          repository: ${{ github.event.pull_request.head.repo.full_name }}
          ref: ${{ github.event.pull_request.head.ref }}
""",
                ),
                (
                    "prt_str_git_run.yml",
                    """
name: Unsafe PRT Run
on: pull_request_target
permissions:
  contents: read
jobs:
  unsafe:
    runs-on: ubuntu-latest
    steps:
      - name: Fetch PR ref
        run: git fetch origin ${{ github.event.pull_request.head.sha }}
""",
                ),
            ]

            for filename, content in cases:
                wf = self._write_workflow(root, filename, content)
                errors = check_workflows.check_workflow_file(wf)
                self.assertTrue(errors, f"Expected error for {filename}")
                self.assertIn("pull_request_target", errors[0])

    def test_safe_pull_request_target_without_untrusted_checkout_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            safe_prt = self._write_workflow(
                root,
                "safe_prt.yml",
                """
name: Safe PRT Labeler
on:
  pull_request_target:
    types: [opened]
permissions:
  pull-requests: write
jobs:
  label:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - name: Label PR
        run: echo "labeling without checking out PR head"
""",
            )
            self.assertEqual(check_workflows.check_workflow_file(safe_prt), [])

    def test_ollama_version_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            version_file = root / "ollama-version"

            # Missing file fails
            missing_errors = check_workflows.check_ollama_version(version_file)
            self.assertTrue(missing_errors)
            self.assertIn("not found", missing_errors[0])

            # Valid semver passes
            version_file.write_text("0.40.22\n", encoding="utf-8")
            self.assertEqual(check_workflows.check_ollama_version(version_file), [])

            # Invalid formats fail
            for bad in ("", "v0.40.22", "0.40", "latest", "0.40.22-rc1"):
                version_file.write_text(f"{bad}\n", encoding="utf-8")
                errors = check_workflows.check_ollama_version(version_file)
                self.assertTrue(errors, f"Expected error for ollama-version={bad!r}")
                self.assertIn("invalid Ollama version", errors[0])

    @unittest.skipIf(os.name == "nt", "POSIX-only bash -n syntax check")
    def test_shell_scripts_validation_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts_dir = Path(tmp)
            good_sh = scripts_dir / "good.sh"
            good_sh.write_text("#!/usr/bin/env bash\necho 'hello'\n", encoding="utf-8")
            self.assertEqual(check_workflows.check_shell_scripts(scripts_dir), [])

            bad_sh = scripts_dir / "broken.sh"
            bad_sh.write_text(
                "#!/usr/bin/env bash\nif [ true; then\n  echo 'missing fi'\n", encoding="utf-8"
            )
            errors = check_workflows.check_shell_scripts(scripts_dir)
            self.assertEqual(len(errors), 1)
            self.assertIn("broken.sh", errors[0])
            self.assertIn("bash syntax check failed", errors[0])

    def test_shell_scripts_skipped_on_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            scripts_dir = Path(tmp)
            (scripts_dir / "broken.sh").write_text("if [ true; then\n", encoding="utf-8")
            with mock.patch.object(check_workflows.os, "name", "nt"):
                self.assertEqual(check_workflows.check_shell_scripts(scripts_dir), [])

    def test_cli_main_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wf_dir = root / ".github" / "workflows"
            wf_dir.mkdir(parents=True)
            (root / ".github" / "ollama-version").write_text("0.40.22\n", encoding="utf-8")
            (wf_dir / "ci.yml").write_text(
                "name: CI\non: push\npermissions:\n  contents: read\njobs:\n  t:\n    runs-on: ubuntu-latest\n    steps:\n      - run: echo ok\n",
                encoding="utf-8",
            )

            out = io.StringIO()
            err = io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = check_workflows.main(["--repo-root", str(root)])
            self.assertEqual(rc, 0)
            self.assertIn("passed", out.getvalue())

            # Introduce invalid version and ensure exit code 1
            (root / ".github" / "ollama-version").write_text("bad\n", encoding="utf-8")
            out2 = io.StringIO()
            err2 = io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                rc2 = check_workflows.main(["--repo-root", str(root)])
            self.assertEqual(rc2, 1)
            self.assertIn("invalid Ollama version", err2.getvalue())

    def test_unofficial_third_party_and_docker_actions_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            unofficial = self._write_workflow(
                root,
                "unofficial.yml",
                """
name: Unofficial Action
on: workflow_dispatch
permissions:
  contents: write
  pull-requests: write
jobs:
  pr:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - name: Open PR
        uses: peter-evans/create-pull-request@v7
""",
            )
            docker_action = self._write_workflow(
                root,
                "docker_action.yml",
                """
name: Docker Action
on: workflow_dispatch
permissions:
  contents: read
jobs:
  run_docker:
    runs-on: ubuntu-latest
    steps:
      - uses: docker://alpine:3.20
""",
            )
            unofficial_job = self._write_workflow(
                root,
                "unofficial_job.yml",
                """
name: Unofficial Reusable Workflow
on: workflow_dispatch
permissions:
  contents: read
jobs:
  call_ext:
    uses: some-org/repo/.github/workflows/ci.yml@main
""",
            )

            err_unofficial = check_workflows.check_workflow_file(unofficial)
            self.assertEqual(len(err_unofficial), 1)
            self.assertIn("peter-evans/create-pull-request@v7", err_unofficial[0])
            self.assertIn("unofficial third-party action", err_unofficial[0])

            err_docker = check_workflows.check_workflow_file(docker_action)
            self.assertEqual(len(err_docker), 1)
            self.assertIn("docker://alpine:3.20", err_docker[0])

            err_job = check_workflows.check_workflow_file(unofficial_job)
            self.assertEqual(len(err_job), 1)
            self.assertIn("some-org/repo", err_job[0])

    def test_official_actions_and_local_reusable_workflows_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            official = self._write_workflow(
                root,
                "official.yml",
                """
name: Official Actions
on: workflow_dispatch
permissions:
  contents: read
jobs:
  reuse:
    uses: ./.github/workflows/reusable-test.yml
  steps_job:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: github/codeql-action/init@v3
      - uses: astral-sh/setup-uv@v10.4.2
      - uses: pypa/gh-action-pypi-publish@release/v1
""",
            )
            self.assertEqual(check_workflows.check_workflow_file(official), [])

    @unittest.skipIf(os.name == "nt", "POSIX-only create_or_update_pr.sh test")
    def test_create_or_update_pr_script_posix(self):
        pr_script = REPO_ROOT / "local" / "scripts" / "create_or_update_pr.sh"
        self.assertTrue(pr_script.is_file(), f"Missing {pr_script}")
        self.assertTrue(
            bool(pr_script.stat().st_mode & stat.S_IXUSR),
            f"{pr_script} must be executable",
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bare_remote = tmp_path / "remote.git"
            work_repo = tmp_path / "work"
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            gh_log = tmp_path / "gh.log"
            existing_pr_file = tmp_path / "existing_pr.txt"
            gh_output = tmp_path / "github_output.txt"

            stub_gh = fake_bin / "gh"
            stub_gh.write_text(
                f"""#!/usr/bin/env bash
set -euo pipefail
echo "$*" >> "{gh_log}"
if [ "$1" = "pr" ] && [ "$2" = "list" ]; then
  if [ -f "{existing_pr_file}" ]; then
    cat "{existing_pr_file}"
  fi
  exit 0
fi
if [ "$1" = "pr" ] && [ "$2" = "create" ]; then
  echo "https://github.com/example/repo/pull/42"
  exit 0
fi
if [ "$1" = "pr" ] && [ "$2" = "edit" ]; then
  exit 0
fi
if [ "$1" = "pr" ] && [ "$2" = "view" ]; then
  echo "42"
  exit 0
fi
exit 1
""",
                encoding="utf-8",
            )
            stub_gh.chmod(0o755)

            subprocess.run(["git", "init", "--bare", str(bare_remote)], check=True)
            subprocess.run(["git", "init", "-b", "main", str(work_repo)], check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=work_repo, check=True)
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"], cwd=work_repo, check=True
            )
            subprocess.run(
                ["git", "remote", "add", "origin", str(bare_remote)], cwd=work_repo, check=True
            )
            (work_repo / "version.txt").write_text("1.0.0\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=work_repo, check=True)
            subprocess.run(["git", "commit", "-m", "init"], cwd=work_repo, check=True)
            subprocess.run(["git", "push", "-u", "origin", "main"], cwd=work_repo, check=True)

            base_env = os.environ.copy()
            base_env.update(
                {
                    "PATH": f"{fake_bin}:{base_env.get('PATH', '')}",
                    "PR_BASE": "main",
                    "PR_BRANCH": "automation/ollama-version-1.0.1",
                    "PR_TITLE": "Bump pinned Ollama version to 1.0.1",
                    "PR_BODY": "Release 1.0.1",
                    "GITHUB_OUTPUT": str(gh_output),
                }
            )

            # 1. Clean working tree -> no-op, empty outputs
            gh_output.write_text("", encoding="utf-8")
            proc_clean = subprocess.run(
                [str(pr_script)], cwd=work_repo, env=base_env, capture_output=True, text=True
            )
            self.assertEqual(proc_clean.returncode, 0, proc_clean.stderr)
            self.assertIn("pull-request-number=\n", gh_output.read_text(encoding="utf-8"))
            self.assertIn("pull-request-branch=\n", gh_output.read_text(encoding="utf-8"))
            self.assertFalse(gh_log.exists())

            # 2. Modified file, no existing PR -> commits, pushes, calls `gh pr create`
            (work_repo / "version.txt").write_text("1.0.1\n", encoding="utf-8")
            gh_output.write_text("", encoding="utf-8")
            proc_create = subprocess.run(
                [str(pr_script)], cwd=work_repo, env=base_env, capture_output=True, text=True
            )
            self.assertEqual(proc_create.returncode, 0, proc_create.stderr)
            self.assertIn("pr create", gh_log.read_text(encoding="utf-8"))
            out_create = gh_output.read_text(encoding="utf-8")
            self.assertIn("pull-request-number=42\n", out_create)
            self.assertIn("pull-request-branch=automation/ollama-version-1.0.1\n", out_create)

            # 3. Modified file, existing open PR -> updates branch, calls `gh pr edit` (not create)
            gh_log.write_text("", encoding="utf-8")
            gh_output.write_text("", encoding="utf-8")
            existing_pr_file.write_text("99\n", encoding="utf-8")
            (work_repo / "version.txt").write_text("1.0.2\n", encoding="utf-8")
            proc_edit = subprocess.run(
                [str(pr_script)], cwd=work_repo, env=base_env, capture_output=True, text=True
            )
            self.assertEqual(proc_edit.returncode, 0, proc_edit.stderr)
            edit_calls = gh_log.read_text(encoding="utf-8")
            self.assertIn("pr edit 99", edit_calls)
            self.assertNotIn("pr create", edit_calls)
            out_edit = gh_output.read_text(encoding="utf-8")
            self.assertIn("pull-request-number=99\n", out_edit)
            self.assertIn("pull-request-branch=automation/ollama-version-1.0.1\n", out_edit)

    def test_real_repository_workflows_pass(self):
        errors = check_workflows.run_checks(REPO_ROOT)
        self.assertEqual(errors, [], f"Repository workflow hygiene failures:\n{errors}")


if __name__ == "__main__":
    unittest.main()
