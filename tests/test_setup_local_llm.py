"""Unit & script tests for OS-service Ollama env persistence in setup_local_llm.{sh,ps1} (#180)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP_SH = REPO_ROOT / "local" / "scripts" / "setup_local_llm.sh"
SETUP_PS1 = REPO_ROOT / "local" / "scripts" / "setup_local_llm.ps1"


def _write_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _run_setup_sh_with_mocks(
    *,
    os_name: str,
    ollama_running: bool,
    extra_bins: Dict[str, str],
    extra_env: Dict[str, str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Execute ``local/scripts/setup_local_llm.sh`` with isolated stub executables."""
    tmpdir = Path(tempfile.mkdtemp(prefix="swainiti-setup-test-"))
    bin_dir = tmpdir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    log_dir = tmpdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = tmpdir / "local_model.env"

    # Stub uname so tests can exercise both Darwin and Linux code paths deterministically.
    _write_exec(
        bin_dir / "uname",
        f"#!/usr/bin/env bash\necho '{os_name}'\n",
    )
    # Stub ollama CLI (--version and pull succeed; serve creates ready marker).
    ready_file = tmpdir / "ollama_ready"
    if ollama_running:
        ready_file.write_text("ready\n", encoding="utf-8")
    _write_exec(
        bin_dir / "ollama",
        f"""#!/usr/bin/env bash
echo "ollama $*" >> "{log_dir / "ollama.log"}"
case "$1" in
  --version)
    echo "ollama version is 0.40.22"
    exit 0
    ;;
  serve)
    echo ready > "{ready_file}"
    exit 0
    ;;
  pull)
    exit 0
    ;;
esac
exit 0
""",
    )
    # Stub curl to report Ollama readiness based on ready_file.
    _write_exec(
        bin_dir / "curl",
        f"""#!/usr/bin/env bash
if [ -f "{ready_file}" ]; then
  echo '{{"models":[]}}'
  exit 0
fi
exit 7
""",
    )

    for name, body in extra_bins.items():
        _write_exec(bin_dir / name, body)

    # Keep only standard POSIX utilities after bin_dir so host launchctl/systemctl/brew
    # do not leak unexpectedly into Linux/macOS cross-path tests unless stubbed.
    safe_sys_dir = tmpdir / "sysbin"
    safe_sys_dir.mkdir(parents=True, exist_ok=True)
    for util in (
        "bash",
        "sh",
        "tr",
        "sed",
        "grep",
        "awk",
        "head",
        "dirname",
        "mkdir",
        "cat",
        "sleep",
    ):
        found = shutil.which(util)
        if found:
            target = safe_sys_dir / util
            if not target.exists():
                target.symlink_to(found)

    env = {
        "HOME": str(tmpdir / "home"),
        "TMPDIR": str(tmpdir),
        "PATH": f"{bin_dir}:{safe_sys_dir}",
        "SWAINITI_LOCAL_MODEL_CONFIG": str(cfg_path),
    }
    if extra_env:
        env.update(extra_env)

    proc = subprocess.run(
        ["bash", str(SETUP_SH), "--model", "gemma4:e4b-it-q4_K_M"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc, tmpdir


@unittest.skipIf(os.name == "nt", "POSIX bash execution tests for setup_local_llm.sh")
class TestSetupLocalLlmShellOsServiceEnv(unittest.TestCase):
    def test_macos_persists_launchctl_env_and_warns_when_running_daemon_mismatches(self):
        with tempfile.TemporaryDirectory() as state_dir:
            launchctl_log = Path(state_dir) / "launchctl.log"
            launchctl_stub = f"""#!/usr/bin/env bash
echo "$*" >> "{launchctl_log}"
if [ "$1" = "getenv" ]; then
  exit 0
fi
if [ "$1" = "setenv" ]; then
  exit 0
fi
exit 0
"""
            ps_stub = """#!/usr/bin/env bash
echo "ollama serve PATH=/usr/bin HOME=/Users/tester"
"""
            proc, tmpdir = _run_setup_sh_with_mocks(
                os_name="Darwin",
                ollama_running=True,
                extra_bins={"launchctl": launchctl_stub, "ps": ps_stub},
            )
            try:
                self.assertEqual(
                    proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}"
                )
                calls = launchctl_log.read_text(encoding="utf-8")
                self.assertIn("setenv OLLAMA_FLASH_ATTENTION 1", calls)
                self.assertIn("setenv OLLAMA_KV_CACHE_TYPE q8_0", calls)
                self.assertIn("Persisted macOS launchd Ollama tuning", proc.stdout)
                self.assertIn("Warning: Ollama is already running", proc.stderr)
                self.assertIn("Ollama.app", proc.stderr)
                self.assertIn("brew services restart ollama", proc.stderr)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

    def test_macos_no_restart_warning_when_running_daemon_already_matches(self):
        with tempfile.TemporaryDirectory() as state_dir:
            launchctl_log = Path(state_dir) / "launchctl.log"
            launchctl_stub = f"""#!/usr/bin/env bash
echo "$*" >> "{launchctl_log}"
if [ "$1" = "getenv" ] && [ "$2" = "OLLAMA_FLASH_ATTENTION" ]; then
  echo "1"
  exit 0
fi
if [ "$1" = "getenv" ] && [ "$2" = "OLLAMA_KV_CACHE_TYPE" ]; then
  echo "q8_0"
  exit 0
fi
exit 0
"""
            ps_stub = """#!/usr/bin/env bash
echo "ollama serve PATH=/usr/bin HOME=/Users/tester OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0"
"""
            proc, tmpdir = _run_setup_sh_with_mocks(
                os_name="Darwin",
                ollama_running=True,
                extra_bins={"launchctl": launchctl_stub, "ps": ps_stub},
            )
            try:
                self.assertEqual(
                    proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}"
                )
                self.assertNotIn("Warning: Ollama is already running", proc.stderr)
                self.assertIn("already matches configured tuning", proc.stdout)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

    def test_macos_warns_when_launchctl_matches_but_running_daemon_process_env_is_stale(self):
        with tempfile.TemporaryDirectory() as state_dir:
            launchctl_log = Path(state_dir) / "launchctl.log"
            launchctl_stub = f"""#!/usr/bin/env bash
echo "$*" >> "{launchctl_log}"
if [ "$1" = "getenv" ] && [ "$2" = "OLLAMA_FLASH_ATTENTION" ]; then
  echo "1"
  exit 0
fi
if [ "$1" = "getenv" ] && [ "$2" = "OLLAMA_KV_CACHE_TYPE" ]; then
  echo "q8_0"
  exit 0
fi
exit 0
"""
            ps_stub = """#!/usr/bin/env bash
echo "ollama serve PATH=/usr/bin HOME=/Users/tester"
"""
            proc, tmpdir = _run_setup_sh_with_mocks(
                os_name="Darwin",
                ollama_running=True,
                extra_bins={"launchctl": launchctl_stub, "ps": ps_stub},
            )
            try:
                self.assertEqual(
                    proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}"
                )
                self.assertIn("Warning: Ollama is already running", proc.stderr)
                self.assertIn("Ollama.app", proc.stderr)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

    def test_macos_persists_launchctl_before_starting_stopped_daemon(self):
        with tempfile.TemporaryDirectory() as state_dir:
            order_log = Path(state_dir) / "order.log"
            launchctl_stub = f"""#!/usr/bin/env bash
echo "launchctl $*" >> "{order_log}"
exit 0
"""
            proc, tmpdir = _run_setup_sh_with_mocks(
                os_name="Darwin",
                ollama_running=False,
                extra_bins={"launchctl": launchctl_stub},
            )
            try:
                self.assertEqual(
                    proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}"
                )
                logged = order_log.read_text(encoding="utf-8")
                self.assertIn("launchctl setenv OLLAMA_FLASH_ATTENTION 1", logged)
                self.assertIn("launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0", logged)
                self.assertNotIn("Warning: Ollama is already running", proc.stderr)
            finally:
                shutil.rmtree(tmpdir, ignore_errors=True)

    def test_linux_systemd_missing_env_prints_override_conf_and_restart_guidance(self):
        systemctl_stub = """#!/usr/bin/env bash
if [ "$1" = "cat" ] && [ "$2" = "ollama.service" ]; then
  cat <<'UNIT'
# /etc/systemd/system/ollama.service
[Unit]
Description=Ollama Service

[Service]
ExecStart=/usr/local/bin/ollama serve
UNIT
  exit 0
fi
exit 1
"""
        proc, tmpdir = _run_setup_sh_with_mocks(
            os_name="Linux",
            ollama_running=True,
            extra_bins={"systemctl": systemctl_stub},
        )
        try:
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("ollama.service does not configure", proc.stderr)
            self.assertIn("sudo systemctl edit ollama", proc.stderr)
            self.assertIn("/etc/systemd/system/ollama.service.d/override.conf", proc.stderr)
            self.assertIn('Environment="OLLAMA_FLASH_ATTENTION=1"', proc.stderr)
            self.assertIn('Environment="OLLAMA_KV_CACHE_TYPE=q8_0"', proc.stderr)
            self.assertIn(
                "sudo systemctl daemon-reload && sudo systemctl restart ollama", proc.stderr
            )
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_linux_systemd_matching_env_does_not_warn(self):
        systemctl_stub = """#!/usr/bin/env bash
if [ "$1" = "cat" ] && [ "$2" = "ollama.service" ]; then
  cat <<'UNIT'
# /etc/systemd/system/ollama.service
[Service]
ExecStart=/usr/local/bin/ollama serve
# /etc/systemd/system/ollama.service.d/override.conf
[Service]
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
UNIT
  exit 0
fi
exit 1
"""
        proc, tmpdir = _run_setup_sh_with_mocks(
            os_name="Linux",
            ollama_running=True,
            extra_bins={"systemctl": systemctl_stub},
        )
        try:
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertNotIn("ollama.service does not configure", proc.stderr)
            self.assertIn("already configures matching Ollama tuning", proc.stdout)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_linux_systemd_unquoted_environment_lines_match_without_warning(self):
        systemctl_stub = """#!/usr/bin/env bash
if [ "$1" = "cat" ] && [ "$2" = "ollama.service" ]; then
  cat <<'UNIT'
[Service]
ExecStart=/usr/local/bin/ollama serve
Environment=OLLAMA_FLASH_ATTENTION=1
Environment=OLLAMA_KV_CACHE_TYPE=q8_0
UNIT
  exit 0
fi
exit 1
"""
        proc, tmpdir = _run_setup_sh_with_mocks(
            os_name="Linux",
            ollama_running=True,
            extra_bins={"systemctl": systemctl_stub},
        )
        try:
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertNotIn("ollama.service does not configure", proc.stderr)
            self.assertIn("already configures matching Ollama tuning", proc.stdout)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_linux_systemd_commented_environment_lines_still_warn(self):
        systemctl_stub = """#!/usr/bin/env bash
if [ "$1" = "cat" ] && [ "$2" = "ollama.service" ]; then
  cat <<'UNIT'
[Service]
ExecStart=/usr/local/bin/ollama serve
# Environment="OLLAMA_FLASH_ATTENTION=1"
; Environment=OLLAMA_KV_CACHE_TYPE=q8_0
UNIT
  exit 0
fi
exit 1
"""
        proc, tmpdir = _run_setup_sh_with_mocks(
            os_name="Linux",
            ollama_running=True,
            extra_bins={"systemctl": systemctl_stub},
        )
        try:
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("ollama.service does not configure", proc.stderr)
            self.assertIn("sudo systemctl edit ollama", proc.stderr)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    def test_linux_non_systemd_running_daemon_warns_without_killing(self):
        proc, tmpdir = _run_setup_sh_with_mocks(
            os_name="Linux",
            ollama_running=True,
            extra_bins={},
            extra_env={"SWAINITI_SKIP_HOST_SYSTEMD_SCAN": "1"},
        )
        try:
            self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
            self.assertIn("Warning: Ollama is already running", proc.stderr)
            self.assertIn("override.conf", proc.stderr)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)


class TestSetupLocalLlmPowerShellAndSafetyContracts(unittest.TestCase):
    def test_powershell_persists_user_env_and_warns_on_running_daemon_mismatch(self):
        text = SETUP_PS1.read_text(encoding="utf-8")

        # Reads prior Windows User env vars before persisting new values
        self.assertIn(
            '[Environment]::GetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "User")',
            text,
        )
        self.assertIn(
            '[Environment]::GetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "User")',
            text,
        )
        self.assertIn(
            '[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", $SelectedFlashAttention, "User")',
            text,
        )
        self.assertIn(
            '[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", $SelectedKvCacheType, "User")',
            text,
        )

        # Emits restart warning when Ollama is already running and User env changed
        self.assertIn("$UserOllamaEnvChanged", text)
        self.assertIn("Restart the Ollama tray app", text)

        # Never force-kills an active Ollama daemon
        self.assertNotIn("Stop-Process", text)
        self.assertNotIn("taskkill", text.lower())

        # On hosts with PowerShell available (e.g. Windows CI), validate PS1 AST syntax cleanly
        ps_bin = shutil.which("pwsh") or shutil.which("powershell")
        if ps_bin:
            proc = subprocess.run(
                [
                    ps_bin,
                    "-NoProfile",
                    "-Command",
                    (
                        "$errs = $null; "
                        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{SETUP_PS1}', [ref]$null, [ref]$errs); "
                        "if ($errs -and $errs.Count -gt 0) { $errs | ForEach-Object { [Console]::Error.WriteLine($_.Message) }; exit 1 }"
                    ),
                ],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_shell_script_never_force_kills_running_ollama_daemon(self):
        text = SETUP_SH.read_text(encoding="utf-8")
        self.assertNotIn("pkill", text)
        self.assertNotIn("killall", text)
        self.assertNotIn("kill -9", text)
        self.assertIn("launchctl setenv OLLAMA_FLASH_ATTENTION", text)
        self.assertIn("launchctl setenv OLLAMA_KV_CACHE_TYPE", text)
        self.assertIn("/etc/systemd/system/ollama.service.d/override.conf", text)


if __name__ == "__main__":
    unittest.main()
