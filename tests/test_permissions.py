import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from swainiti import main as swainiti_main
from swainiti.permissions import (
    PERMISSIONS_FILE_ENV,
    grant_workspace_permission,
    has_workspace_permission,
    load_granted_paths,
    revoke_workspace_permission,
)


class TestWorkspacePermissions(unittest.TestCase):
    def test_grant_persist_check_and_revoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            perm_file = root / "permissions.json"
            workspace = root / "project-a"
            workspace.mkdir()

            self.assertFalse(has_workspace_permission(str(workspace), str(perm_file)))

            grant_workspace_permission(str(workspace), str(perm_file))
            self.assertTrue(perm_file.is_file())
            self.assertTrue(has_workspace_permission(str(workspace), str(perm_file)))

            # Idempotent re-grant does not duplicate entries
            grant_workspace_permission(str(workspace), str(perm_file))
            self.assertEqual(len(load_granted_paths(str(perm_file))), 1)

            # Different directory is still not granted
            other = root / "project-b"
            other.mkdir()
            self.assertFalse(has_workspace_permission(str(other), str(perm_file)))

            # Revoke removes permission
            self.assertTrue(revoke_workspace_permission(str(workspace), str(perm_file)))
            self.assertFalse(has_workspace_permission(str(workspace), str(perm_file)))
            self.assertFalse(revoke_workspace_permission(str(workspace), str(perm_file)))

    def test_relative_and_symlink_paths_resolve_to_same_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            perm_file = root / "permissions.json"
            workspace = root / "real-project"
            workspace.mkdir()
            nested = workspace / "sub"
            nested.mkdir()

            grant_workspace_permission(str(workspace), str(perm_file))
            self.assertTrue(has_workspace_permission(str(nested / ".."), str(perm_file)))

            symlink_path = root / "link-project"
            try:
                symlink_path.symlink_to(workspace, target_is_directory=True)
            except (OSError, NotImplementedError):
                # Windows environments without symlink privileges can skip symlink check
                return
            self.assertTrue(has_workspace_permission(str(symlink_path), str(perm_file)))

    def test_corrupt_or_invalid_permissions_file_handled_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            perm_file = root / "permissions.json"
            workspace = root / "proj"
            workspace.mkdir()

            perm_file.write_text("{not valid json", encoding="utf-8")
            self.assertEqual(load_granted_paths(str(perm_file)), [])
            self.assertFalse(has_workspace_permission(str(workspace), str(perm_file)))

            perm_file.write_text(json.dumps({"granted_paths": "not-a-list"}), encoding="utf-8")
            self.assertEqual(load_granted_paths(str(perm_file)), [])

            # Granting recovers cleanly by overwriting with valid JSON
            grant_workspace_permission(str(workspace), str(perm_file))
            self.assertTrue(has_workspace_permission(str(workspace), str(perm_file)))

    def test_ensure_workspace_permission_skips_prompt_after_grant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            perm_file = root / "permissions.json"
            workspace = root / "my-repo"
            workspace.mkdir()

            with mock.patch.dict(os.environ, {PERMISSIONS_FILE_ENV: str(perm_file)}):
                with mock.patch.object(swainiti_main.Prompt, "ask", return_value="y") as ask_mock:
                    self.assertTrue(swainiti_main._ensure_workspace_permission(str(workspace)))
                    ask_mock.assert_called_once()

                # Second invocation in same directory must NOT prompt again
                with mock.patch.object(swainiti_main.Prompt, "ask", return_value="n") as ask_mock_2:
                    self.assertTrue(swainiti_main._ensure_workspace_permission(str(workspace)))
                    ask_mock_2.assert_not_called()

    def test_ensure_workspace_permission_denial_does_not_persist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            perm_file = root / "permissions.json"
            workspace = root / "denied-repo"
            workspace.mkdir()

            with mock.patch.dict(os.environ, {PERMISSIONS_FILE_ENV: str(perm_file)}):
                with mock.patch.object(swainiti_main.Prompt, "ask", return_value="n") as ask_mock:
                    self.assertFalse(swainiti_main._ensure_workspace_permission(str(workspace)))
                    ask_mock.assert_called_once()
                self.assertFalse(has_workspace_permission(str(workspace)))


if __name__ == "__main__":
    unittest.main()
