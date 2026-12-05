import ast
import pathlib
import unittest


class TestAdkWorkflowArchitecturalBoundaries(unittest.TestCase):
    def test_no_legacy_jsonrpc_or_nudge_imports(self):
        """Ensure superseded JSON-RPC IPC and NudgeLoopRunner modules are fully removed."""
        src_root = pathlib.Path("src/maca")
        self.assertFalse((src_root / "jsonrpc").exists())
        self.assertFalse((src_root / "a2a_call_helper.py").exists())
        self.assertFalse((src_root / "stages" / "nudge.py").exists())

        for py_file in src_root.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module.startswith("maca.jsonrpc")
                        or node.module == "maca.a2a_call_helper"
                        or node.module == "maca.stages.nudge",
                        f"{py_file} still imports removed module {node.module}",
                    )

    def test_sub_agents_do_not_invoke_adk_workflow_directly(self):
        """Ensure sub-agents under src/maca/agents/ remain self-contained."""
        agents_root = pathlib.Path("src/maca/agents")
        for py_file in agents_root.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module in ("maca.adk_workflow", "maca.adk_runner", "maca.pipeline"),
                        f"{py_file} should not import orchestration module {node.module}",
                    )


if __name__ == "__main__":
    unittest.main()
