"""Python language & testing skill module."""

from maca.tech_skills.base import TechSkill

PYTHON_SKILL = TechSkill(
    skill_id="python",
    display_name="Python",
    languages=("python", "py"),
    frameworks=("fastapi", "django", "flask", "litestar", "starlette"),
    build_tools=("uv", "pip", "poetry", "hatch", "pdm", "pytest", "unittest"),
    file_extensions=(".py",),
    marker_files=("pyproject.toml", "setup.py", "setup.cfg", "requirements.txt", ".python-version"),
    task_keywords=("python", "fastapi", "django", "flask", "pyproject.toml", "pytest"),
    role_instructions={
        "planner": (
            "- Include `pyproject.toml`, `.python-version`, package layout (`src/<pkg>/` or flat module), "
            "and dedicated test files under `tests/`."
        ),
        "spec": (
            "- Specify `pyproject.toml`, clean module paths (`src/<pkg>/` with `__init__.py` inside "
            "`src/<pkg>/` only — NEVER a root-level `__init__.py`), injectable dependencies (e.g., "
            "`clock=time.monotonic`), and persistent connection handling for `:memory:` SQLite databases."
        ),
        "coder": (
            "- For `src/<pkg>/` layouts, place `__init__.py` inside `src/<pkg>/` ONLY — NEVER create "
            "a root-level `__init__.py` at the repository root (it breaks `pytest` discovery).\n"
            "- NEVER list Python standard library modules (e.g., `sqlite3`, `unittest`, `asyncio`, "
            "`json`, `pathlib`, `dataclasses`, `typing`) inside `pyproject.toml` `dependencies` — only "
            "third-party PyPI packages belong there.\n"
            "- Keep `:memory:` SQLite connections persistent across calls on the same manager instance, "
            "and avoid bare `except:` blocks."
        ),
        "verifier": (
            "- Verify `pyproject.toml` (for packaged projects), package modules, and planned unit tests "
            "are present without a stray root-level `__init__.py` in `src/` layouts."
        ),
        "qa_test_plan": (
            "- Prefer stdlib `unittest` (`unittest.TestCase` and `unittest.IsolatedAsyncioTestCase` for "
            "async code, `Test command: `python -m unittest discover -s tests -v`` or `-s . -v`) unless "
            "`pytest` and required plugins are confirmed installed in `[Available Local Test Environment]`.\n"
            "- Require injectable clocks/storage and persistent `:memory:` SQLite handling for deterministic tests."
        ),
        "qa_test_gen": (
            "- Only import Python test libraries/plugins confirmed installed in `[Available Local Test Environment]`; "
            "use `unittest.IsolatedAsyncioTestCase` or `asyncio.run(...)` when `pytest-asyncio` is absent.\n"
            "- For `src/<pkg>/` layouts, `src/` is automatically on `PYTHONPATH` — import via `<pkg>.<module>` "
            "(NEVER `src.<pkg>.<module>`).\n"
            "- Use `tempfile.TemporaryDirectory()` and close SQLite connections cleanly so tests stay isolated."
        ),
        "qa_diagnose": (
            "- Distinguish source bugs (`:memory:` SQLite dropping tables between calls, stale pre-UPDATE return values, "
            "stdlib modules like `sqlite3` mistakenly listed in `pyproject.toml` `dependencies`) "
            "from test bugs (`from src.<pkg>` import errors, overly tight float tolerances on wall-clock refill, "
            "or un-installed pytest plugins)."
        ),
        "reviewer": (
            "- Verify `pyproject.toml` (when packaged), clean type hints, no bare `except:` blocks, "
            "and no root-level `__init__.py` conflicting with `src/<pkg>/` layouts."
        ),
    },
)
