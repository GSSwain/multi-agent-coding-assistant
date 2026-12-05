"""Standard Google ADK 2 entry point for ``adk web``, ``adk run``, and ``adk eval``.

Launch the local tracing/debugging UI with::

    uv run adk web src

Or run interactively in the terminal with::

    uv run adk run src/maca
"""

from maca.adk_runner import build_maca_app

app = build_maca_app(name="maca")
root_agent = app.root_agent

__all__ = ["app", "root_agent"]
