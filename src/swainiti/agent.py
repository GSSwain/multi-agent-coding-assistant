"""Standard Google ADK 2 entry point for ``adk web``, ``adk run``, and ``adk eval``.

Launch the local tracing/debugging UI with::

    uv run adk web src

Or run interactively in the terminal with::

    uv run adk run src/swainiti
"""

from swainiti.adk_runner import build_swainiti_app

app = build_swainiti_app(name="swainiti")
root_agent = app.root_agent

__all__ = ["app", "root_agent"]
