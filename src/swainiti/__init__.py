"""Swainiti (Multi-Agent Coding Assistant) package with Google ADK 2 workflow entry point."""

from . import agent
from .version import PACKAGE_NAME, format_version_string, get_swainiti_version

__version__ = get_swainiti_version()
__all__ = ["PACKAGE_NAME", "__version__", "agent", "format_version_string", "get_swainiti_version"]
