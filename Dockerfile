# syntax=docker/dockerfile:1.7
# Multi-arch container image for Swainiti (linux/amd64 and linux/arm64).
# Maps a host project directory to /workspace and talks to Ollama either in a
# companion container (http://ollama:11434) or on the host
# (http://host.docker.internal:11434), with optional host-tool execution via
# swainiti.host_exec_bridge or Dev Containers.

ARG PYTHON_VERSION=3.12

FROM ghcr.io/astral-sh/uv:0.6.14 AS uv_bin

FROM python:${PYTHON_VERSION}-slim-bookworm AS builder

COPY --from=uv_bin /uv /uvx /usr/local/bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install locked third-party dependencies first for optimal Docker layer caching.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project

# Copy source and install the swainiti package into /app/.venv.
COPY src ./src
RUN uv sync --locked --no-dev


FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime

LABEL org.opencontainers.image.title="Swainiti — Local-First Hybrid AI Coding Assistant" \
      org.opencontainers.image.description="Multi-agent coding assistant with local Ollama (Gemma/Qwen/Phi) and cloud LLM support, host-tool bridge, and QA build/test gates." \
      org.opencontainers.image.url="https://gsswain.com/swainiti-docs/" \
      org.opencontainers.image.documentation="https://gsswain.com/swainiti-docs/" \
      org.opencontainers.image.source="https://github.com/GSSwain/swainiti" \
      org.opencontainers.image.licenses="MIT"

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        tini \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv_bin /uv /uvx /usr/local/bin/

ARG SWAINITI_UID=1000
ARG SWAINITI_GID=1000

RUN groupadd --gid "${SWAINITI_GID}" swainiti \
    && useradd --uid "${SWAINITI_UID}" --gid "${SWAINITI_GID}" --create-home --shell /bin/bash swainiti \
    && mkdir -p /app /workspace /home/swainiti/.swainiti \
    && chown -R swainiti:swainiti /app /workspace /home/swainiti

COPY --from=builder --chown=swainiti:swainiti /app/.venv /app/.venv
COPY --from=builder --chown=swainiti:swainiti /app/src /app/src
COPY --from=builder --chown=swainiti:swainiti /app/pyproject.toml /app/pyproject.toml

ENV PATH="/app/.venv/bin:/usr/local/bin:${PATH}" \
    HOME="/home/swainiti" \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=utf-8 \
    SWAINITI_CONTAINER_WORKSPACE="/workspace" \
    OLLAMA_API_URL="http://ollama:11434"

# Allow git operations on bind-mounted host workspaces regardless of host UID.
RUN git config --system --add safe.directory '*'

USER swainiti
WORKDIR /workspace

ENTRYPOINT ["/usr/bin/tini", "--", "swainiti"]
CMD []
