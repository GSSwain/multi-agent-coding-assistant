# Images for the real-task benchmark, one build target per language.
# Only the files named here are copied in: never benchmark tasks, hidden tests or solutions.
FROM python:3.12-slim-bookworm AS python

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /usr/local/bin/uv
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/swainiti
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project --python /usr/local/bin/python3 --no-cache
COPY src ./src
COPY local/scripts/run_benchmark.py local/scripts/bench_container.py ./local/scripts/
COPY eval/bench/docker/net.py eval/bench/docker/probe.py ./bench/

# Containers run as the current user's id, which has no account in the image.
RUN mkdir -p /home/bench /run/bench /workspace /status \
    && chmod 1777 /home/bench /run/bench /workspace /status \
    && git config --system --add safe.directory '*'
ENV HOME=/home/bench \
    USER=bench \
    PATH=/opt/swainiti/.venv/bin:/usr/local/bin:/usr/bin:/bin \
    PYTHONPATH=/opt/swainiti/src \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /workspace
