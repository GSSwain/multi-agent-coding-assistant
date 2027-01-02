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

# Node.js runs TypeScript files directly, so the tasks need no packages and no build step.
FROM python AS typescript

COPY --from=docker.io/library/node:24-bookworm-slim /usr/local/bin/node /usr/local/bin/node
COPY --from=docker.io/library/node:24-bookworm-slim /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/npm
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && node --version \
    && npm --version
ENV NPM_CONFIG_UPDATE_NOTIFIER=false

FROM python AS go

COPY --from=docker.io/library/golang:1.27 /usr/local/go /usr/local/go
ENV GOTOOLCHAIN=local
# Compiles the standard library once, so that each new container doesn't have to.
RUN ln -s ../go/bin/go /usr/local/bin/go \
    && ln -s ../go/bin/gofmt /usr/local/bin/gofmt \
    && go version \
    && go build std \
    && chmod -R a+rwX /home/bench
