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

FROM python AS java

COPY --from=docker.io/library/maven:3.9-eclipse-temurin-21 /opt/java/openjdk /opt/java/openjdk
COPY --from=docker.io/library/maven:3.9-eclipse-temurin-21 /usr/share/maven /usr/share/maven
COPY --from=docker.io/library/gradle:9-jdk21 /opt/gradle /opt/gradle
ENV JAVA_HOME=/opt/java/openjdk \
    GRADLE_USER_HOME=/home/bench/.gradle \
    GRADLE_RO_DEP_CACHE=/opt/gradle-packages
# Builds a small project, which stores the packages that the tasks need to build without a network.
# Gradle must own its home folder, so each container creates a new one and only reads the packages.
COPY eval/bench/docker/java/project /tmp/project
RUN ln -s /opt/java/openjdk/bin/java /opt/java/openjdk/bin/javac /usr/local/bin/ \
    && ln -s /usr/share/maven/bin/mvn /usr/local/bin/mvn \
    && ln -s /opt/gradle/bin/gradle /usr/local/bin/gradle \
    && cd /tmp/project \
    && mvn -B -Dmaven.repo.local=/home/bench/.m2/repository clean package \
    && GRADLE_USER_HOME=/tmp/gradle gradle --no-daemon --console=plain clean build \
    && mkdir /opt/gradle-packages \
    && mv /tmp/gradle/caches/modules-2 /opt/gradle-packages/ \
    && find /opt/gradle-packages \( -name '*.lock' -o -name gc.properties \) -delete \
    && cd / \
    && rm -rf /tmp/project /tmp/gradle \
    && chmod -R a+rX /opt/gradle-packages \
    && chmod -R a+rwX /home/bench
# Added last, because the proxy exists only in the agent's container.
COPY eval/bench/docker/java/settings.xml /usr/share/maven/conf/settings.xml
COPY --chmod=644 eval/bench/docker/java/gradle.properties /opt/gradle/gradle.properties
