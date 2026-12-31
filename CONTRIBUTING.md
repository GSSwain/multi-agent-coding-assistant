# Contributing to Swainiti

## Prerequisites
- **[`uv`](https://docs.astral.sh/uv/getting-started/installation/)** (`curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS/Linux; `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows)
- **Python 3.11+** (`uv python install 3.11`) and **Git**

## Setup
```sh
uv sync --locked
uv run pre-commit install
```
*(After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`.)*

## Pull Request Expectations
- Keep changes small, focused, and covered by tests.
- Sync `README.md` and `docs/architecture.md` in the same PR whenever architecture, agents, stages, CLI flags, config, or file outputs change.
- Verify the full validation suite passes before submitting (identical on Linux, macOS, and Windows via `poethepoet` in `pyproject.toml`):
  - **Full CI-parity build:** `uv run poe build` (or `./local/scripts/build.sh` / `.\local\scripts\build.ps1`)
  - **Fast loop (no E2E):** `uv run poe check` (helpers: `uv run poe format`, `uv run poe ui`, `uv run poe clean`, `uv run poe --help`)
  - **Individual tasks:** `uv run poe lint`, `format-check`, `typecheck`, `audit`, `test`, `eval`, `e2e`

## Draft GitHub Releases & Changelog
- Update the `[Unreleased]` section of [`CHANGELOG.md`](CHANGELOG.md) (Keep a Changelog 1.1.0 + SemVer) when shipping user-facing features, fixes, or security changes.
- Packaging and release artifacts (`.whl`, `.tar.gz`, and `SHA256SUMS.txt`) are built and verified automatically by [`.github/workflows/release.yml`](.github/workflows/release.yml):
  - Trigger manually via **Actions → Draft GitHub Release (Wheel & Sdist) → Run workflow** with a SemVer tag (e.g., `v1.0.0-rc1`), or push a matching `v*` tag.
  - The workflow runs `uv run --no-sync poe check`, builds distributions via `uv build`, smoke-tests installing the built wheel in a clean isolated virtualenv, generates `SHA256SUMS.txt`, and creates/updates an editable, deletable **draft** GitHub Release.
  - It never publishes packages to PyPI; maintainers review the draft release and attached checksums on GitHub before publishing or deleting it.
