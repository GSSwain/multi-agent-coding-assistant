# Releasing & Packaging Verification Guide

Swainiti uses a **3-stage safe release ladder** to validate packaging, wheel installation, release artifacts, and OIDC Trusted Publishing end-to-end **without ever touching production PyPI (`pypi.org`)** prior to final `v1.0.0` sign-off.

> [!IMPORTANT]
> **Production `pypi.org` publishing is intentionally deferred** until final `v1.0.0` release sign-off. No workflow in this repository publishes to `upload.pypi.org` or production `pypi.org`.

---

## The 3-Stage Safe Release Ladder

| Stage | Target | Reversibility | Entry Point |
| :--- | :--- | :--- | :--- |
| **1. Local Wheel Verification** | Local isolated venv | 100% local & ephemeral | `uv run poe wheel-test` |
| **2. Draft GitHub Releases** | GitHub Releases (Draft) | Editable & deletable before publish | `.github/workflows/release.yml` |
| **3. TestPyPI OIDC Dry-Run** | `https://test.pypi.org/legacy/` | Throwaway test index (no production PyPI impact) | `.github/workflows/publish-testpypi.yml` |

---

## Stage 1: 100% Local Wheel Verification

Before cutting a tag or running any remote release workflow, verify the build and installation locally in an isolated virtual environment outside the repository checkout:

```sh
uv sync --locked
uv run poe check
uv run poe wheel-test
```

What this validates:
- All static checks (Ruff lint/format, Mypy, Bandit) and unit tests pass.
- `uv build` produces a valid `.whl` and `.tar.gz` under `dist/`.
- Installing the built wheel into a clean, isolated virtual environment outside the repo succeeds and exposes working `swainiti` CLI entry points (`swainiti --help`, `swainiti --version`) and `import swainiti` from the installed wheel rather than the source tree.

---

## Stage 2: Editable / Deletable Draft GitHub Releases

When preparing a pre-release or release candidate, use the **Draft GitHub Release** workflow (`.github/workflows/release.yml`):

- Triggered manually via `workflow_dispatch` or by pushing a `v*` tag.
- Builds the `.whl` and `.tar.gz` distributions, runs the isolated wheel smoke test, generates `SHA256SUMS.txt`, and creates a **draft** GitHub Release with attached artifacts.
- Because the release starts as a **draft**, maintainers can review release notes (`CHANGELOG.md`), inspect artifacts and checksums, edit the draft, or delete it entirely with zero PyPI side effects.

---

## Stage 3: Throwaway TestPyPI OIDC Dry-Run

To validate end-to-end registry upload and remote installation using **OIDC Trusted Publishing** (no long-lived API tokens), run the opt-in manual workflow [`.github/workflows/publish-testpypi.yml`](../.github/workflows/publish-testpypi.yml) (`Publish Dry-Run to TestPyPI`).

### Safety Guardrails Built Into `.github/workflows/publish-testpypi.yml`

1. **Manual trigger only (`workflow_dispatch`):** Never runs on `push`, `pull_request`, `schedule`, or git tags.
2. **Hardcoded TestPyPI target:** Explicitly configures `repository-url: https://test.pypi.org/legacy/` on `pypa/gh-action-pypi-publish@release/v1` and asserts at runtime that `REPOSITORY_URL` equals `https://test.pypi.org/legacy/` and never references `upload.pypi.org`.
3. **Least-privilege permissions:** Top-level workflow permissions are `contents: read`. `id-token: write` is granted **only** to the `publish-testpypi` job scoped to the `testpypi` GitHub Environment.
4. **OIDC Trusted Publishing only:** No PyPI API tokens are stored in repository secrets.
5. **Dry-run toggle (`dry_run_only`):** Setting `dry_run_only: true` runs `poe check`, `uv build`, and local isolated wheel validation while skipping the upload and remote smoke-test jobs completely.
6. **Idempotent uploads (`skip-existing: true`):** Re-running against an already uploaded pre-release version on TestPyPI succeeds cleanly without failing the workflow.

### One-Time Setup on TestPyPI & GitHub

Before running Stage 3 with `dry_run_only: false` for the first time, a repository maintainer must configure OIDC Trusted Publishing on **TestPyPI** (not production PyPI):

1. **Create the `testpypi` GitHub Environment:**
   - Go to **GitHub Repository → Settings → Environments → New environment**.
   - Name it exactly `testpypi`.
   - *(Recommended)* Add **Required reviewers** or branch restrictions so only approved maintainers can trigger uploads.
2. **Register a Pending Trusted Publisher on TestPyPI:**
   - Sign in to **[https://test.pypi.org](https://test.pypi.org)** (separate account from production `pypi.org`).
   - Open **Your Account → Publishing → Add a new pending publisher** (or **Manage → Publishing** on an existing `swainiti` TestPyPI project).
   - Fill in the exact fields:
     - **PyPI Project Name:** `swainiti`
     - **Owner:** `GSSwain`
     - **Repository name:** `multi-agent-coding-assistant`
     - **Workflow name:** `publish-testpypi.yml`
     - **Environment name:** `testpypi`
   - Save the publisher. No API token needs to be copied into GitHub Secrets.

### Running the TestPyPI Dry-Run Workflow

Via the GitHub UI (**Actions → Publish Dry-Run to TestPyPI → Run workflow**) or via GitHub CLI:

```sh
# Validate build + local wheel test only (no upload):
gh workflow run publish-testpypi.yml -f dry_run_only=true

# Upload to TestPyPI and smoke-test installing from test.pypi.org:
gh workflow run publish-testpypi.yml -f dry_run_only=false -f verify_install=true
```

### Manual Verification From TestPyPI

After a successful upload, anyone can test installing the pre-release from TestPyPI in a clean temporary environment (using `--extra-index-url https://pypi.org/simple` so transitive dependencies resolve from PyPI):

```sh
uv venv /tmp/swainiti-testpypi-check --python 3.11
uv pip install \
  --python /tmp/swainiti-testpypi-check/bin/python \
  --index-url https://test.pypi.org/simple/ \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match \
  "swainiti==1.0.0a0"

/tmp/swainiti-testpypi-check/bin/swainiti --help
/tmp/swainiti-testpypi-check/bin/python -c "import swainiti; print(swainiti.__file__)"
```

---

## Production `pypi.org` Policy (Deferred Until `v1.0.0`)

Production publishing to `pypi.org` (`upload.pypi.org`) is **intentionally not configured yet**. It will be introduced in a separate, explicitly reviewed PR only after final `v1.0.0` sign-off (with a dedicated `pypi` GitHub Environment, required maintainer reviewers, signed/verified release tags, and a separate production Trusted Publisher registered on `pypi.org`).
