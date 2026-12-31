#!/usr/bin/env bash
# Create or update a pull request from the current working tree using git + gh CLI.
# Replaces unofficial third-party PR-creation GitHub Actions (e.g. peter-evans/create-pull-request).
#
# Required env vars:
#   PR_BRANCH          Target branch name to create/force-push
#   PR_TITLE           Pull request title
#   PR_BODY            Pull request body (markdown)
#
# Optional env vars:
#   PR_BASE            Base branch name (default: main)
#   PR_COMMIT_MESSAGE  Git commit message (default: $PR_TITLE)
#   GITHUB_OUTPUT      GitHub Actions output file (writes pull-request-number, pull-request-branch)

set -euo pipefail

: "${PR_BRANCH:?PR_BRANCH is required}"
: "${PR_TITLE:?PR_TITLE is required}"
: "${PR_BODY:?PR_BODY is required}"

PR_BASE="${PR_BASE:-main}"
PR_COMMIT_MESSAGE="${PR_COMMIT_MESSAGE:-$PR_TITLE}"

write_output() {
  local key="$1"
  local value="$2"
  if [ -n "${GITHUB_OUTPUT:-}" ]; then
    printf '%s=%s\n' "$key" "$value" >> "$GITHUB_OUTPUT"
  fi
}

if [ -z "$(git status --porcelain)" ]; then
  echo "No working tree changes to commit; skipping PR creation."
  write_output "pull-request-number" ""
  write_output "pull-request-branch" ""
  exit 0
fi

if ! git config user.name >/dev/null 2>&1; then
  git config user.name "github-actions[bot]"
fi
if ! git config user.email >/dev/null 2>&1; then
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
fi

git checkout -B "$PR_BRANCH"
git add -A
git commit -m "$PR_COMMIT_MESSAGE"
git push --force origin "HEAD:refs/heads/$PR_BRANCH"

existing_pr="$(gh pr list --base "$PR_BASE" --head "$PR_BRANCH" --state open --json number --jq '.[0].number // empty')"

if [ -n "$existing_pr" ]; then
  gh pr edit "$existing_pr" --title "$PR_TITLE" --body "$PR_BODY"
  pr_number="$existing_pr"
  echo "Updated existing PR #${pr_number} on branch ${PR_BRANCH}."
else
  gh pr create --base "$PR_BASE" --head "$PR_BRANCH" --title "$PR_TITLE" --body "$PR_BODY"
  pr_number="$(gh pr view "$PR_BRANCH" --json number --jq .number)"
  echo "Created PR #${pr_number} on branch ${PR_BRANCH}."
fi

write_output "pull-request-number" "$pr_number"
write_output "pull-request-branch" "$PR_BRANCH"
