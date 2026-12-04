#!/usr/bin/env bash
#
# Commit the current stage work and push it to the configured git server.
#
#   ./maint/scripts/push_stage.sh "commit message"
#   GIT_REMOTE=origin GIT_BRANCH=main ./maint/scripts/push_stage.sh "message"
#
# Local-only file (.clangd) is kept out of the shared commit.
# Build directories and wheels are ignored by .gitignore.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

REMOTE="${GIT_REMOTE:-origin}"
BRANCH="${GIT_BRANCH:-$(git rev-parse --abbrev-ref HEAD)}"
MESSAGE="${1:-[TX81] Update native TSM MLIR and tx81 stage work}"

if [[ "$BRANCH" == "HEAD" ]]; then
  echo "error: detached HEAD; set GIT_BRANCH explicitly" >&2
  exit 1
fi

git add -A
# Keep local-only configuration out of the shared repository.
git reset -q -- .clangd 2>/dev/null || true

if git diff --cached --quiet; then
  echo "No staged changes to commit."
else
  git commit -m "$MESSAGE" \
    -m "Co-Authored-By: Claude Code <noreply@anthropic.com>"
fi

echo "Pushing ${BRANCH} to ${REMOTE}..."
git push "${REMOTE}" "${BRANCH}"
git log -1 --oneline
