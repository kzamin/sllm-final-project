#!/usr/bin/env bash
# Copy this repo to REMOTE/code and record the git hash as CODE_VERSION.
# git init is a manual step. This script does not create the bucket.
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE="${SLLM_REMOTE:-gs://scaling-llms-513902-sllm}"

if git rev-parse HEAD >/dev/null 2>&1; then
  CODE_VERSION="$(git rev-parse HEAD)"
  [[ -n "$(git status --porcelain)" ]] && CODE_VERSION="$CODE_VERSION-dirty"
else
  echo "warning: not a git repo; CODE_VERSION=uncommitted (git init is a manual step)" >&2
  CODE_VERSION="uncommitted"
fi
printf '%s\n' "$CODE_VERSION" > CODE_VERSION
echo "CODE_VERSION=$CODE_VERSION"

if [[ "$REMOTE" == gs://* ]]; then
  # --exclude takes one regex; a repeated flag keeps only the last one.
  # Excluded objects already in the bucket are not deleted by this sync.
  EXCLUDE='(^|.*/)\.env$|.*\.git/.*|.*__pycache__/.*|.*\.pytest_cache/.*|.*\.pyc$|.*\.venv/.*|(^|.*/)venv/.*|.*\.pdf$|^runs/.*|^user/.*|^deliverables/.*'
  gcloud storage rsync -r --delete-unmatched-destination-objects \
    --exclude="$EXCLUDE" \
    . "$REMOTE/code"
else
  mkdir -p "$REMOTE/code"
  rsync -a --delete \
    --exclude '.env' \
    --exclude '.git/' \
    --exclude '__pycache__/' \
    --exclude '.pytest_cache/' \
    --exclude '.venv/' \
    --exclude 'venv/' \
    --exclude '*.pdf' \
    ./ "$REMOTE/code/"
fi
echo "pushed code to $REMOTE/code"
