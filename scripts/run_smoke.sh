#!/usr/bin/env bash
# Full pipeline on the small models, 20 problems per sampling job.
set -euo pipefail
cd "$(dirname "$0")/.."
# Keep smoke shards off the real run. A limited shard_0000 must not satisfy
# the full job of the same name.
REMOTE="${SLLM_REMOTE:-gs://scaling-llms-513902-sllm}"
case "$REMOTE" in
  */smoke) ;;
  *) REMOTE="${REMOTE%/}/smoke" ;;
esac
export SLLM_REMOTE="$REMOTE"
if [[ -d /content ]]; then
  BASE_LOCAL="${SLLM_LOCAL:-/content/work}"
else
  BASE_LOCAL="${SLLM_LOCAL:-$HOME/work}"
fi
case "$BASE_LOCAL" in
  */smoke) ;;
  *) BASE_LOCAL="${BASE_LOCAL%/}/smoke" ;;
esac
export SLLM_LOCAL="$BASE_LOCAL"
export SLLM_LIMIT="${SLLM_LIMIT:-20}"
export SLLM_CONFIG="${SLLM_CONFIG:-configs/midpoint_smoke.yaml}"
exec bash scripts/run_midpoint.sh
