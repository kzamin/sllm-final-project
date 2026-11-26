#!/usr/bin/env bash
# Pull code, install vLLM first, then training libraries without upgrading torch.
# Same script on Colab (system Python) and the VM (uv, Python 3.12).
set -euo pipefail

REMOTE="${SLLM_REMOTE:-gs://scaling-llms-513902-sllm}"
if [[ -d /content ]]; then
  LOCAL="${SLLM_LOCAL:-/content/work}"
else
  LOCAL="${SLLM_LOCAL:-$HOME/work}"
fi
export SLLM_REMOTE="$REMOTE"
export SLLM_LOCAL="$LOCAL"
mkdir -p "$LOCAL"

if [[ "$REMOTE" == gs://* ]]; then
  gcloud storage rsync -r "$REMOTE/code" "$LOCAL/code"
else
  mkdir -p "$LOCAL/code"
  rsync -a "$REMOTE/code/" "$LOCAL/code/"
fi
cd "$LOCAL/code"

if [[ ! -d /content ]]; then
  # A snap auto-refresh removes gcloud for a moment and fails an upload mid-run.
  sudo snap refresh --hold google-cloud-cli || true
  # Triton compiles kernels at training time and needs a C compiler.
  if ! command -v gcc >/dev/null 2>&1 || [[ ! -f /usr/include/python3.12/Python.h ]]; then
    sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential python3.12-dev
  fi
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv venv --seed --python 3.12 "$LOCAL/venv"
  # shellcheck disable=SC1091
  source "$LOCAL/venv/bin/activate"
fi

PIP=(python -m pip install --upgrade-strategy only-if-needed)
if [[ -d /content ]]; then
  PIP+=(--break-system-packages)
fi

# 0.33.0 is the newest vLLM on PyPI as of 2026-11-08. Qwen3.5 support has
# been in since 0.17.0, and 0.27.0 added the text-only dense checkpoints.
"${PIP[@]}" "vllm==0.33.0"

set +e
"${PIP[@]}" "trl==1.18.0" transformers accelerate datasets math-verify pyyaml matplotlib bitsandbytes wandb
PIP_STATUS=$?
set -e

SAMPLE_PY="$(command -v python)"
TRAIN_PY="$SAMPLE_PY"
if [[ "$PIP_STATUS" -ne 0 ]] || ! python -c "import vllm, torch, trl, transformers"; then
  echo "Combined environment failed. Reinstalling vLLM and building a training env."
  "${PIP[@]}" "vllm==0.33.0"
  if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv venv --seed --python 3.12 "$LOCAL/venv-train"
  TORCH_VER="$(python -c 'import torch; print(torch.__version__)')"
  "$LOCAL/venv-train/bin/python" -m pip install "torch==${TORCH_VER}"
  "$LOCAL/venv-train/bin/python" -m pip install --upgrade-strategy only-if-needed \
    "trl==1.18.0" transformers accelerate datasets math-verify pyyaml matplotlib bitsandbytes wandb
  TRAIN_PY="$LOCAL/venv-train/bin/python"
fi

python -m pip freeze > "$LOCAL/env.txt"
{
  echo "export SLLM_PYTHON=$(printf '%q' "$SAMPLE_PY")"
  echo "export SLLM_TRAIN_PYTHON=$(printf '%q' "$TRAIN_PY")"
} > "$LOCAL/binaries.env"

if [[ "$REMOTE" == gs://* ]]; then
  gcloud storage cp "$LOCAL/env.txt" "$REMOTE/env.txt"
else
  cp "$LOCAL/env.txt" "$REMOTE/env.txt"
fi
# Flush to disk: a Spot preemption right after install truncated files to 0 bytes once.
sync
echo "bootstrap done"
echo "sample python: $SAMPLE_PY"
echo "train python: $TRAIN_PY"
