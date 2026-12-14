#!/usr/bin/env bash
# Run every midpoint stage in its own Python process. Safe to re-run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export SLLM_REMOTE="${SLLM_REMOTE:-gs://scaling-llms-513902-sllm}"
if [[ -d /content ]]; then
  export SLLM_LOCAL="${SLLM_LOCAL:-/content/work}"
else
  export SLLM_LOCAL="${SLLM_LOCAL:-$HOME/work}"
fi
if [[ -z "${CODE_VERSION:-}" && -f "$ROOT/CODE_VERSION" ]]; then
  CODE_VERSION="$(<"$ROOT/CODE_VERSION")"
  export CODE_VERSION
fi
if [[ -f "$SLLM_LOCAL/binaries.env" ]]; then
  # shellcheck disable=SC1091
  source "$SLLM_LOCAL/binaries.env"
fi

# FlashInfer compiles its sampler with nvcc on first use, which fails on the VM
# image (compiler and header versions differ). vLLM's torch sampler needs no build.
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
CFG="${SLLM_CONFIG:-configs/midpoint.yaml}"
SAMPLE_PY="${SLLM_PYTHON:-python}"
TRAIN_PY="${SLLM_TRAIN_PYTHON:-$SAMPLE_PY}"
mkdir -p "$SLLM_LOCAL/logs"

# LoRA/QLoRA configs need peft. Install it only when a config asks for it and never upgrade pinned packages.
if grep -qE "training_mode: *(lora|qlora)" "$CFG" && ! "$TRAIN_PY" -c "import peft" 2>/dev/null; then
  "$TRAIN_PY" -m pip install --quiet --upgrade-strategy only-if-needed "peft==0.18.1"
  "$TRAIN_PY" -c "import peft, trl, transformers, torch, bitsandbytes; print('peft', peft.__version__, 'trl', trl.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)"
fi

sync_logs() {
  [[ -d "$SLLM_LOCAL/logs" ]] || return 0
  if [[ "$SLLM_REMOTE" == gs://* ]]; then
    gcloud storage rsync -r "$SLLM_LOCAL/logs" "$SLLM_REMOTE/logs" || true
  else
    mkdir -p "$SLLM_REMOTE/logs"
    rsync -a "$SLLM_LOCAL/logs/" "$SLLM_REMOTE/logs/" || true
  fi
}
upload_logs() {
  while true; do
    sleep 180
    sync_logs
  done
}
upload_logs &
UPLOADER=$!
trap 'kill "$UPLOADER" 2>/dev/null || true; sync_logs' EXIT

while IFS=$'\t' read -r stage job; do
  case "$stage" in
    data)
      "$SAMPLE_PY" -m sllm.data --config "$CFG"
      ;;
    sample)
      if [[ -n "${SLLM_LIMIT:-}" ]]; then
        "$SAMPLE_PY" -m sllm.sample --config "$CFG" --job "$job" --limit "$SLLM_LIMIT"
      else
        "$SAMPLE_PY" -m sllm.sample --config "$CFG" --job "$job"
      fi
      ;;
    build_sft)
      "$SAMPLE_PY" -m sllm.build_sft --config "$CFG" --job "$job"
      ;;
    bench)
      "$SAMPLE_PY" -m scripts.bench.run --config "$CFG" --job "$job"
      ;;
    quantize)
      # llm-compressor may need its own venv (SLLM_QUANT_PYTHON) if it would change the pinned vLLM stack
      "${SLLM_QUANT_PYTHON:-$SAMPLE_PY}" -m scripts.quantize_w4a16 --config "$CFG" --job "$job"
      ;;
    fpr)
      "$SAMPLE_PY" -m sllm.fpr --config "$CFG" --job "$job"
      ;;
    train)
      "$TRAIN_PY" -m sllm.train --config "$CFG" --job "$job"
      ;;
    report)
      if [[ -n "${SLLM_SKIP_REPORT:-}" ]]; then continue; fi
      "$SAMPLE_PY" -m sllm.report --config "$CFG"
      ;;
    *)
      echo "unknown stage: $stage" >&2
      exit 1
      ;;
  esac
done < <("$SAMPLE_PY" -m sllm.config --plan --config "$CFG")
