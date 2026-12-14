#!/usr/bin/env bash
# Experiment 10: a venv for llm-compressor next to the vLLM venv ($HOME/work/venv).
# llm-compressor 0.15.0 needs compressed-tensors 0.20.1, but vLLM 0.33.0 pins 0.17.0, so it cannot share the vLLM venv.
# This venv reuses the vLLM venv's torch and transformers through a .pth file (no second copy of torch) and holds
# its own llmcompressor and compressed-tensors. Used only by the quantize stage (SLLM_QUANT_PYTHON in binaries.env).
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
LOCAL="${SLLM_LOCAL:-$HOME/work}"
uv venv --python 3.12 "$LOCAL/venv-quant"
SP="$("$LOCAL/venv-quant/bin/python" -c 'import site; print(site.getsitepackages()[0])')"
ls -d "$LOCAL"/venv/lib/python3.12/site-packages > "$SP/main_venv.pth"
uv pip install --python "$LOCAL/venv-quant/bin/python" --no-deps llmcompressor==0.15.0 compressed-tensors==0.20.1 auto-round
grep -q SLLM_QUANT_PYTHON "$LOCAL/binaries.env" || echo "export SLLM_QUANT_PYTHON=$LOCAL/venv-quant/bin/python" >> "$LOCAL/binaries.env"
"$LOCAL/venv-quant/bin/python" -c "import llmcompressor, compressed_tensors; print('quant venv ok')"
