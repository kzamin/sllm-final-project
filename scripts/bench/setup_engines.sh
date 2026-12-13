#!/usr/bin/env bash
# Prepare benchmark engines on the VM. Each step is independent and non-fatal; the driver records
# an engine that is missing. Never touches ~/work/venv (production vLLM).
#   bash scripts/bench/setup_engines.sh sglang|trtllm
set -u
case "${1:-}" in
  sglang)
    fixlinks() { # pip's nvcc has no lib64/ or libcudart.so, so SGLang's JIT link step fails
      for d in ~/work/venv-sglang/lib/python3*/site-packages/nvidia/cu1*; do
        [[ -d "$d/lib" ]] && { ln -sfn lib "$d/lib64"; [[ -e "$d/lib/libcudart.so" ]] || ln -sf "$(cd "$d/lib" && ls libcudart.so.* | head -1)" "$d/lib/libcudart.so"; }
      done; }
    if [[ -x ~/work/venv-sglang/bin/python ]] && ~/work/venv-sglang/bin/python -c "import sglang" 2>/dev/null; then fixlinks; echo "sglang ready"; exit 0; fi
    df -h / | tail -1
    UV="$(command -v uv || echo ~/.local/bin/uv)"
    "$UV" venv --seed --python 3.12 ~/work/venv-sglang &&
      { "$UV" pip install --python ~/work/venv-sglang/bin/python "sglang==1.0.0" ||
        "$UV" pip install --python ~/work/venv-sglang/bin/python "sglang[all]"; } &&
      { fixlinks; ~/work/venv-sglang/bin/python -c "import sglang; print('sglang', sglang.__version__)"; }
    ;;
  trtllm|sglang_docker)
    if [[ "$1" == trtllm ]]; then IMG="${BENCH_TRTLLM_IMAGE:-nvcr.io/nvidia/tensorrt-llm/release:1.3.0}"; OTHER="${BENCH_SGLANG_IMAGE:-lmsysorg/sglang:latest}"
    else IMG="${BENCH_SGLANG_IMAGE:-lmsysorg/sglang:latest}"; OTHER="${BENCH_TRTLLM_IMAGE:-nvcr.io/nvidia/tensorrt-llm/release:1.3.0}"; fi
    if ! command -v docker >/dev/null; then
      sudo apt-get update -qq && sudo apt-get install -y -qq docker.io
      curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
      curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list |
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' |
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
      sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit &&
        sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
    fi
    sudo chmod 666 /var/run/docker.sock 2>/dev/null
    docker image inspect "$IMG" >/dev/null 2>&1 && { echo "$IMG present"; exit 0; }
    # 200 GB boot disk: free the other engine's image first when space is short (it is pulled again if needed).
    free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
    if (( free_gb < 75 )); then docker image rm -f "$OTHER" >/dev/null 2>&1 || true; docker system prune -f >/dev/null 2>&1 || true; fi
    df -h / | tail -1
    for try in 1 2 3; do timeout 3000 docker pull "$IMG" && break; sleep 30; done
    docker image inspect "$IMG" >/dev/null
    ;;
  *) echo "usage: $0 sglang|trtllm|sglang_docker"; exit 2 ;;
esac
