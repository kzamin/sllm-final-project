#!/usr/bin/env bash
# Launch an experiment on the GCP VM (sllm-l4) from the laptop.
#   scripts/gcp_start.sh configs/exp04.yaml        # push code, start VM, bootstrap if needed, run
#   STOP_ON_EXIT=1 scripts/gcp_start.sh <cfg>     # shut the VM down 10 min after the run ends
#   scripts/gcp_start.sh --status                  # VM state + tail of run log
#   scripts/gcp_start.sh --stop                    # stop the VM
# The run lives in tmux on the VM, so it survives SSH drops. It does NOT survive the
# VM's --max-run-duration or a Spot preemption; run_midpoint.sh is safe to re-run
# (finished stages are skipped via the bucket), so just start it again.
set -euo pipefail

PROJECT=scaling-llms-513902
ZONE="${ZONE:-us-central1-a}"
VM="${VM:-sllm-l4}"
SSH=(gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" --tunnel-through-iap --quiet)
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

case "${1:-}" in
  --stop)
    gcloud compute instances stop "$VM" --project="$PROJECT" --zone="$ZONE"
    exit 0 ;;
  --status)
    gcloud compute instances describe "$VM" --project="$PROJECT" --zone="$ZONE" \
      --format="value(status,scheduling.maxRunDuration.seconds)"
    "${SSH[@]}" --command='tmux ls 2>&1; tail -n 15 ~/work/logs/run.log 2>&1'
    exit 0 ;;
  "")
    echo "usage: $0 configs/<name>.yaml | --status | --stop" >&2; exit 2 ;;
esac

CONFIG="$1"
AFTER=":"
# Cancel on the VM with: sudo shutdown -c
[[ -n "${STOP_ON_EXIT:-}" ]] && AFTER="sudo shutdown -h +10"
[[ -f "$ROOT/$CONFIG" ]] || { echo "no such config: $CONFIG" >&2; exit 2; }

bash "$ROOT/scripts/push_code.sh"

STATUS="$(gcloud compute instances describe "$VM" --project="$PROJECT" --zone="$ZONE" --format='value(status)')"
if [[ "$STATUS" != RUNNING ]]; then
  gcloud compute instances start "$VM" --project="$PROJECT" --zone="$ZONE"
fi
# SSH can take a few minutes to answer after a start.
for _ in $(seq 20); do
  "${SSH[@]}" --command=true >/dev/null 2>&1 && break
  sleep 15
done

# W&B key comes from Secret Manager using the VM service account.
"${SSH[@]}" --command="bash -s" <<EOF
set -euo pipefail
mkdir -p ~/work/logs
gcloud storage rsync -r gs://scaling-llms-513902-sllm/code ~/work/code >/dev/null
cd ~/work/code
# Rebuild if the env is missing or broken (a Spot preemption can leave truncated files).
if ! { [[ -f ~/work/binaries.env ]] && source ~/work/binaries.env && "\$SLLM_PYTHON" -c "import vllm, torch, trl, transformers" >/dev/null 2>&1; }; then
  rm -rf ~/work/venv ~/work/venv-train ~/work/binaries.env
  bash scripts/bootstrap.sh 2>&1 | tee ~/work/logs/bootstrap.log
fi
if tmux has-session -t run 2>/dev/null; then
  echo "tmux session 'run' already exists; not starting a second run" >&2; exit 1
fi
sudo shutdown -c 2>/dev/null || true
tmux new-session -d -s run "set -o pipefail; cd ~/work/code && \
  export WANDB_API_KEY=\\\$(gcloud secrets versions access latest --secret=wandb-api-key --project=$PROJECT) WANDB_PROJECT=sllm-final-project SLLM_SKIP_REPORT=1 SLLM_CONTINUE_ON_FAIL='${SLLM_CONTINUE_ON_FAIL:-}' SLLM_CONFIG=$CONFIG && \
  bash scripts/run_midpoint.sh 2>&1 | tee -a ~/work/logs/run.log; echo EXIT \\\$? $CONFIG >> ~/work/logs/run.log; $AFTER"
sleep 3; tmux ls
EOF
echo "started. check with: scripts/gcp_start.sh --status ; stop VM with --stop"
