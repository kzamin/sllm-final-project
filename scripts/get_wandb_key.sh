#!/usr/bin/env bash
# Print the W&B key from GCP Secret Manager. Works on Colab, the VM and a laptop
# once `gcloud auth login` has been done as an account with secretAccessor.
#   export WANDB_API_KEY=$(scripts/get_wandb_key.sh)
set -euo pipefail
gcloud secrets versions access latest --secret wandb-api-key \
  --project "${GCP_PROJECT:-scaling-llms-513902}"
