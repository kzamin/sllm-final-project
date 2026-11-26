"""Pull code, bootstrap, and start the midpoint in the background on Colab.

Run this only after `colab auth` in the same session, signed in as
the project account. Creating the bucket and picking the L4 are manual.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

REMOTE = os.environ.get("SLLM_REMOTE", "gs://scaling-llms-513902-sllm")
LOCAL = os.environ.get("SLLM_LOCAL", "/content/work")


def main() -> None:
    local = Path(LOCAL)
    (local / "logs").mkdir(parents=True, exist_ok=True)
    code = local / "code"
    env = os.environ.copy()
    env["SLLM_REMOTE"] = REMOTE
    env["SLLM_LOCAL"] = LOCAL
    env["SLLM_CONFIG"] = "configs/student08.yaml"
    env["SLLM_SKIP_REPORT"] = "1"  # do not overwrite reports/midpoint.md
    # W&B key from GCP Secret Manager (secret wandb-api-key). Optional.
    key = subprocess.run(
        ["gcloud", "secrets", "versions", "access", "latest",
         "--secret", "wandb-api-key", "--project", "scaling-llms-513902"],
        capture_output=True, text=True,
    )
    if key.returncode == 0:
        env["WANDB_API_KEY"] = key.stdout.strip()
        env.setdefault("WANDB_PROJECT", "sllm-final-project")
    if REMOTE.startswith("gs://"):
        subprocess.check_call(
            ["gcloud", "storage", "rsync", "-r", f"{REMOTE}/code", str(code)],
            env=env,
        )
    else:
        code.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["rsync", "-a", f"{REMOTE}/code/", f"{code}/"], env=env)
    subprocess.check_call(["bash", str(code / "scripts" / "bootstrap.sh")], cwd=code, env=env)
    log_path = local / "logs" / "run.log"
    with open(log_path, "ab", buffering=0) as log:
        proc = subprocess.Popen(
            ["bash", str(code / "scripts" / "run_midpoint.sh")],
            cwd=code,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    print(f"started pid {proc.pid}")
    print(f"log {log_path}")


if __name__ == "__main__":
    main()
