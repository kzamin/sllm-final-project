"""Log the 300-step proof-of-concept evals to W&B with failure-mode stats.

    WANDB_API_KEY=$(scripts/get_wandb_key.sh) python scripts/log_poc300.py
Reads eval shards and SFT sets from the bucket. Run from a venv that has wandb.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import subprocess
import tempfile

import wandb

REMOTE = os.environ.get("SLLM_REMOTE", "gs://scaling-llms-513902-sllm")
PROJECT = os.environ.get("WANDB_PROJECT", "sllm-final-project")
RUNS = {"untuned": "eval_untuned", "trained_on_wc": "eval_poc_wc", "trained_on_se": "eval_poc_se"}
SFT = {"trained_on_wc": "sft_wc", "trained_on_se": "sft_se"}
STEPS, BATCH = 300, 16  # per_device_batch_size * grad_accum


def fetch(tmp: str, job: str) -> str:
    d = os.path.join(tmp, job)
    os.makedirs(d)
    subprocess.check_call(["gcloud", "storage", "cp", "-q", "-r", f"{REMOTE}/runs/{job}/*", d],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return d


def rows(d: str) -> list[dict]:
    out: list[dict] = []
    for f in sorted(glob.glob(f"{d}/shard_*.jsonl")):
        out += [json.loads(line) for line in open(f)]
    return out


def looping(text: str) -> bool:
    tail = text[-600:]
    return any(tail.count(tail[-k:]) >= 3 for k in (20, 40, 60))


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        ev = {n: rows(fetch(tmp, j)) for n, j in RUNS.items()}
        sft = {n: [json.loads(line) for line in open(os.path.join(fetch(tmp, j), "train.jsonl"))]
               for n, j in SFT.items()}
    base = {r["id"]: r for r in ev["untuned"]}
    for name, R in ev.items():
        n = len(R)
        length = [r for r in R if r["finish_reason"] == "length"]
        stopped = [r for r in R if r["finish_reason"] == "stop"]
        m = {
            "pass@1": sum(bool(r["correct"]) for r in R) / n,
            "length_rate": len(length) / n,
            "length_rate_repetition_loop": sum(looping(r["text"]) for r in length) / n,
            "pass@1_on_finished": sum(bool(r["correct"]) for r in stopped) / max(1, len(stopped)),
            "no_answer_rate": sum(1 for r in R if not r.get("pred")) / n,
            "avg_output_tokens": sum(r["n_output_tokens"] for r in R) / n,
        }
        cfg = {"gpu": "NVIDIA L4 x1", "benchmark": "MATH-500", "prompt": "zero-shot, greedy",
               "model": "Qwen3-1.7B-Base", "sft_steps": 0 if name == "untuned" else STEPS, "seed": 0}
        if name in sft:
            S = sft[name]
            per = collections.Counter(r["prompt"] for r in S)
            cfg.update({"sft_examples": len(S), "sft_unique_problems": len(per),
                        "max_examples_per_problem": max(per.values()),
                        "epochs_over_sft_set": STEPS * BATCH / len(S)})
            m.update({"lost_vs_untuned": sum(1 for r in R if base[r["id"]]["correct"] and not r["correct"]),
                      "gained_vs_untuned": sum(1 for r in R if not base[r["id"]]["correct"] and r["correct"])})
        run = wandb.init(project=PROJECT, name=f"poc300/{name}", group="proof_of_concept_300",
                         job_type="eval", config=cfg)
        run.summary.update(m)
        run.finish()
        print(name, {k: round(v, 3) for k, v in m.items()})


if __name__ == "__main__":
    main()
