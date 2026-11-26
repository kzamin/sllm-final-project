"""Log experiment 2 and 3 evals to W&B (groups exp02_student08, exp03_seeds_4shot).

    cd /tmp && WANDB_API_KEY=$(<repo>/scripts/get_wandb_key.sh) <venv>/bin/python <repo>/scripts/log_exp23.py
Run from outside the repo root (a ./wandb folder shadows the package).
"""
from __future__ import annotations

import glob
import json
import os
import statistics as st
import subprocess
import tempfile

import wandb

REMOTE = os.environ.get("SLLM_REMOTE", "gs://scaling-llms-513902-sllm")
PROJECT = os.environ.get("WANDB_PROJECT", "sllm-final-project")
STEPS, BATCH = 100, 16
CACHE: dict[str, list[dict]] = {}
TMP = tempfile.mkdtemp()


def rows(job: str) -> list[dict]:
    if job not in CACHE:
        d = os.path.join(TMP, job); os.makedirs(d)
        subprocess.check_call(["gcloud", "storage", "cp", "-q", f"{REMOTE}/runs/{job}/shard_*.jsonl", d],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        CACHE[job] = [json.loads(l) for f in sorted(glob.glob(f"{d}/shard_*.jsonl")) for l in open(f)]
    return CACHE[job]


def looping(text: str) -> bool:
    tail = text[-600:]
    return any(tail.count(tail[-k:]) >= 3 for k in (20, 40, 60))


def metrics(R: list[dict], base: list[dict] | None) -> dict:
    n = len(R)
    length = [r for r in R if r["finish_reason"] == "length"]
    stopped = [r for r in R if r["finish_reason"] == "stop"]
    m = {
        "pass@1": sum(bool(r["correct"]) for r in R) / n,
        "length_rate": len(length) / n,
        "length_rate_repetition_loop": sum(looping(r["text"]) for r in length) / n,
        "pass@1_on_finished": sum(bool(r["correct"]) for r in stopped) / max(1, len(stopped)),
        "no_boxed_rate": sum("\\boxed" not in (r["text"] or "") for r in R) / n,
        "avg_output_tokens": sum(r["n_output_tokens"] for r in R) / n,
    }
    if base:
        b = {r["id"]: r for r in base}
        m["lost_vs_untuned"] = sum(1 for r in R if b[r["id"]]["correct"] and not r["correct"])
        m["gained_vs_untuned"] = sum(1 for r in R if not b[r["id"]]["correct"] and r["correct"])
    return m


def log(group, name, cfg, m):
    run = wandb.init(project=PROJECT, name=name, group=group, job_type="eval", config=cfg)
    run.summary.update(m); run.finish()
    print(name, {k: round(v, 3) for k, v in m.items()})


def main() -> None:
    common = {"model": "Qwen3.5-0.8B-Base", "benchmark": "MATH-500", "decoding": "greedy", "gpu": "NVIDIA L4 x1"}
    # Experiment 2: seed 0, zero-shot, cap 16, 100 problems
    g2 = "exp02_student08"
    log(g2, "exp02/untuned_zs", {**common, "prompt": "zero-shot", "sft_steps": 0, "seed": 0},
        metrics(rows("eval_s08_untuned"), None))
    for t in ("wc", "se"):
        log(g2, f"exp02/trained_on_{t}_zs", {**common, "prompt": "zero-shot", "teacher": t, "sft_steps": STEPS,
            "seed": 0, "sft_cap_per_problem": 16, "pilot_problems": 100},
            metrics(rows(f"eval_s08_{t}"), rows("eval_s08_untuned")))
    # Experiment 3: seeds 0-2, zero-shot and 4-shot
    g3 = "exp03_seeds_4shot"
    log(g3, "exp03/untuned_4shot", {**common, "prompt": "4-shot", "sft_steps": 0, "seed": 0},
        metrics(rows("base_t_small"), None))
    summary: dict[tuple, list[float]] = {}
    for t in ("wc", "se"):
        for p, tag in (("zs", "zero-shot"), ("fs", "4-shot")):
            base = rows("eval_s08_untuned") if p == "zs" else rows("base_t_small")
            for s in (0, 1, 2):
                job = f"eval_s08_{t}" if (p == "zs" and s == 0) else f"eval_e3_{t}_s{s}_{p}"
                m = metrics(rows(job), base)
                summary.setdefault((t, tag), []).append(m["pass@1"])
                log(g3, f"exp03/{t}_s{s}_{p}", {**common, "prompt": tag, "teacher": t, "seed": s,
                    "sft_steps": STEPS, "sft_cap_per_problem": 16, "pilot_problems": 100}, m)
    for (t, tag), v in summary.items():
        log(g3, f"exp03/summary_{t}_{tag}", {**common, "prompt": tag, "teacher": t, "n_seeds": 3},
            {"pass@1_mean": st.mean(v), "pass@1_sd": st.stdev(v), "pass@1_min": min(v), "pass@1_max": max(v)})


if __name__ == "__main__":
    main()
