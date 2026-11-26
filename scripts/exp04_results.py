"""Collect experiment 4 accuracy and data-set sizes, and draw the size figure.

    python -m scripts.exp04_results --config configs/exp04.yaml --out user/experiments/exp_4

Writes results.json and accuracy_vs_problems.png. Safe to run while jobs are still going.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from sllm.config import load_config
from sllm.data import read_jsonl
from sllm.storage import Storage

SIZES = (100, 250, 500)
ARMS = ("wc", "se")


def eval_scores(storage: Storage, job: str) -> dict:
    rows = []
    for name in storage.list(f"runs/{job}"):
        if name.startswith("shard_") and name.endswith(".jsonl"):
            storage.pull(f"runs/{job}/{name}")
            rows += read_jsonl(storage.local_path(f"runs/{job}/{name}"))
    return {
        "n": len(rows),
        "accuracy": 100 * sum(bool(r["correct"]) for r in rows) / len(rows),
        "no_boxed": 100 * sum(r["pred"] is None for r in rows) / len(rows),
    }


def lost_weights(manifest: dict | None) -> bool:
    """True for a run resumed by the old code, which restarted from base weights."""
    if not manifest:
        return False
    return bool(manifest.get("resumed_from_step")) and not manifest.get("resume_weights_from_checkpoint")


def read_json(storage: Storage, rel: str) -> dict | None:
    if not storage.exists(rel):
        return None
    storage.pull(rel)
    return json.loads(storage.local_path(rel).read_text())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    out = Path(args.out)
    result = {"data": {}, "train": {}, "eval": {}, "summary": []}
    for name in cfg["jobs"]:
        if name.startswith("e4_sft_"):
            if stats := read_json(storage, f"runs/{name}/stats.json"):
                result["data"][name] = stats
        elif name.startswith(("e4_train_", "e4_eval_")) and storage.exists(f"runs/{name}/DONE"):
            if name.startswith("e4_train_"):
                result["train"][name] = read_json(storage, f"runs/{name}/manifest.json")
            else:
                result["eval"][name] = eval_scores(storage, name)
    for prompt in ("fs", "zs"):
        for size in SIZES:
            for arm in ARMS:
                found = {}
                for seed in (0, 1, 2):
                    # A rerun (suffix r) replaces a run that was resumed before the fix.
                    for suffix in ("r", ""):
                        train = f"e4_train_{arm}_{size}_s{seed}{suffix}"
                        score = result["eval"].get(f"e4_eval_{arm}_{size}_s{seed}{suffix}_{prompt}")
                        if score and not lost_weights(result["train"].get(train)):
                            break
                        score = None
                    if score:
                        found[seed] = score
                if not found:
                    continue
                acc = [s["accuracy"] for s in found.values()]
                result["summary"].append({
                    "prompt": prompt, "size": size, "arm": arm,
                    "seeds": {k: round(v["accuracy"], 1) for k, v in found.items()},
                    "mean": statistics.mean(acc),
                    "sd": statistics.stdev(acc) if len(acc) > 1 else None,
                    "no_boxed": statistics.mean(s["no_boxed"] for s in found.values()),
                })
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in result["summary"]:
        print(row["prompt"], row["size"], row["arm"], row["seeds"],
              f"mean={row['mean']:.1f}", f"no_boxed={row['no_boxed']:.1f}")
    plot(result["summary"], out / "accuracy_vs_problems.png")


def plot(summary: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (prompt, title) in zip(axes, (("fs", "4-shot evaluation"), ("zs", "zero-shot evaluation"))):
        for arm, label, color, marker, shift in (
            ("wc", "WC (2B data)", "#0072B2", "o", -4), ("se", "SE (9B data)", "#D55E00", "s", 4)):
            rows = [r for r in summary if r["prompt"] == prompt and r["arm"] == arm]
            if not rows:
                continue
            x = [r["size"] + shift for r in rows]
            ax.errorbar(x, [r["mean"] for r in rows], yerr=[r["sd"] or 0 for r in rows],
                        label=label, color=color, marker=marker, capsize=3)
            for r, xi in zip(rows, x):
                ax.plot([xi] * len(r["seeds"]), list(r["seeds"].values()), ".", color=color, alpha=0.4)
        if prompt == "fs":
            ax.axhline(22.2, color="#555555", linestyle="--", label="untuned (4-shot)")
        ax.set(title=title, xlabel="training problems", xticks=SIZES)
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("MATH-500 accuracy (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
