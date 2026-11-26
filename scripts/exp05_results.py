"""Collect experiment 5 accuracy, training checks and data-set sizes.

    SLLM_LOCAL=<writable dir> python -m scripts.exp05_results \
        --config configs/exp05.yaml --out user/experiments/exp_5

Writes results.json and accuracy_vs_problems.png. Safe to run while jobs are still going.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.exp04_results import eval_scores, read_json
from sllm.config import load_config
from sllm.storage import Storage

# Untuned student on MATH-500, reused from earlier runs (not retrained here).
UNTUNED = {"fs": "base_t_small", "zs": "eval_s08_untuned"}
SIZES = (500, 250, 100)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    result = {"data": {}, "train": {}, "eval": {}, "untuned": {}, "summary": []}
    for name in cfg["jobs"]:
        if name.startswith("e5_sft_"):
            if stats := read_json(storage, f"runs/{name}/stats.json"):
                result["data"][name] = stats
        elif storage.exists(f"runs/{name}/DONE"):
            if name.startswith("e5_train_"):
                result["train"][name] = read_json(storage, f"runs/{name}/manifest.json")
            elif name.startswith("e5_eval_"):
                result["eval"][name] = eval_scores(storage, name)
    for prompt, job in UNTUNED.items():
        result["untuned"][prompt] = {"job": job, **eval_scores(storage, job)}
    for size in SIZES:
        for prompt in ("fs", "zs"):
            for arm in ("wc", "se"):
                train = f"e5_train_{arm}_{size}_s0"
                score = result["eval"].get(f"e5_eval_{arm}_{size}_s0_{prompt}")
                manifest = result["train"].get(train)
                if not score or not manifest:
                    continue
                if score["n"] != 500 or manifest["steps"] != 1000:
                    raise SystemExit(f"{train}: n={score['n']} steps={manifest['steps']}")
                result["summary"].append({
                    "size": size, "prompt": prompt, "arm": arm, **score,
                    "steps": manifest["steps"],
                    "resumed_from_step": manifest["resumed_from_step"],
                    "rows": manifest["rows"],
                })
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, out / "accuracy_vs_problems.png")
    for prompt, score in result["untuned"].items():
        print(prompt, "untuned", f"acc={score['accuracy']:.1f}", f"no_boxed={score['no_boxed']:.1f}")
    for row in result["summary"]:
        print(row["prompt"], row["size"], row["arm"], f"acc={row['accuracy']:.1f}",
              f"no_boxed={row['no_boxed']:.1f}", f"rows={row['rows']}",
              f"resumed_from={row['resumed_from_step']}")


def plot(result: dict, path: Path) -> None:
    """Accuracy against training problems for untuned, WC and SE (one seed)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (prompt, title) in zip(axes, (("fs", "4-shot evaluation"), ("zs", "zero-shot evaluation"))):
        series = {}
        for arm in ("wc", "se"):
            series[arm] = {r["size"]: r["accuracy"] for r in result["summary"]
                           if r["prompt"] == prompt and r["arm"] == arm}
        for arm, label, color, marker in (
            ("wc", "WC (2B data)", "#0072B2", "o"), ("se", "SE (9B data)", "#D55E00", "s")):
            xs = sorted(series[arm])
            ax.plot(xs, [series[arm][x] for x in xs], color=color, marker=marker,
                    markersize=8, linewidth=2, label=label)
            other = series["se" if arm == "wc" else "wc"]
            for x in xs:
                # Put each value on the side away from the other line.
                above = series[arm][x] >= other.get(x, float("-inf"))
                ax.annotate(f"{series[arm][x]:.1f}", (x, series[arm][x]), textcoords="offset points",
                            xytext=(0, 9 if above else -15), ha="center", fontsize=9, color="black")
        untuned = result["untuned"][prompt]["accuracy"]
        ax.axhline(untuned, color="#555555", linestyle="--", linewidth=1.5,
                   label="untuned student")
        ax.annotate(f"untuned {untuned:.1f}", (390, untuned), textcoords="offset points",
                    xytext=(0, -13), ha="center", fontsize=9, color="black")
        ax.set(title=title, xlabel="training problems", xticks=sorted(SIZES), xlim=(60, 540), ylim=(0, 35))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("MATH-500 accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle("1,000 training steps, one seed", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
