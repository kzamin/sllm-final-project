"""Experiment 6 tables, confidence intervals, checks and the size figure.

    SLLM_LOCAL=<writable dir> python -m scripts.exp06_results \
        --config configs/exp06.yaml --out user/experiments/exp_6

Reads the 1,000-problem models and the untuned student from experiment 6 and the
100, 250 and 500 models from experiment 5. Writes results.json and
accuracy_vs_problems.{png,pdf}. Safe to run while jobs are still going. Anything
that trips a plan stop rule is listed under "flags" and printed.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

from scripts.exp04_results import read_json
from sllm.config import load_config
from sllm.data import read_jsonl
from sllm.storage import Storage

SIZES = (100, 250, 500, 1000)
PROMPTS = (("fs", "four-shot"), ("2s", "two-shot"), ("zs", "zero-shot"))
MODELS = (("untuned", "Untuned"), ("wc", "WC trained"), ("se", "SE trained"))


def eval_job(model: str, size: int, prompt: str) -> str:
    """The untuned student is the experiment 6 rerun at every size."""
    if model == "untuned":
        return f"e6_eval_untuned_{prompt}"
    exp = "e6" if size == 1000 else "e5"
    return f"{exp}_eval_{model}_{size}_s0_{prompt}"


def train_job(model: str, size: int) -> str:
    return f"{'e6' if size == 1000 else 'e5'}_train_{model}_{size}_s0"


def bootstrap_ci(correct: list[int], resamples: int = 10000, seed: int = 0) -> tuple[float, float]:
    """95% percentile interval for accuracy (%), resampling test problems."""
    import numpy as np

    values = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(resamples, len(values)))
    low, high = np.percentile(values[index].mean(axis=1), [2.5, 97.5])
    return 100 * float(low), 100 * float(high)


def paired(a: dict[str, int], b: dict[str, int]) -> dict:
    """Problems solved by only one model, with the exact two-sided McNemar p."""
    if set(a) != set(b):
        raise ValueError("the two evals cover different problems")
    only_a = sum(a[i] and not b[i] for i in a)
    only_b = sum(b[i] and not a[i] for i in a)
    n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n) if n else 1.0
    return {"only_first": only_a, "only_second": only_b, "p": p}


def load_eval(storage: Storage, job: str) -> list[dict]:
    rows = []
    for name in storage.list(f"runs/{job}"):
        if name.startswith("shard_") and name.endswith(".jsonl"):
            storage.pull(f"runs/{job}/{name}")
            rows += read_jsonl(storage.local_path(f"runs/{job}/{name}"))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    result: dict = {"data": {}, "train": {}, "eval": {}, "paired": [], "flags": []}
    flags = result["flags"]

    for size in SIZES:
        exp = "e6" if size == 1000 else "e5"
        for arm in ("wc", "se"):
            if stats := read_json(storage, f"runs/{exp}_sft_{arm}_{size}/stats.json"):
                result["data"][f"{arm}_{size}"] = stats
            train = train_job(arm, size)
            if storage.exists(f"runs/{train}/DONE"):
                manifest = read_json(storage, f"runs/{train}/manifest.json")
                rows = manifest["rows"]
                batch = manifest["config"]["per_device_batch_size"] * manifest["config"]["grad_accum"] \
                    if "config" in manifest else 16
                result["train"][f"{arm}_{size}"] = {
                    "job": train, **manifest, "passes": manifest["steps"] * batch / rows}
                if manifest["steps"] != 1000 or manifest["resumed_from_step"] != 0:
                    flags.append(f"{train}: steps={manifest['steps']} "
                                 f"resumed_from_step={manifest['resumed_from_step']}")

    correct: dict[str, dict[str, int]] = {}
    for size in SIZES:
        for prompt, _ in PROMPTS:
            if size != 1000 and prompt != "fs":
                continue
            for model, _ in MODELS:
                job = eval_job(model, size, prompt)
                if job in result["eval"] or not storage.exists(f"runs/{job}/DONE"):
                    continue
                rows = load_eval(storage, job)
                correct[job] = {r["id"]: int(bool(r["correct"])) for r in rows}
                if len(rows) != 500 or len(correct[job]) != 500:
                    flags.append(f"{job}: n={len(rows)}, unique problems={len(correct[job])}")
                values = list(correct[job].values())
                low, high = bootstrap_ci(values)
                result["eval"][job] = {
                    "n": len(rows), "correct": sum(values),
                    "accuracy": 100 * sum(values) / len(values),
                    "ci_low": low, "ci_high": high,
                    "no_boxed": 100 * sum(r["pred"] is None for r in rows) / len(rows),
                }
            for first, second in (("wc", "se"), ("wc", "untuned"), ("se", "untuned")):
                a, b = eval_job(first, size, prompt), eval_job(second, size, prompt)
                if a in correct and b in correct:
                    result["paired"].append({"size": size, "prompt": prompt, "first": first,
                                             "second": second, **paired(correct[a], correct[b])})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, out / "accuracy_vs_problems")

    for size in sorted(SIZES, reverse=True):
        for prompt, title in PROMPTS:
            if size != 1000 and prompt != "fs":
                continue
            print(f"\n{size} problems, {title}")
            for model, label in MODELS:
                score = result["eval"].get(eval_job(model, size, prompt))
                print(f"  {label:<11}" + (
                    f"{score['accuracy']:5.1f}  [{score['ci_low']:.1f}, {score['ci_high']:.1f}]"
                    f"  no_boxed={score['no_boxed']:.1f} n={score['n']}" if score else "  pending"))
    print()
    for row in result["paired"]:
        print(row)
    for key, row in result["train"].items():
        print(key, f"rows={row['rows']} passes={row['passes']:.2f} steps={row['steps']} "
                   f"resumed_from={row['resumed_from_step']} final_loss={row.get('final_loss')}")
    print("flags:", flags or "none")


def plot(result: dict, stem: Path) -> None:
    """Four-shot accuracy against training problems: WC, SE and the untuned student."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    series = {
        arm: {s: result["eval"][eval_job(arm, s, "fs")]["accuracy"]
              for s in SIZES if eval_job(arm, s, "fs") in result["eval"]}
        for arm in ("wc", "se")
    }
    for arm, label, color, marker in (
        ("wc", "WC trained", "#0072B2", "o"), ("se", "SE trained", "#D55E00", "s")):
        xs = sorted(series[arm])
        ax.plot(xs, [series[arm][x] for x in xs], color=color, marker=marker,
                markersize=8, linewidth=2, label=label)
        other = series["se" if arm == "wc" else "wc"]
        for x in xs:
            # Put each value on the side away from the other line.
            value, rival = series[arm][x], other.get(x, float("-inf"))
            above = value > rival or (value == rival and arm == "wc")
            ax.annotate(f"{value:.1f}", (x, value), textcoords="offset points",
                        xytext=(0, 9 if above else -15), ha="center", fontsize=9, color="black")
    untuned = result["eval"].get("e6_eval_untuned_fs")
    if untuned:
        ax.axhline(untuned["accuracy"], color="#555555", linestyle="--", linewidth=1.5, label="Untuned")
        ax.annotate(f"untuned {untuned['accuracy']:.1f}", (750, untuned["accuracy"]),
                    textcoords="offset points", xytext=(0, -13), ha="center", fontsize=9, color="black")
    top = max([v for s in series.values() for v in s.values()] + [30])
    ax.set(xlabel="training problems", ylabel="MATH-500 accuracy (%), four-shot",
           xticks=SIZES, xlim=(40, 1060), ylim=(0, top + 6))
    ax.set_xticklabels([f"{s:,}" for s in SIZES])
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
