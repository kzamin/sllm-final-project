"""Experiment 7: three-seed tables, decision rule, accuracy-vs-shots figure.

    SLLM_LOCAL=<writable dir> python -m scripts.exp07_results \
        --config configs/exp07.yaml --out user/experiments/exp_7

Reads the untuned student and the seed 0 models from experiment 6 (one-shot of
those comes from the e7_ jobs) and seeds 1 and 2 from experiment 7. Writes
results.json and accuracy_vs_shots.{png,pdf}. Safe to run while jobs are going.
Decision rule (fixed in the plan before any result), on one-shot MATH-500:
supported = 95% CI of the difference excludes 0 AND every seed of the better
model beats every score of the other. Anything else: not established.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.exp06_results import load_eval
from sllm.config import load_config
from sllm.storage import Storage

SEEDS = (0, 1, 2)
PROMPTS = (("os", "one-shot", 1), ("fs", "four-shot", 4), ("2s", "two-shot", 2), ("zs", "zero-shot", 0))
ARMS = (("untuned", "Untuned"), ("wc", "WC trained"), ("se", "SE trained"))
PAIRS = (("wc", "se"), ("wc", "untuned"), ("se", "untuned"))


def eval_job(arm: str, seed: int, prompt: str) -> str:
    """Experiment 6 scores are reused except one-shot, which is new for everyone."""
    if arm == "untuned":
        return f"e7_eval_untuned_os" if prompt == "os" else f"e6_eval_untuned_{prompt}"
    exp = "e7" if (seed > 0 or prompt == "os") else "e6"
    return f"{exp}_eval_{arm}_1000_s{seed}_{prompt}"


def train_job(arm: str, seed: int) -> str:
    return f"{'e6' if seed == 0 else 'e7'}_train_{arm}_1000_s{seed}"


def two_level_bootstrap(a: list[list[int]], b: list[list[int]], resamples: int = 10000,
                        seed: int = 0) -> tuple[float, float, float]:
    """Difference a - b in accuracy points: mean and 95% interval.

    Each draw resamples problems (the same ones for both arms) and then the runs
    inside each arm. An arm with one run (untuned) has nothing to resample there.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    n = len(a[0])
    idx = rng.integers(0, n, size=(resamples, n))

    def draw(runs: list[list[int]]) -> "np.ndarray":
        c = np.asarray(runs, dtype=float)                       # (k, n)
        per = np.stack([c[k][idx].mean(axis=1) for k in range(len(c))], axis=1)  # (R, k)
        pick = rng.integers(0, len(c), size=(resamples, len(c)))
        return np.take_along_axis(per, pick, axis=1).mean(axis=1)

    diff = 100 * (draw(a) - draw(b))
    low, high = np.percentile(diff, [2.5, 97.5])
    point = 100 * (np.mean(a) - np.mean(b))
    return float(point), float(low), float(high)


def verdict(a_runs: list[float], b_runs: list[float], low: float, high: float) -> dict:
    """The plan's rule, applied to the better arm. Ties in run scores do not count as beating."""
    first_better = sum(a_runs) / len(a_runs) >= sum(b_runs) / len(b_runs)
    better, worse = (a_runs, b_runs) if first_better else (b_runs, a_runs)
    ci_excludes_zero = low > 0 or high < 0
    all_beat = min(better) > max(worse)
    return {"better": "first" if first_better else "second", "ci_excludes_zero": ci_excludes_zero,
            "every_run_beats_every_run": all_beat,
            "verdict": "supported" if ci_excludes_zero and all_beat else "not established"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    result: dict = {"eval": {}, "summary": {}, "differences": {}, "train": {}, "flags": []}
    flags = result["flags"]
    correct: dict[str, list[int]] = {}

    for arm in ("wc", "se"):
        for seed in SEEDS:
            job = train_job(arm, seed)
            if storage.exists(f"runs/{job}/DONE"):
                m = json.loads(storage.local_path(f"runs/{job}/manifest.json").read_text()) \
                    if _pull(storage, f"runs/{job}/manifest.json") else {}
                result["train"][f"{arm}_s{seed}"] = {k: m.get(k) for k in
                                                    ("steps", "resumed_from_step", "final_loss", "rows")}
                if m and (m.get("steps") != 1000 or m.get("resumed_from_step") != 0):
                    flags.append(f"{job}: steps={m.get('steps')} resumed_from_step={m.get('resumed_from_step')}")

    for prompt, _, _ in PROMPTS:
        for arm, _ in ARMS:
            for seed in ((0,) if arm == "untuned" else SEEDS):
                job = eval_job(arm, seed, prompt)
                if job in result["eval"] or not storage.exists(f"runs/{job}/DONE"):
                    continue
                rows = load_eval(storage, job)
                by_id = {r["id"]: int(bool(r["correct"])) for r in rows}
                if len(rows) != 500 or len(by_id) != 500:
                    flags.append(f"{job}: n={len(rows)}, unique problems={len(by_id)}")
                ids = sorted(by_id)
                correct[job] = [by_id[i] for i in ids]
                result["eval"][job] = {
                    "arm": arm, "seed": seed, "prompt": prompt, "n": len(rows),
                    "correct": sum(by_id.values()), "accuracy": 100 * sum(by_id.values()) / len(by_id),
                    "no_boxed": 100 * sum(r["pred"] is None for r in rows) / len(rows)}

    for prompt, title, _ in PROMPTS:
        runs: dict[str, list[str]] = {}
        for arm, _ in ARMS:
            jobs = [eval_job(arm, s, prompt) for s in ((0,) if arm == "untuned" else SEEDS)]
            runs[arm] = [j for j in jobs if j in result["eval"]]
        stats = {}
        for arm, _ in ARMS:
            accs = [result["eval"][j]["accuracy"] for j in runs[arm]]
            if not accs:
                continue
            mean = sum(accs) / len(accs)
            sd = (sum((x - mean) ** 2 for x in accs) / (len(accs) - 1)) ** 0.5 if len(accs) > 1 else None
            stats[arm] = {"runs": len(accs), "mean": mean, "seed_sd": sd, "per_run": accs,
                          "no_boxed": sum(result["eval"][j]["no_boxed"] for j in runs[arm]) / len(accs)}
        result["summary"][prompt] = stats
        for first, second in PAIRS:
            if first in stats and second in stats and runs[first] and runs[second]:
                full = all(len(runs[x]) == (1 if x == "untuned" else 3) for x in (first, second))
                point, low, high = two_level_bootstrap([correct[j] for j in runs[first]],
                                                       [correct[j] for j in runs[second]])
                entry = {"first": first, "second": second, "diff": point, "ci_low": low, "ci_high": high,
                         "complete": full,
                         **verdict(stats[first]["per_run"], stats[second]["per_run"], low, high)}
                if not full:
                    entry["verdict"] = "pending (not all seeds finished)"
                result["differences"][f"{prompt}:{first}-{second}"] = entry

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, out / "accuracy_vs_shots")

    for prompt, title, _ in PROMPTS:
        print(f"\n{title}")
        for arm, label in ARMS:
            s = result["summary"][prompt].get(arm)
            if s:
                sd = f"{s['seed_sd']:.2f}" if s["seed_sd"] is not None else "-"
                runs = ", ".join(f"{x:.1f}" for x in s["per_run"])
                print(f"  {label:<11} mean {s['mean']:5.1f}  seed sd {sd:>5}  runs [{runs}]  "
                      f"no_boxed {s['no_boxed']:.1f}%")
            else:
                print(f"  {label:<11} pending")
        for key, d in result["differences"].items():
            if key.startswith(prompt + ":"):
                print(f"  {d['first']}-{d['second']}: {d['diff']:+.1f}  CI [{d['ci_low']:+.1f}, "
                      f"{d['ci_high']:+.1f}]  every run beats every run: {d['every_run_beats_every_run']}  "
                      f"-> {d['verdict']}")
    for key, t in result["train"].items():
        print(key, t)
    print("flags:", flags or "none")


def _pull(storage: Storage, rel: str) -> bool:
    try:
        storage.pull(rel)
        return storage.local_path(rel).exists()
    except Exception:
        return False


def plot(result: dict, stem: Path) -> None:
    """Accuracy against number of shots: arm means, seed points, one-shot highlighted."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"untuned": ("#555555", "^", "Untuned"), "wc": ("#0072B2", "o", "WC trained"),
              "se": ("#D55E00", "s", "SE trained")}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.axvspan(0.75, 1.25, color="#000000", alpha=0.06, linewidth=0)
    for arm, (color, marker, label) in colors.items():
        xs, ys = [], []
        for prompt, _, shots in PROMPTS:
            s = result["summary"].get(prompt, {}).get(arm)
            if not s:
                continue
            xs.append(shots)
            ys.append(s["mean"])
            ax.scatter([shots] * len(s["per_run"]), s["per_run"], color=color, marker=marker,
                       s=18, alpha=0.5, zorder=2)
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        ax.plot([xs[i] for i in order], [ys[i] for i in order], color=color, marker=marker,
                markersize=8, linewidth=2, label=label, zorder=3)
    ax.set(xlabel="shots in the prompt", ylabel="MATH-500 accuracy (%)", xticks=(0, 1, 2, 4), xlim=(-0.3, 4.3))
    ax.text(1, ax.get_ylim()[1], "headline", ha="center", va="top", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
