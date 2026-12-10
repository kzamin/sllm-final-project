"""Coverage and diversity of the training data, from the cached sample pools.

    SLLM_LOCAL=<writable dir> python -m scripts.data_metrics \
        --config configs/exp06.yaml --out user/experiments/exp_6

Definitions follow arXiv 2408.16737v2. coverage@k is pass@k (unbiased estimator
over all M samples of a problem), averaged over problems. diversity@k is the mean
number of unique correct solutions per problem (over all problems) among the first
k samples. The paper does not say what makes two solutions unique, so two rules
are reported: exact text (headline), and the ordered list of equations.
"Correct" is the training-data filter: right final answer and a normal stop.
Sizes are the first 100, 250, 500 and 1,000 problems of pilot1000. Writes
data_metrics.json and coverage_diversity.{png,pdf}. Needs no GPU.
"""
from __future__ import annotations

import argparse
import json
import re
from math import comb
from pathlib import Path

from sllm.build_sft import keep_row
from sllm.config import get_job, load_config
from sllm.data import read_jsonl
from sllm.storage import Storage

SIZES = (100, 250, 500, 1000)
ARMS = ("wc", "se")
# Samples per problem at matched sampling compute (SE, WC).
MATCHED = {"headline": {"se": 7, "wc": 29}, "low": {"se": 1, "wc": 4}}


def equation_key(text: str) -> str:
    """Ordered equation lines with spacing and prose removed; exact text if none."""
    found = []
    for line in text.splitlines():
        if "=" in line:
            math = re.findall(r"\$+([^$]*=[^$]*)\$+", line) or [line]
            found += [re.sub(r"\\[,;! ]|\\left|\\right|\\displaystyle|\s|[.,]$", "", m) for m in math]
    return "|".join(found) or text.strip()


def exact_key(text: str) -> str:
    return text.strip()


def pass_at_k(correct: int, total: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021) for one problem."""
    return 1.0 - comb(total - correct, k) / comb(total, k)


def unique_correct(samples: dict[int, dict], k: int, key) -> int:
    """Unique correct solutions among samples 0..k-1 of one problem."""
    return len({key(samples[i]["text"]) for i in range(k) if keep_row(samples[i])})


def curves(per_problem: list[dict[int, dict]], attempts: int) -> dict:
    """coverage@k and diversity@k for k = 1..attempts over the given problems."""
    n = len(per_problem)
    counts = [sum(keep_row(s[i]) for i in range(attempts)) for s in per_problem]
    ks = list(range(1, attempts + 1))
    return {
        "k": ks,
        "coverage": [sum(pass_at_k(c, attempts, k) for c in counts) / n for k in ks],
        "diversity_exact": [sum(unique_correct(s, k, exact_key) for s in per_problem) / n for k in ks],
        "diversity_equations": [
            sum(unique_correct(s, k, equation_key) for s in per_problem) / n for k in ks
        ],
    }


def load_pool(storage: Storage, pool: str) -> list[dict]:
    if not storage.exists(f"runs/{pool}/DONE"):
        raise SystemExit(f"{pool} has no DONE marker")
    names = [n for n in storage.list(f"runs/{pool}") if n.startswith("shard_") and n.endswith(".jsonl")]
    return [r for n in sorted(names) for r in read_jsonl(storage.ensure_local(f"runs/{pool}/{n}"))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    problems = read_jsonl(storage.ensure_local("data/pilot1000.jsonl"))
    params = cfg["flop_params_billion"]
    result: dict = {"matched": MATCHED, "params_billion": {a: params[a] for a in ARMS},
                    "pools": [], "rows": [], "paired": []}
    samples: dict[str, dict[str, dict[int, dict]]] = {}
    attempts: dict[str, int] = {}
    for arm in ARMS:
        job = get_job(cfg, f"e6_sft_{arm}_{max(SIZES)}")
        attempts[arm] = int(job["max_sample_idx"])
        samples[arm] = {row["id"]: {} for row in problems}
        for pool in job["pools"]:
            used = [r for r in load_pool(storage, pool)
                    if r["id"] in samples[arm] and r["sample_idx"] < attempts[arm]]
            for row in used:
                samples[arm][row["id"]][row["sample_idx"]] = row
            n_correct = sum(keep_row(r) for r in used)
            result["pools"].append({"arm": arm, "pool": pool, "samples": len(used),
                                    "correct": n_correct, "correct_rate": n_correct / len(used)})
    covered: dict[tuple[str, int], set[str]] = {}
    for size in SIZES:
        ids = [row["id"] for row in problems[:size]]
        for arm in ARMS:
            m = attempts[arm]
            short = [pid for pid in ids if len(samples[arm][pid]) != m]
            if short:
                raise SystemExit(f"{arm} {size}: {len(short)} problems without {m} samples")
            per_problem = [samples[arm][pid] for pid in ids]
            counts = [sum(keep_row(r) for r in s.values()) for s in per_problem]
            examples = sum(counts)
            run = f"e6_sft_{arm}_{size}" if size == 1000 else f"e5_sft_{arm}_{size}"
            stats = json.loads(storage.ensure_local(f"runs/{run}/stats.json").read_text())
            if examples != stats["n_examples"]:
                raise SystemExit(f"{arm} {size}: {examples} correct, {run} has {stats['n_examples']}")
            covered[arm, size] = {pid for pid, c in zip(ids, counts) if c}
            n_covered = len(covered[arm, size])
            curve = curves(per_problem, m)
            exact, equations = curve["diversity_exact"][-1], curve["diversity_equations"][-1]
            result["rows"].append({
                "size": size, "arm": arm, "samples_per_problem": m, "training_set": run,
                "correct": examples, "correct_rate": examples / (size * m),
                "covered": n_covered, "coverage": n_covered / size,
                # Same number of samples for both arms (SE's), ignoring compute.
                "coverage_at_7": curve["coverage"][6],
                "diversity_exact": exact, "diversity_equations": equations,
                "diversity_exact_covered": exact * size / n_covered,
                "diversity_equations_covered": equations * size / n_covered,
                "curve": curve,
            })
        wc, se = covered["wc", size], covered["se", size]
        result["paired"].append({"size": size, "both": len(wc & se), "wc_only": len(wc - se),
                                 "se_only": len(se - wc), "neither": size - len(wc | se)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(result, out / "coverage_diversity", max(SIZES))
    for row in result["pools"]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})
    for row in result["rows"]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items() if k != "curve"})
        for name, ks in MATCHED.items():
            i = ks[row["arm"]] - 1
            print(f"  matched {name}: k={i + 1} coverage={100 * row['curve']['coverage'][i]:.1f}%"
                  f" diversity={row['curve']['diversity_exact'][i]:.2f}")
    for row in result["paired"]:
        print(row)


def plot(result: dict, stem: Path, size: int) -> None:
    """coverage@k and diversity@k against sampling compute (k x parameters)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    panels = (("coverage", "Coverage@k", "problems with a correct solution (%)", 100, 85),
              ("diversity_exact", "Diversity@k", "unique correct solutions per problem", 1, 9.5))
    for ax, (metric, title, ylabel, scale, top) in zip(axes, panels):
        for arm, name, color, marker in (
            ("wc", "WC (2B generator)", "#0072B2", "o"), ("se", "SE (9B generator)", "#D55E00", "s")):
            row = next(r for r in result["rows"] if r["size"] == size and r["arm"] == arm)
            x = [k * result["params_billion"][arm] for k in row["curve"]["k"]]
            y = [scale * v for v in row["curve"][metric]]
            ax.plot(x, y, color=color, marker=marker, markersize=4, linewidth=2, label=name)
            for ks in result["matched"].values():
                i = ks[arm] - 1
                ax.plot(x[i], y[i], marker=marker, markersize=11, color=color,
                        markerfacecolor="none", markeredgewidth=1.8, linestyle="none")
                # WC runs above SE, so its labels go above and the SE labels below.
                offset = (-6, 10) if arm == "wc" else (6, -18)
                if arm == "se" and y[i] < 0.1 * top:
                    offset = (34, -6)  # too close to the axis to sit underneath
                ax.annotate(f"{arm.upper()} k={i + 1}", (x[i], y[i]), textcoords="offset points",
                            xytext=offset, ha="center", fontsize=9, color="black")
        ax.set(title=title, ylabel=ylabel, xlabel="sampling compute: k × parameters (billions)",
               xlim=(0, 63), ylim=(0, top))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"Training data, {size:,} problems (circled: compute-matched points)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
