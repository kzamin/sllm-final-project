"""Experiment 11: MATH-2500 (MATH-500 + 2,000 new disjoint MATH test problems) evaluation analysis.

    SLLM_LOCAL=<writable dir> python -m scripts.exp11_results \
        --config configs/exp11.yaml --out user/experiments/exp_11

Merges existing MATH-500 evals (Exps 6/7/9 + e11_eval_{wc,se}_s3_m500_zs) with the new
e11_eval_*_m2000_* evals to report MATH-500, MATH-2000 (new), and MATH-2500 (combined) side by
side, with two-level bootstrap 95% CIs, per-level L1-L5 accuracy breakdown, Exp 9 controls on
MATH-2500, contamination summary, and a slide-ready figure. Safe to run while jobs are in flight.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.exp06_results import load_eval, paired
from scripts.exp07_results import eval_job as exp7_eval_job
from scripts.exp07_results import two_level_bootstrap, verdict
from sllm.config import load_config
from sllm.data import read_jsonl
from sllm.storage import Storage

SEEDS = (0, 1, 2, 3)
PROMPTS = (("fs", "four-shot"), ("zs", "zero-shot"), ("os", "one-shot"))
LEVELS = ("Level 1", "Level 2", "Level 3", "Level 4", "Level 5")


def m500_job(arm: str, seed: int, prompt: str) -> str:
    if arm == "untuned":
        return "e7_eval_untuned_os" if prompt == "os" else f"e6_eval_untuned_{prompt}"
    if seed < 3:
        return exp7_eval_job(arm, seed, prompt)
    if prompt == "zs":
        return f"e11_eval_{arm}_s3_m500_zs"
    return f"e9_eval_{arm}_s3_final_{prompt}"


def m2000_job(arm: str, seed: int, prompt: str) -> str:
    if arm == "untuned":
        return f"e11_eval_untuned_m2000_{prompt}"
    return f"e11_eval_{arm}_s{seed}_m2000_{prompt}"


def _load_by_id(storage: Storage, job: str) -> dict[str, dict] | None:
    if not storage.exists(f"runs/{job}/DONE"):
        return None
    rows = load_eval(storage, job)
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise RuntimeError(f"{job}: duplicate problem ids ({len(rows)} rows, {len(by_id)} unique)")
    return by_id


def _metrics(by_id: dict[str, dict]) -> dict[str, Any]:
    n = len(by_id)
    if not n:
        return {"n": 0, "acc": None, "no_boxed": None, "length_rate": None}
    correct = sum(bool(r["correct"]) for r in by_id.values())
    no_boxed = sum(r.get("pred") is None for r in by_id.values())
    length = sum(r.get("finish_reason") == "length" for r in by_id.values())
    return {
        "n": n,
        "correct": correct,
        "acc": 100.0 * correct / n,
        "no_boxed": 100.0 * no_boxed / n,
        "length_rate": 100.0 * length / n,
    }


def _level_breakdown(
    runs: list[dict[str, dict]],
    level_by_id: dict[str, str],
) -> dict[str, float | None]:
    if not runs:
        return {lv: None for lv in LEVELS}
    out: dict[str, float | None] = {}
    for lv in LEVELS:
        accs = []
        for by_id in runs:
            rows = [r for pid, r in by_id.items() if level_by_id.get(pid) == lv]
            if rows:
                accs.append(100.0 * sum(bool(r["correct"]) for r in rows) / len(rows))
        out[lv] = sum(accs) / len(accs) if accs else None
    return out


def compute_results(storage: Storage, resamples: int = 10000) -> dict[str, Any]:
    level_by_id: dict[str, str] = {}
    for rel in ("data/math500.jsonl", "data/math_test2000.jsonl"):
        if storage.exists(rel):
            for row in read_jsonl(storage.ensure_local(rel)):
                lv = row.get("level", "")
                level_by_id[row["id"]] = lv if isinstance(lv, str) else f"Level {lv}"

    res: dict[str, Any] = {"main": {}, "controls": {}, "contamination": {}, "flags": []}
    flags = res["flags"]

    for prompt, _ in PROMPTS:
        prompt_block: dict[str, Any] = {}
        for split_name in ("math500", "math2000_new", "math2500"):
            arm_rows: dict[str, list[tuple[int, dict[str, dict]]]] = {"untuned": [], "wc": [], "se": []}
            for arm in ("untuned", "wc", "se"):
                seeds = (0,) if arm == "untuned" else SEEDS
                for s in seeds:
                    r500 = _load_by_id(storage, m500_job(arm, s, prompt))
                    r2000 = _load_by_id(storage, m2000_job(arm, s, prompt))
                    if split_name == "math500":
                        chosen = r500
                    elif split_name == "math2000_new":
                        chosen = r2000
                    else:
                        if r500 is not None and r2000 is not None:
                            overlap = set(r500) & set(r2000)
                            if overlap:
                                flags.append(f"{arm}_s{s}_{prompt}: {len(overlap)} overlapping ids between m500 and m2000")
                            chosen = {**r500, **r2000}
                        else:
                            chosen = None
                    if chosen is not None:
                        arm_rows[arm].append((s, chosen))

            split_block: dict[str, Any] = {}
            for arm in ("untuned", "wc", "se"):
                entries = arm_rows[arm]
                ms = [_metrics(by_id) for _, by_id in entries]
                accs = [m["acc"] for m in ms if m["acc"] is not None]
                split_block[arm] = {
                    "seeds": [s for s, _ in entries],
                    "per_run": accs,
                    "mean": sum(accs) / len(accs) if accs else None,
                    "n_problems": ms[0]["n"] if ms else 0,
                    "no_boxed": sum(m["no_boxed"] for m in ms) / len(ms) if ms else None,
                    "length_rate": sum(m["length_rate"] for m in ms) / len(ms) if ms else None,
                    "by_level": _level_breakdown([by_id for _, by_id in entries], level_by_id),
                }

            for first, second in (("wc", "se"), ("wc", "untuned"), ("se", "untuned")):
                if arm_rows[first] and arm_rows[second]:
                    common = sorted(
                        set.intersection(
                            *[set(by_id) for _, by_id in arm_rows[first] + arm_rows[second]]
                        )
                    )
                    if common:
                        a_vecs = [[int(bool(by_id[i]["correct"])) for i in common] for _, by_id in arm_rows[first]]
                        b_vecs = [[int(bool(by_id[i]["correct"])) for i in common] for _, by_id in arm_rows[second]]
                        point, lo, hi = two_level_bootstrap(a_vecs, b_vecs, resamples=resamples)
                        need_a = 1 if first == "untuned" else 4
                        need_b = 1 if second == "untuned" else 4
                        complete = len(arm_rows[first]) == need_a and len(arm_rows[second]) == need_b
                        split_block[f"{first}_minus_{second}"] = {
                            "n_common": len(common),
                            "diff": point,
                            "ci": [lo, hi],
                            **verdict(split_block[first]["per_run"], split_block[second]["per_run"], lo, hi),
                            "complete": complete,
                        }
            prompt_block[split_name] = split_block
        res["main"][prompt] = prompt_block

    # Exp 9 controls on MATH-2500 four-shot
    control_specs = (
        ("wc_k7", "e9_eval_wc_k7_final_fs", "e11_eval_wc_k7_m2000_fs"),
        ("se_k4", "e9_eval_se_k4_final_fs", "e11_eval_se_k4_m2000_fs"),
        ("wc_s3_step200", "e9_eval_wc_s3_200_fs", "e11_eval_wc_s3_200_m2000_fs"),
        ("se_s3_step400", "e9_eval_se_s3_400_fs", "e11_eval_se_s3_400_m2000_fs"),
    )
    ctrl_combined: dict[str, dict[str, dict]] = {}
    for label, j500, j2000 in control_specs:
        r500, r2000 = _load_by_id(storage, j500), _load_by_id(storage, j2000)
        if r500 and r2000:
            comb = {**r500, **r2000}
            ctrl_combined[label] = comb
            res["controls"][label] = {
                "math500": _metrics(r500),
                "math2000_new": _metrics(r2000),
                "math2500": _metrics(comb),
                "by_level": _level_breakdown([comb], level_by_id),
            }
    if "wc_s3_step200" in ctrl_combined and "se_s3_step400" in ctrl_combined:
        a = {i: int(bool(r["correct"])) for i, r in ctrl_combined["wc_s3_step200"].items()}
        b = {i: int(bool(r["correct"])) for i, r in ctrl_combined["se_s3_step400"].items()}
        if set(a) == set(b):
            res["controls"]["val_selected_s3_mcnemar"] = {
                "diff": _metrics(ctrl_combined["wc_s3_step200"])["acc"] - _metrics(ctrl_combined["se_s3_step400"])["acc"],
                **paired(a, b),
            }

    # Apply pre-registered rules for wc_k7 and se_k4 on MATH-2500 4s
    fs2500 = res["main"].get("fs", {}).get("math2500", {})
    wc_runs = fs2500.get("wc", {}).get("per_run", [])
    se_runs = fs2500.get("se", {}).get("per_run", [])
    if "wc_k7" in res["controls"] and wc_runs and se_runs:
        acc = res["controls"]["wc_k7"]["math2500"]["acc"]
        res["controls"]["wc_k7"]["verdict"] = (
            "paper pattern reproduced" if acc < min(se_runs) and acc < min(wc_runs)
            else "reversed" if acc > max(se_runs)
            else "not established"
        )
    if "se_k4" in res["controls"] and se_runs:
        acc = res["controls"]["se_k4"]["math2500"]["acc"]
        res["controls"]["se_k4"]["verdict"] = (
            "GPU-hour matching widens WC lead" if acc < min(se_runs) else "no measurable change"
        )

    # Contamination probes on MATH-2500
    for tag, job in (("t_small_0.8b", "e11_contam_t_small_m2500"), ("wc_2b", "e11_contam_wc_m2500")):
        if storage.exists(f"runs/{job}/DONE"):
            storage.pull(f"runs/{job}/manifest.json")
            mf = json.loads(storage.local_path(f"runs/{job}/manifest.json").read_text(encoding="utf-8"))
            rate = 100.0 * float(mf.get("match_rate", 0.0))
            res["contamination"][tag] = {"n": mf.get("n_samples"), "match_rate_pct": rate}
            if tag == "t_small_0.8b" and rate > 5.0:
                flags.append(f"contamination match rate on untuned 0.8B exceeds 5%: {rate:.2f}%")

    return res


def plot_slide(res: dict[str, Any], stem: Path) -> None:
    """Two-panel slide figure: (A) MATH-500 vs MATH-2500 WC-SE diff with 95% CIs; (B) MATH-2500 by level."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    fig.patch.set_facecolor("white")

    # Panel A: WC - SE gap & 95% CI across prompts and test-set sizes
    labels, diffs, lo_err, hi_err, colors = [], [], [], [], []
    for prompt, title in (("fs", "4-shot"), ("zs", "0-shot"), ("os", "1-shot")):
        for split, stag, col in (("math500", "500", "#777777"), ("math2500", "2,500", "#000000")):
            d = res["main"].get(prompt, {}).get(split, {}).get("wc_minus_se")
            if d:
                labels.append(f"{title}\n(n={stag})")
                diffs.append(d["diff"])
                lo_err.append(d["diff"] - d["ci"][0])
                hi_err.append(d["ci"][1] - d["diff"])
                colors.append(col)
    if labels:
        xs = list(range(len(labels)))
        ax1.axhline(0, color="#000000", linewidth=0.9, linestyle="--")
        for x, y, le, he, col in zip(xs, diffs, lo_err, hi_err, colors):
            ax1.errorbar(x, y, yerr=[[le], [he]], fmt="o", color=col, capsize=4, markersize=6, linewidth=1.6)
            ax1.annotate(f"{y:+.1f}", (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
        ax1.set_xticks(xs)
        ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("WC - SE accuracy (points)")
    ax1.set_title("A. Effect size and 95% CI (n=500 vs n=2,500)", fontsize=10)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: MATH-2500 four-shot accuracy by MATH difficulty level
    fs2500 = res["main"].get("fs", {}).get("math2500", {})
    xs = list(range(len(LEVELS)))
    for arm, label, col, marker in (
        ("wc", "WC trained (4 seeds)", "#0072B2", "o"),
        ("se", "SE trained (4 seeds)", "#D55E00", "s"),
        ("untuned", "Untuned 0.8B", "#555555", "^"),
    ):
        bl = fs2500.get(arm, {}).get("by_level", {})
        ys = [bl.get(lv) for lv in LEVELS]
        if any(y is not None for y in ys):
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            ax2.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=marker, linewidth=1.8, label=label)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"L{i}" for i in range(1, 6)], fontsize=9)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("B. MATH-2500 four-shot by difficulty level", fontsize=10)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", frameon=False, fontsize=8.5)

    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


def _fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.1f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Experiment 11 MATH-2500 evaluation results")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    res = compute_results(storage, resamples=args.resamples)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    plot_slide(res, out / "exp11_math2500")

    for prompt, title in PROMPTS:
        print(f"\n=== {title} ===")
        for split in ("math500", "math2000_new", "math2500"):
            b = res["main"][prompt][split]
            d = b.get("wc_minus_se")
            if not d:
                continue
            print(
                f"  {split:<12} untuned={_fmt(b['untuned']['mean'])}  "
                f"WC={_fmt(b['wc']['mean'])}  SE={_fmt(b['se']['mean'])}  "
                f"WC-SE={d['diff']:+.1f} [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]  -> {d['verdict']}"
            )
    if res["controls"]:
        print("\nControls (MATH-2500 4-shot):", json.dumps(res["controls"], indent=2))
    if res["contamination"]:
        print("\nContamination (MATH-2500):", json.dumps(res["contamination"], indent=2))
    print("\nflags:", res["flags"] or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
