"""Experiment 13: GPU gap-check analysis (13.2 length cap 2048 & 13.1 paper learning rate 1e-6).

    SLLM_LOCAL=<writable dir> python -m scripts.exp13_results \
        --config configs/exp13.yaml --out user/experiments/exp_13

Applies the pre-registered decision rules in user/experiments/exp_11_13/exp_13_plan.md:
  - 13.2 (max_tokens=2048 vs 1024 on MATH-500 4-shot): paired McNemar & bootstrap CI per arm.
  - 13.1 (lr=1e-6 vs 1e-5 4-seed arms on MATH-500 & MATH-2500, 4-shot & 0-shot): paired McNemar,
    bootstrap CI, and the LR confound / undertrained / robust-to-LR rule.
Safe to run while jobs are in flight: unfinished jobs are skipped cleanly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.exp06_results import load_eval, paired
from scripts.exp11_results import m2000_job, m500_job
from sllm.config import load_config
from sllm.data import read_jsonl
from sllm.storage import Storage

SEEDS_1E5 = (0, 1, 2, 3)


def _load_by_id(storage: Storage, job: str) -> dict[str, dict] | None:
    if not storage.exists(f"runs/{job}/DONE"):
        return None
    rows = load_eval(storage, job)
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise RuntimeError(f"{job}: duplicate problem ids ({len(rows)} rows, {len(by_id)} unique)")
    return by_id


def _stats(by_id: dict[str, dict]) -> dict[str, Any]:
    n = len(by_id)
    if not n:
        return {"n": 0, "acc": None, "no_boxed": None, "length_rate": None}
    corr = sum(bool(r["correct"]) for r in by_id.values())
    no_b = sum(r.get("pred") is None for r in by_id.values())
    leng = sum(r.get("finish_reason") == "length" for r in by_id.values())
    return {
        "n": n,
        "correct": corr,
        "acc": 100.0 * corr / n,
        "no_boxed": 100.0 * no_b / n,
        "length_rate": 100.0 * leng / n,
    }


def _paired_bootstrap_diff(
    a: dict[str, int], b: dict[str, int], resamples: int = 10000, seed: int = 0
) -> dict[str, Any]:
    import numpy as np

    ids = sorted(set(a) & set(b))
    va = np.asarray([a[i] for i in ids], dtype=float)
    vb = np.asarray([b[i] for i in ids], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(resamples, len(ids)))
    diffs = 100.0 * (va[idx].mean(axis=1) - vb[idx].mean(axis=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    mc = paired({i: a[i] for i in ids}, {i: b[i] for i in ids})
    return {
        "n_common": len(ids),
        "diff": 100.0 * float(va.mean() - vb.mean()),
        "ci": [float(lo), float(hi)],
        **mc,
    }


def compute_tok2048(storage: Storage, resamples: int = 10000) -> dict[str, Any]:
    pairs = (
        ("untuned", "e6_eval_untuned_fs", "e13_eval_untuned_tok2048_fs"),
        ("wc_s0", "e6_eval_wc_1000_s0_fs", "e13_eval_wc_s0_tok2048_fs"),
        ("se_s0", "e6_eval_se_1000_s0_fs", "e13_eval_se_s0_tok2048_fs"),
    )
    arms: dict[str, Any] = {}
    for label, j1024, j2048 in pairs:
        r1024 = _load_by_id(storage, j1024)
        r2048 = _load_by_id(storage, j2048)
        if not r1024 and not r2048:
            continue
        entry: dict[str, Any] = {
            "tok1024": _stats(r1024) if r1024 else None,
            "tok2048": _stats(r2048) if r2048 else None,
        }
        if r1024 and r2048:
            a = {i: int(bool(r["correct"])) for i, r in r2048.items()}
            b = {i: int(bool(r["correct"])) for i, r in r1024.items()}
            entry["gain_2048_minus_1024"] = _paired_bootstrap_diff(a, b, resamples=resamples)
        arms[label] = entry

    verdict = "pending"
    wc = arms.get("wc_s0", {}).get("gain_2048_minus_1024")
    se = arms.get("se_s0", {}).get("gain_2048_minus_1024")
    if wc and se:
        asym = wc["diff"] - se["diff"]
        if asym >= 2.0 and wc["p"] < 0.05:
            verdict = "1,024-token cap asymmetrically penalized WC"
        else:
            verdict = "1,024-token cap did not change the WC vs SE comparison"
    return {"arms": arms, "verdict": verdict}


def compute_lr1e6(storage: Storage, resamples: int = 10000) -> dict[str, Any]:
    m500_ids: set[str] = set()
    if storage.exists("data/math500.jsonl"):
        m500_ids = {r["id"] for r in read_jsonl(storage.ensure_local("data/math500.jsonl"))}

    train_meta: dict[str, Any] = {}
    for arm in ("wc", "se"):
        job = f"e13_train_{arm}_1000_lr1e6_s0"
        if storage.exists(f"runs/{job}/manifest.json"):
            storage.pull(f"runs/{job}/manifest.json")
            mf = json.loads(storage.local_path(f"runs/{job}/manifest.json").read_text(encoding="utf-8"))
            train_meta[arm] = {
                k: mf.get(k) for k in ("steps", "rows", "final_loss", "training_seconds", "resumed_from_step")
            }

    prompts_out: dict[str, Any] = {}
    for prompt in ("fs", "zs"):
        lr1e6_2500 = {arm: _load_by_id(storage, f"e13_eval_{arm}_lr1e6_m2500_{prompt}") for arm in ("wc", "se")}
        # Load reference lr=1e-5 4-seed arms (both MATH-500 and MATH-2500)
        ref_500: dict[str, list[float]] = {"wc": [], "se": []}
        ref_2500: dict[str, list[float]] = {"wc": [], "se": []}
        for arm in ("wc", "se"):
            for s in SEEDS_1E5:
                r500 = _load_by_id(storage, m500_job(arm, s, prompt))
                r2000 = _load_by_id(storage, m2000_job(arm, s, prompt))
                if r500:
                    ref_500[arm].append(_stats(r500)["acc"])
                if r500 and r2000:
                    ref_2500[arm].append(_stats({**r500, **r2000})["acc"])

        splits: dict[str, Any] = {}
        for split_name in ("math500", "math2500"):
            arm_evals: dict[str, dict[str, dict] | None] = {}
            for arm in ("wc", "se"):
                full = lr1e6_2500[arm]
                if full is None:
                    arm_evals[arm] = None
                elif split_name == "math500":
                    arm_evals[arm] = {i: r for i, r in full.items() if i in m500_ids} if m500_ids else None
                else:
                    arm_evals[arm] = full
            ref_runs = ref_500 if split_name == "math500" else ref_2500
            block: dict[str, Any] = {
                "wc_lr1e6": _stats(arm_evals["wc"]) if arm_evals["wc"] else None,
                "se_lr1e6": _stats(arm_evals["se"]) if arm_evals["se"] else None,
                "wc_lr1e5_runs": ref_runs["wc"],
                "se_lr1e5_runs": ref_runs["se"],
                "wc_lr1e5_mean": sum(ref_runs["wc"]) / len(ref_runs["wc"]) if ref_runs["wc"] else None,
                "se_lr1e5_mean": sum(ref_runs["se"]) / len(ref_runs["se"]) if ref_runs["se"] else None,
            }
            if arm_evals["wc"] and arm_evals["se"]:
                a = {i: int(bool(r["correct"])) for i, r in arm_evals["wc"].items()}
                b = {i: int(bool(r["correct"])) for i, r in arm_evals["se"].items()}
                block["wc_minus_se_lr1e6"] = _paired_bootstrap_diff(a, b, resamples=resamples)
            splits[split_name] = block

        # Pre-registered decision rule on MATH-2500 four-shot (fallback to MATH-500 if 2500 ref pending)
        verdict = "pending"
        sp = splits["math2500"] if splits["math2500"]["se_lr1e5_runs"] else splits["math500"]
        if sp["wc_lr1e6"] and sp["se_lr1e6"] and sp["wc_lr1e5_runs"] and sp["se_lr1e5_runs"]:
            wc_acc = sp["wc_lr1e6"]["acc"]
            se_acc = sp["se_lr1e6"]["acc"]
            wc_m = sp["wc_lr1e5_mean"]
            se_m = sp["se_lr1e5_mean"]
            se_max = max(sp["se_lr1e5_runs"])
            diff_blk = sp["wc_minus_se_lr1e6"]
            if se_acc >= se_max + 1.5 and (wc_acc <= se_acc or diff_blk["p"] < 0.05):
                verdict = "LR confound detected"
            elif (wc_m - wc_acc) >= 2.0 and (se_m - se_acc) >= 2.0:
                verdict = "undertrained at 1,000 steps"
            else:
                verdict = "robust to LR"
        prompts_out[prompt] = {"splits": splits, "verdict": verdict}

    return {"train": train_meta, "prompts": prompts_out}


def render_tables_md(res: dict[str, Any]) -> str:
    def f(x, nd=1):
        return "-" if x is None else f"{x:.{nd}f}"

    lines = ["### 13.2 Length-Cap Check (`max_tokens=2048` vs `1024`, MATH-500 4-shot)\n"]
    lines.append("| Model | 1,024 Acc (%) | 2,048 Acc (%) | Gain [95% CI] | McNemar p | 1,024 Length % -> 2,048 Length % |")
    lines.append("|---|---:|---:|---|---:|---|")
    for label, entry in res["tok2048"]["arms"].items():
        a1 = entry.get("tok1024") or {}
        a2 = entry.get("tok2048") or {}
        g = entry.get("gain_2048_minus_1024")
        g_str = f"{g['diff']:+.1f} [{g['ci'][0]:+.1f}, {g['ci'][1]:+.1f}]" if g else "-"
        p_str = f"{g['p']:.3f}" if g else "-"
        lines.append(
            f"| {label} | {f(a1.get('acc'))} | {f(a2.get('acc'))} | {g_str} | {p_str} "
            f"| {f(a1.get('length_rate'))}% -> {f(a2.get('length_rate'))}% |"
        )
    lines.append(f"\nVerdict (13.2): **{res['tok2048']['verdict']}**\n")

    lines.append("\n### 13.1 Paper Learning Rate (`lr=1e-6`, 1,000 steps) vs `lr=1e-5` (4 seeds)\n")
    lines.append("| Prompt | Split | WC (1e-5 mean) | SE (1e-5 mean) | WC (1e-6) | SE (1e-6) | WC-SE (1e-6) [95% CI] | McNemar p | Verdict |")
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---|")
    for prompt, pblk in res["lr1e6"]["prompts"].items():
        for split_name in ("math500", "math2500"):
            sp = pblk["splits"][split_name]
            d = sp.get("wc_minus_se_lr1e6")
            d_str = f"{d['diff']:+.1f} [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]" if d else "-"
            p_str = f"{d['p']:.3f}" if d else "-"
            lines.append(
                f"| {prompt} | {split_name} | {f(sp['wc_lr1e5_mean'])} | {f(sp['se_lr1e5_mean'])} "
                f"| {f((sp['wc_lr1e6'] or {}).get('acc'))} | {f((sp['se_lr1e6'] or {}).get('acc'))} "
                f"| {d_str} | {p_str} | {pblk['verdict']} |"
            )
    return "\n".join(lines) + "\n"


def plot_checks(res: dict[str, Any], stem: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    fig.patch.set_facecolor("white")

    # Panel A: 1024 vs 2048
    arms = list(res["tok2048"]["arms"].items())
    if arms:
        xs = list(range(len(arms)))
        w = 0.34
        y1 = [(e.get("tok1024") or {}).get("acc") or 0.0 for _, e in arms]
        y2 = [(e.get("tok2048") or {}).get("acc") or 0.0 for _, e in arms]
        ax1.bar([x - w / 2 for x in xs], y1, width=w, color="#888888", label="max_tokens=1024")
        ax1.bar([x + w / 2 for x in xs], y2, width=w, color="#111111", label="max_tokens=2048")
        ax1.set_xticks(xs)
        ax1.set_xticklabels([k for k, _ in arms], fontsize=9)
        ax1.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax1.set_ylabel("MATH-500 4-shot accuracy (%)")
    ax1.set_title("A. Length-cap check (1,024 vs 2,048)", fontsize=10)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: lr=1e-5 vs lr=1e-6 on MATH-2500 (4s & 0s)
    labels, wc_vals, se_vals = [], [], []
    for prompt, tag in (("fs", "4-shot"), ("zs", "0-shot")):
        sp = res["lr1e6"]["prompts"][prompt]["splits"]["math2500"]
        if sp["wc_lr1e5_mean"] is not None or sp["se_lr1e5_mean"] is not None:
            labels.append(f"{tag}\nlr=1e-5")
            wc_vals.append(sp["wc_lr1e5_mean"] or 0.0)
            se_vals.append(sp["se_lr1e5_mean"] or 0.0)
        if sp["wc_lr1e6"] or sp["se_lr1e6"]:
            labels.append(f"{tag}\nlr=1e-6")
            wc_vals.append((sp["wc_lr1e6"] or {}).get("acc") or 0.0)
            se_vals.append((sp["se_lr1e6"] or {}).get("acc") or 0.0)
    if labels:
        xs = list(range(len(labels)))
        w = 0.34
        ax2.bar([x - w / 2 for x in xs], wc_vals, width=w, color="#0072B2", label="WC")
        ax2.bar([x + w / 2 for x in xs], se_vals, width=w, color="#D55E00", label="SE")
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels, fontsize=8.5)
        ax2.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax2.set_ylabel("MATH-2500 accuracy (%)")
    ax2.set_title("B. Learning-rate sensitivity (1e-5 vs 1e-6)", fontsize=10)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Experiment 13 methodology gap checks")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    res = {
        "tok2048": compute_tok2048(storage, resamples=args.resamples),
        "lr1e6": compute_lr1e6(storage, resamples=args.resamples),
    }
    md = render_tables_md(res)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (out / "tables.md").write_text(md, encoding="utf-8")
    plot_checks(res, out / "exp13_checks")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
