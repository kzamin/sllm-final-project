"""Experiment 12: Part A (training optimization) and Part B (serving stories) tables & figures.

    SLLM_LOCAL=<writable dir> python -m scripts.exp12_results \
        --config configs/exp12_train.yaml --out user/experiments/exp_12

Safe to run while jobs are in flight: unfinished jobs are skipped cleanly. Reads Part A training
manifests & MATH-500 4-shot evals (e12_train_* / e12_eval_*) and Part B serving bench.jsonl files
(e12_serve_prefix, e12_serve_batchn, e12_serve_batched_tok). Writes results.json, tables.md, and
slide-ready black-on-white figures.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.exp06_results import load_eval, paired
from sllm.config import load_config
from sllm.data import read_jsonl
from sllm.storage import Storage

TRAIN_METHODS = (
    ("bf16_full", "BF16 Full FT (baseline)", "e12_train_bf16_full", "e12_eval_bf16_full_fs"),
    ("qlora_nf4", "QLoRA (4-bit NF4, r=16)", "e12_train_qlora_nf4", "e12_eval_qlora_nf4_fs"),
    ("lora_bf16", "BF16 LoRA (r=16)", "e12_train_lora_bf16", "e12_eval_lora_bf16_fs"),
    ("adamw8bit", "8-bit AdamW (Full FT)", "e12_train_adamw8bit", "e12_eval_adamw8bit_fs"),
    ("packed_fused", "Packing + Fused AdamW", "e12_train_packed_fused", "e12_eval_packed_fused_fs"),
)

SERVE_JOBS = (
    ("prefix", "S1: Prefix Caching (ON vs OFF)", "e12_serve_prefix"),
    ("batchn", "S2: Parallel Sampling (n > 1 vs n = 1)", "e12_serve_batchn"),
    ("batched_tok", "S3: max_num_batched_tokens Sweep", "e12_serve_batched_tok"),
)


def _pull_json(storage: Storage, rel: str) -> dict | None:
    if not storage.exists(rel):
        return None
    storage.pull(rel)
    return json.loads(storage.local_path(rel).read_text(encoding="utf-8"))


def _pull_jsonl(storage: Storage, rel: str) -> list[dict]:
    if not storage.exists(rel):
        return []
    storage.pull(rel)
    return read_jsonl(storage.local_path(rel))


def _load_eval_map(storage: Storage, job: str) -> dict[str, int] | None:
    if not storage.exists(f"runs/{job}/DONE"):
        return None
    rows = load_eval(storage, job)
    return {r["id"]: int(bool(r["correct"])) for r in rows}


def _mean(xs: list[float | None]) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def compute_part_a(storage: Storage) -> dict[str, Any]:
    untuned_map = _load_eval_map(storage, "e6_eval_untuned_fs")
    untuned_acc = 100.0 * sum(untuned_map.values()) / len(untuned_map) if untuned_map else 23.8

    eval_maps: dict[str, dict[str, int]] = {}
    rows: list[dict[str, Any]] = []
    for key, label, tr_job, ev_job in TRAIN_METHODS:
        mf = _pull_json(storage, f"runs/{tr_job}/manifest.json") if storage.exists(f"runs/{tr_job}/DONE") else None
        ev = _load_eval_map(storage, ev_job)
        if ev is not None:
            eval_maps[key] = ev
        if mf is None and ev is None:
            continue
        peak_gb = (mf.get("peak_gpu_memory_bytes") or 0) / (1024**3) if mf and mf.get("peak_gpu_memory_bytes") else None
        train_min = mf["training_seconds"] / 60.0 if mf and mf.get("training_seconds") else None
        acc = 100.0 * sum(ev.values()) / len(ev) if ev else None
        rows.append({
            "key": key,
            "label": label,
            "train_job": tr_job,
            "eval_job": ev_job,
            "training_mode": mf.get("training_mode", "full") if mf else None,
            "packing": mf.get("packing", False) if mf else None,
            "steps": mf.get("steps") if mf else None,
            "trainable_pct": mf.get("trainable_pct") if mf else None,
            "peak_vram_gb": peak_gb,
            "train_min": train_min,
            "seconds_per_step": mf.get("seconds_per_step") if mf else None,
            "tokens_per_second": mf.get("tokens_per_second") if mf else None,
            "final_loss": mf.get("final_loss") if mf else None,
            "math500_fs_acc": acc,
        })

    base = next((r for r in rows if r["key"] == "bf16_full"), None)
    base_ev = eval_maps.get("bf16_full")
    for r in rows:
        if base and base["train_min"] and r["train_min"]:
            r["speedup_vs_base"] = base["train_min"] / r["train_min"]
            r["wall_delta_pct"] = 100.0 * (r["train_min"] / base["train_min"] - 1.0)
            r["meaningful_speed_gain"] = r["wall_delta_pct"] <= -10.0
        else:
            r["speedup_vs_base"] = r["wall_delta_pct"] = r["meaningful_speed_gain"] = None
        if base and base["peak_vram_gb"] and r["peak_vram_gb"]:
            r["vram_delta_pct"] = 100.0 * (r["peak_vram_gb"] / base["peak_vram_gb"] - 1.0)
            r["meaningful_vram_gain"] = r["vram_delta_pct"] <= -15.0
        else:
            r["vram_delta_pct"] = r["meaningful_vram_gain"] = None

        if r["key"] == "bf16_full":
            r["acc_verdict"] = "baseline"
            r["mcnemar_vs_base"] = None
        elif base_ev and r["key"] in eval_maps and set(base_ev) == set(eval_maps[r["key"]]):
            mc = paired(eval_maps[r["key"]], base_ev)
            diff = r["math500_fs_acc"] - base["math500_fs_acc"]
            r["mcnemar_vs_base"] = {"diff": diff, **mc}
            if (diff <= -4.0 and mc["p"] < 0.05) or (r["math500_fs_acc"] < untuned_acc):
                r["acc_verdict"] = "quality degradation"
            else:
                r["acc_verdict"] = "no accuracy drop detected (±3-4 pt resolution)"
        else:
            r["mcnemar_vs_base"] = None
            r["acc_verdict"] = "pending"

    return {"untuned_fs_acc": untuned_acc, "methods": rows}


def compute_part_b(storage: Storage) -> dict[str, Any]:
    stories: dict[str, Any] = {}
    for skey, title, job in SERVE_JOBS:
        raw = _pull_jsonl(storage, f"runs/{job}/results/bench.jsonl")
        if not raw:
            stories[skey] = {"title": title, "job": job, "status": "pending", "rows": []}
            continue
        grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in raw:
            if r.get("mode") == "production":
                grouped[(str(r.get("model")), str(r.get("variant")))].append(r)
        summary = []
        for (model, variant), items in grouped.items():
            summary.append({
                "model": model,
                "variant": variant,
                "repeats": len(items),
                "in_flight": items[0].get("in_flight"),
                "samples_per_request": items[0].get("samples_per_request", 1),
                "enable_prefix_caching": items[0].get("enable_prefix_caching", True),
                "prefix_cache_disabled_in_log": any(bool(i.get("prefix_cache_disabled_in_log")) for i in items),
                "max_num_batched_tokens": items[0].get("max_num_batched_tokens"),
                "steady_tok_s": _mean([i.get("steady_output_tokens_per_s") for i in items]),
                "wall_tok_s": _mean([i.get("output_tokens_per_s") for i in items]),
                "ttft_p95": _mean([i.get("ttft_p95") for i in items]),
                "usd_per_1k_correct": _mean([i.get("usd_per_1k_correct_answers") for i in items]),
                "accuracy": _mean([i.get("accuracy") for i in items]),
                "prefix_cache_hit_rate": _mean([i.get("prefix_cache_hit_rate") for i in items]),
                "preemptions": _mean([i.get("preemptions") for i in items]),
                "hard_failed_requests": sum(int(i.get("hard_failed_requests") or 0) for i in items),
            })
        stories[skey] = {"title": title, "job": job, "status": "ok", "rows": summary}
    return stories


def render_tables_md(res: dict[str, Any]) -> str:
    def f(x, nd=1):
        return "-" if x is None else f"{x:.{nd}f}"

    lines = ["### Part A: Single-L4 Training Optimization (300-Step WC Subset, Qwen3.5-0.8B)\n"]
    lines.append("| Method | Trainable % | Peak VRAM (GB) | Train Time (min) | Speedup | Train tok/s | MATH-500 4s (%) | Verdict |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in res["part_a"]["methods"]:
        sp = f"{r['speedup_vs_base']:.2f}x" if r["speedup_vs_base"] else "-"
        lines.append(
            f"| {r['label']} | {f(r['trainable_pct'], 2)} | {f(r['peak_vram_gb'], 2)} | {f(r['train_min'], 1)} "
            f"| {sp} | {f(r['tokens_per_second'], 0)} | {f(r['math500_fs_acc'], 1)} | {r['acc_verdict']} |"
        )
    lines.append(f"\nUntuned 0.8B MATH-500 4-shot reference: {f(res['part_a']['untuned_fs_acc'], 1)}%.\n")

    for skey, s in res["part_b"].items():
        lines.append(f"\n### Part B — {s['title']}\n")
        if not s["rows"]:
            lines.append("_Pending._\n")
            continue
        lines.append("| Model | Variant | In-flight | n | Steady tok/s | Wall tok/s | TTFT p95 (s) | $/1k corr | Prefix Hit | Preempt | Hard Fail | Acc (%) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in s["rows"]:
            hit = f"{100*r['prefix_cache_hit_rate']:.0f}%" if r["prefix_cache_hit_rate"] is not None else "-"
            lines.append(
                f"| {r['model']} | {r['variant']} | {r['in_flight']} | {r['samples_per_request']} "
                f"| {f(r['steady_tok_s'], 0)} | {f(r['wall_tok_s'], 0)} | {f(r['ttft_p95'], 2)} "
                f"| {f(r['usd_per_1k_correct'], 3)} | {hit} | {f(r['preemptions'], 0)} "
                f"| {r['hard_failed_requests']} | {f(r['accuracy'], 1)} |"
            )
    return "\n".join(lines) + "\n"


def plot_part_a(res: dict[str, Any], stem: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = res["part_a"]["methods"]
    if not rows:
        return
    labels = [r["label"].replace(" (", "\n(") for r in rows]
    xs = list(range(len(rows)))
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.0, 3.8))
    fig.patch.set_facecolor("white")

    for ax, field, ylabel, title in (
        (ax1, "peak_vram_gb", "Peak GPU VRAM (GB)", "A. Peak memory"),
        (ax2, "train_min", "Training wall time (min)", "B. Wall time (matched tokens)"),
        (ax3, "math500_fs_acc", "MATH-500 4-shot accuracy (%)", "C. Downstream accuracy"),
    ):
        vals = [r[field] or 0.0 for r in rows]
        bars = ax.bar(xs, vals, color="#222222", width=0.58)
        for b, v in zip(bars, vals):
            if v:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=7.5)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    if res["part_a"]["untuned_fs_acc"] is not None:
        ax3.axhline(res["part_a"]["untuned_fs_acc"], color="#666666", linestyle="--", linewidth=1.1)

    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


def plot_part_b(res: dict[str, Any], stem: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    active = [(k, s) for k, s in res["part_b"].items() if s["rows"]]
    if not active:
        return
    fig, axes = plt.subplots(1, len(active), figsize=(4.5 * len(active), 3.8))
    if len(active) == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")
    for ax, (_, s) in zip(axes, active):
        rows = s["rows"]
        xs = list(range(len(rows)))
        vals = [r["steady_tok_s"] or 0.0 for r in rows]
        bars = ax.bar(xs, vals, color="#222222", width=0.6)
        for b, v in zip(bars, vals):
            if v:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([r["variant"] for r in rows], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("Steady output tok/s", fontsize=9)
        ax.set_title(s["title"], fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Experiment 12 Part A & B results")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    res = {"part_a": compute_part_a(storage), "part_b": compute_part_b(storage)}
    md = render_tables_md(res)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (out / "tables.md").write_text(md, encoding="utf-8")
    plot_part_a(res, out / "exp12_train")
    plot_part_b(res, out / "exp12_serve")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
