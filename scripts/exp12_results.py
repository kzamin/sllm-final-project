"""Experiment 12 (serving-only): tables and slide figures for draft-model speculative decoding,
compact vLLM serving levers (prefix caching, n>1), HF Transformers 2B/9B, SGLang diagnosis, and
TensorRT-LLM 9B OOM investigation.

    SLLM_LOCAL=<writable dir> python -m scripts.exp12_results \
        --config configs/exp12.yaml --out user/experiments/exp_12

Safe to run while jobs are in flight: unfinished or errored jobs are summarized cleanly from
runs/<job>/results/bench.jsonl and runs/<job>/errors.jsonl.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from sllm.config import load_config
from sllm.data import read_jsonl
from sllm.storage import Storage

SERVING_SECTIONS = (
    ("spec_draft_2b", "1. Draft-Model Speculative Decoding — 2B Target", "e12_spec_draft_2b"),
    ("spec_draft_9b", "2. Draft-Model Speculative Decoding — 9B Target", "e12_spec_draft_9b"),
    ("serve_prefix", "3. Automatic Prefix Caching (ON vs OFF)", "e12_serve_prefix"),
    ("serve_batchn", "4. Parallel Sampling (n > 1 vs Repeated n = 1)", "e12_serve_batchn"),
    ("hf_2b", "5a. HF Transformers Static Batching — 2B", "e12_hf_2b"),
    ("hf_9b", "5b. HF Transformers Static Batching — 9B", "e12_hf_9b"),
    ("sglang_diag", "6. SGLang Speed Diagnosis (2B, <=90 min)", "e12_sglang_diag"),
    ("trtllm_9b", "7. TensorRT-LLM 9B OOM Diagnosis (<=60 min)", "e12_trtllm_9b"),
    ("spec_draft_patch", "8. Draft-Model Spec Dec (Standalone Shim) — 2B Target", "e12_spec_draft_patch"),
)


def _pull_jsonl(storage: Storage, rel: str) -> list[dict]:
    if not storage.exists(rel):
        return []
    storage.pull(rel)
    return read_jsonl(storage.local_path(rel))


def _mean(xs: list[float | None]) -> float | None:
    vals = [float(x) for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def compute_serving(storage: Storage) -> dict[str, Any]:
    sections: dict[str, Any] = {}
    for skey, title, job in SERVING_SECTIONS:
        raw = _pull_jsonl(storage, f"runs/{job}/results/bench.jsonl")
        errs = _pull_jsonl(storage, f"runs/{job}/errors.jsonl")
        done = storage.exists(f"runs/{job}/DONE")
        if not raw and not errs:
            sections[skey] = {"title": title, "job": job, "done": done, "status": "pending", "rows": [], "errors": []}
            continue

        grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
        for r in raw:
            if r.get("mode") == "production":
                grouped[(str(r.get("model")), str(r.get("variant")), int(r.get("in_flight") or 0))].append(r)

        rows: list[dict[str, Any]] = []
        for (model, variant, fl), items in grouped.items():
            rows.append({
                "model": model,
                "variant": variant,
                "engine": items[0].get("engine"),
                "format": items[0].get("format"),
                "in_flight": fl,
                "repeats": len(items),
                "samples_per_request": items[0].get("samples_per_request", 1),
                "enable_prefix_caching": items[0].get("enable_prefix_caching", True),
                "prefix_cache_disabled_in_log": any(bool(i.get("prefix_cache_disabled_in_log")) for i in items),
                "draft_model": items[0].get("draft_model"),
                "spec_method": items[0].get("spec_method"),
                "spec_acceptance_rate": _mean([i.get("spec_acceptance_rate") for i in items]),
                "spec_mean_accepted_tokens": _mean([i.get("spec_mean_accepted_tokens") for i in items]),
                "steady_tok_s": _mean([i.get("steady_output_tokens_per_s") for i in items]),
                "wall_tok_s": _mean([i.get("output_tokens_per_s") for i in items]),
                "answers_per_s": _mean([i.get("answers_per_s") for i in items]),
                "ttft_p95": _mean([i.get("ttft_p95") for i in items]),
                "tpot_p50": _mean([i.get("tpot_p50") for i in items]),
                "peak_gpu_gb": _mean([i.get("peak_gpu_gb") for i in items]),
                "usd_per_1k_correct": _mean([i.get("usd_per_1k_correct_answers") for i in items]),
                "accuracy": _mean([i.get("accuracy") for i in items]),
                "prefix_cache_hit_rate": _mean([i.get("prefix_cache_hit_rate") for i in items]),
                "preemptions": _mean([i.get("preemptions") for i in items]),
                "hard_failed_requests": sum(int(i.get("hard_failed_requests") or 0) for i in items),
                "partial": any(bool(i.get("partial")) for i in items),
            })

        sections[skey] = {
            "title": title,
            "job": job,
            "done": done,
            "status": "ok" if rows else "error_only",
            "rows": rows,
            "errors": [{"variant": e.get("variant"), "model": e.get("model"), "error": e.get("error")} for e in errs],
        }
    return sections


def render_tables_md(sections: dict[str, Any]) -> str:
    def f(x, nd=1):
        return "-" if x is None else f"{x:.{nd}f}"

    lines = ["# Experiment 12: Serving Engines, Draft-Model Speculative Decoding & Diagnostics\n"]
    for skey, s in sections.items():
        lines.append(f"\n## {s['title']} (`{s['job']}`)\n")
        if s["status"] == "pending":
            lines.append("_Pending._\n")
            continue
        if s["rows"]:
            if skey.startswith("spec_draft"):
                lines.append("| Variant | Format | In-flight | Draft | Accept | Mean Tok | Steady tok/s | Wall tok/s | Peak GB | $/1k corr | Acc (%) |")
                lines.append("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
                for r in s["rows"]:
                    acc_rate = f"{100*r['spec_acceptance_rate']:.1f}%" if r["spec_acceptance_rate"] is not None else "-"
                    lines.append(
                        f"| {r['variant']} | {r['format']} | {r['in_flight']} | {r['draft_model'] or r['spec_method'] or '-'} "
                        f"| {acc_rate} | {f(r['spec_mean_accepted_tokens'], 2)} | {f(r['steady_tok_s'], 0)} | {f(r['wall_tok_s'], 0)} "
                        f"| {f(r['peak_gpu_gb'], 1)} | {f(r['usd_per_1k_correct'], 3)} | {f(r['accuracy'], 1)} |"
                    )
            else:
                lines.append("| Model | Variant | In-flight | n | Steady tok/s | Wall tok/s | TTFT p95 (s) | TPOT p50 (ms) | Peak GB | Prefix Hit | Preempt | Hard Fail | Acc (%) |")
                lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
                for r in s["rows"]:
                    hit = f"{100*r['prefix_cache_hit_rate']:.0f}%" if r["prefix_cache_hit_rate"] is not None else "-"
                    tpot_ms = 1000.0 * r["tpot_p50"] if r["tpot_p50"] is not None else None
                    lines.append(
                        f"| {r['model']} | {r['variant']} | {r['in_flight']} | {r['samples_per_request']} "
                        f"| {f(r['steady_tok_s'], 0)} | {f(r['wall_tok_s'], 0)} | {f(r['ttft_p95'], 2)} | {f(tpot_ms, 1)} "
                        f"| {f(r['peak_gpu_gb'], 1)} | {hit} | {f(r['preemptions'], 0)} | {r['hard_failed_requests']} | {f(r['accuracy'], 1)} |"
                    )
        if s["errors"]:
            lines.append("\n**Errors / Unsupported outcomes recorded:**")
            for e in s["errors"]:
                lines.append(f"- `{e['variant']}` ({e['model']}): `{str(e['error'])[:240]}`")
    return "\n".join(lines) + "\n"


def plot_serving(sections: dict[str, Any], stem: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Build up to 2 clean slide panels: (A) Draft-model spec dec vs batch size, (B) SGLang/HF engine comparison
    panels = []
    for skey in ("spec_draft_2b", "spec_draft_9b"):
        if sections[skey]["rows"]:
            panels.append(skey)
    if not panels:
        active = [k for k, s in sections.items() if s["rows"]]
        if not active:
            return
        panels = active[:2]

    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.0))
    if len(panels) == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    for ax, skey in zip(axes, panels):
        rows = sections[skey]["rows"]
        by_var: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for r in rows:
            val = r["steady_tok_s"] or r["wall_tok_s"]
            if val is not None:
                by_var[r["variant"]].append((r["in_flight"], val))
        for var, pts in by_var.items():
            pts.sort()
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=1.8, label=var)
        ax.set_xlabel("In-flight requests / batch size", fontsize=9)
        ax.set_ylabel("Output tok/s", fontsize=9)
        ax.set_title(sections[skey]["title"], fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="best", frameon=False, fontsize=7.5)

    fig.tight_layout()
    for suffix in (".png", ".pdf"):
        fig.savefig(stem.with_suffix(suffix), dpi=300)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze Experiment 12 serving-only results")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    sections = compute_serving(storage)
    md = render_tables_md(sections)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(sections, indent=2) + "\n", encoding="utf-8")
    (out / "tables.md").write_text(md, encoding="utf-8")
    plot_serving(sections, out / "exp12_serving")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
