"""Tables and figures for the engine benchmark (Experiment 7, Part D).

    python -m scripts.bench.plots <out_dir> <bench.jsonl> [<bench.jsonl> ...]

Prints one table per model and writes four figures (PNG and PDF) plus summary.json.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ENGINES = [("vllm", "vLLM (server)", "#0072B2"), ("vllm_offline", "vLLM (offline)", "#56B4E9"),
           ("sglang", "SGLang", "#D55E00"), ("transformers", "Transformers", "#009E73"),
           ("trtllm", "TensorRT-LLM", "#CC79A7")]


def load(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        rows += [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
    return rows


def agg(rows: list[dict], key: str) -> tuple[float | None, float | None, float | None]:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return (mean(vals), min(vals), max(vals)) if vals else (None, None, None)


def main() -> None:
    out = Path(sys.argv[1])
    rows = load(sys.argv[2:])
    for r in rows:  # older rows divided by all requests, including ones not run before a deadline
        if r.get("failed_requests") and r.get("accuracy") is not None and r.get("acc_basis") != "completed":
            ok = r["n_requests"] - r["failed_requests"]
            r["accuracy"] = r["accuracy"] * r["n_requests"] / ok if ok else None
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prod: dict = defaultdict(list)
    sweep: dict = defaultdict(list)
    for r in rows:
        (prod if r["mode"] == "production" else sweep)[(r["engine"], r["model"])].append(r)
    summary: dict = {}
    for model in ("2b", "9b"):
        print(f"\n{model.upper()} generator, production workload (mean of repeats)")
        print(f"{'engine':<16}{'out tok/s':>10}{'ans/s':>8}{'$/1k correct':>14}{'TTFT p95 (s)':>14}{'acc %':>7}{'n':>3}{'fail':>5}")
        base = None
        for eng, label, _ in ENGINES:
            rs = prod.get((eng, model), [])
            if not rs:
                continue
            tps, a, c = agg(rs, "output_tokens_per_s"), agg(rs, "answers_per_s"), agg(rs, "usd_per_1k_correct_answers")
            t95, acc = agg(rs, "ttft_p95"), agg(rs, "accuracy")
            ml = agg(rs, "mean_output_tokens")[0]
            if eng == "vllm":
                base = (acc[0], ml)
            flag = ""
            if base and acc[0] is not None and (base[0] - acc[0] > 8 or abs(ml - base[1]) / base[1] > 0.15):
                flag = "  NOT COMPARABLE (quality gate)"
            f = lambda x, d=1: "-" if x is None else f"{x:.{d}f}"
            print(f"{label:<16}{f(tps[0],0):>10}{f(a[0],2):>8}{f(c[0],3):>14}{f(t95[0],2):>14}{f(acc[0]):>7}{len(rs):>3}"
                  f"{sum(r['failed_requests'] for r in rs):>5}{flag}")
            summary[f"{eng}:{model}"] = {"output_tokens_per_s": tps, "answers_per_s": a, "usd_per_1k_correct": c,
                                         "ttft_p95": t95, "accuracy": acc, "mean_output_tokens": ml, "repeats": len(rs),
                                         "partial": any(r.get("partial") for r in rs), "flag": flag.strip()}

    def panels(fn, ylabel, stem, title_key=None):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for ax, model in zip(axes, ("2b", "9b")):
            fn(ax, model)
            ax.set_title(f"{model.upper()} generator")
            ax.set_ylabel(ylabel)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        for ext in (".png", ".pdf"):
            fig.savefig(out / f"{stem}{ext}", dpi=300)
        plt.close(fig)

    def bars(key):
        def fn(ax, model):
            xs, labels, cols = [], [], []
            for i, (eng, label, col) in enumerate(ENGINES):
                rs = prod.get((eng, model), [])
                m, lo, hi = agg(rs, key)
                if m is None:
                    continue
                ax.bar(len(xs), m, color=col, yerr=[[m - lo], [hi - m]], capsize=3)
                ax.annotate(f"{m:,.0f}" if m >= 100 else f"{m:.3g}", (len(xs), m), ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")
                xs.append(len(xs)); labels.append(label)
            ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        return fn

    panels(bars("output_tokens_per_s"), "output tokens per second", "fig1_tokens_per_s")
    panels(bars("usd_per_1k_correct_answers"), "USD per 1,000 correct answers", "fig2_cost_per_1k_correct")

    def curve(key):
        def fn(ax, model):
            for eng, label, col in ENGINES:
                rs = sorted(sweep.get((eng, model), []), key=lambda r: r["in_flight"])
                pts = [(r["in_flight"], r[key]) for r in rs if r.get(key) is not None]
                if pts:
                    ax.plot(*zip(*pts), marker="o", color=col, label=label)
            ax.set_xscale("log", base=2); ax.set_xlabel("requests in flight")
            ax.legend(frameon=False, fontsize=8)
        return fn

    panels(curve("output_tokens_per_s"), "output tokens per second", "fig3_throughput_vs_load")

    def lat(ax, model):
        w = 0.8 / 4
        labels = []
        for i, (eng, label, col) in enumerate(ENGINES):
            r16 = [r for r in sweep.get((eng, model), []) if r["in_flight"] == 16]
            if not r16:
                continue
            r = r16[0]
            x = len(labels)
            for j, (k, name) in enumerate((("ttft_p50", "TTFT p50"), ("ttft_p95", "TTFT p95"), ("e2e_p50", "e2e p50"), ("e2e_p95", "e2e p95"))):
                if r.get(k) is not None:
                    ax.bar(x + j * w, r[k], width=w, color=col, alpha=0.35 + 0.2 * j)
            labels.append(label)
        ax.set_xticks([i + 0.3 for i in range(len(labels))]); ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax.text(0.02, 0.95, "bars per engine: TTFT p50, TTFT p95, e2e p50, e2e p95 (16 in flight)", transform=ax.transAxes, fontsize=7, va="top")

    panels(lat, "seconds", "fig4_latency_at_16")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
