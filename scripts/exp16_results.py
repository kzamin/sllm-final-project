"""Experiment 16 tables and the GPU-time breakdown figure.

    python scripts/exp16_results.py [LOCAL_DIR_WITH_PROFILES_AND_BENCH]

LOCAL_DIR holds profiles/<variant>_2b.json and results/bench.jsonl (default: user/exp16_raw/run, filled by
`gcloud storage cp -r gs://.../runs/e16_steady_2b/{profiles,results} user/exp16_raw/run/`).
Writes tables to stdout and the figure to deliverables/figures/gpu_time_breakdown.{png,pdf}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CATS = ["gemm", "attention", "linear_attn_gdn", "sampling", "norm_act_rope", "elementwise_other", "memcpy_memset", "other"]
LABEL = {"gemm": "GEMM", "attention": "Attention", "linear_attn_gdn": "Linear attention (GDN)", "sampling": "Sampling",
         "norm_act_rope": "Norm / act / RoPE", "elementwise_other": "Elementwise", "memcpy_memset": "Copies", "other": "Other"}


def load(root: Path):
    summaries = {}
    for f in sorted((root / "profiles").glob("*.json")):
        summaries[f.stem.rsplit("_2b", 1)[0]] = json.loads(f.read_text())
    rows = []
    bench = root / "results" / "bench.jsonl"
    if bench.exists():
        rows = [json.loads(x) for x in bench.read_text().splitlines() if x.strip()]
    return summaries, rows


def decode_rows(summaries):
    """(variant, level, temperature, analysis, burst) for every valid steady-decode trace."""
    out = []
    for variant, s in summaries.items():
        for b in s.get("bursts", []):
            if b.get("mode") != "steady_decode":
                continue
            for a in b.get("analysis", []):
                if a.get("skipped") or not a.get("n_kernels"):
                    continue
                out.append((variant, b["in_flight"], b.get("temperature"), a, b))
    return out


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "user/exp16_raw/run")
    summaries, rows = load(root)
    print("## Production throughput (output tok/s, wall)\n| Variant | In flight | tok/s | answers/s | failed |\n|---|---:|---:|---:|---:|")
    base = {}
    for r in rows:
        if r.get("mode") == "production":
            base.setdefault((r["variant"], r["in_flight"]), r)
            print(f"| {r['variant']} | {r['in_flight']} | {r['output_tokens_per_s']:.0f} | {r['answers_per_s']:.2f} | {r['failed_requests']} |")
    print("\n## Steady decode: GPU time by kernel category (ms per analysed window) and busy fraction")
    print("| Variant | Batch | Temp | Window ms | GPU busy | Kernels | " + " | ".join(LABEL[c] for c in CATS[:5]) + " |")
    print("|---|---:|---:|---:|---:|---:|" + "---:|" * 5)
    plot = []
    for variant, level, temp, a, b in decode_rows(summaries):
        cats = a["categories"]
        shares = {c: (cats.get(c) or {}).get("share") or 0.0 for c in CATS}
        reached = (b.get("steady_reached") or {}).get("reached")
        print(f"| {variant} | {level}{'' if reached else ' (target not reached)'} | {temp} | {a['window_ms']} | {a['gpu_busy_frac']} | {a['n_kernels']} | "
              + " | ".join(f"{shares[c]*100:.1f}%" for c in CATS[:5]) + " |")
        plot.append((variant, level, temp, shares, a, b))
    print("\n## Prefill-only")
    for variant, s in summaries.items():
        for b in s.get("bursts", []):
            if b.get("mode") == "prefill_only":
                rates = [p["prompt_tokens_per_s"] for p in b["timing_passes"] if p.get("prompt_tokens_per_s")]
                print(f"- {variant}: prompt tok/s per pass {rates}")
    if not plot:
        return 0
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    keep = [p for p in plot if p[0] in ("vllm_noprefix", "sgl_default", "sgl_default_greedy_decode")
            and (p[1] in (16, 64, 256) or p[0] == "sgl_default_greedy_decode")]
    order = {"vllm_noprefix": 0, "sgl_default": 1, "sgl_default_greedy_decode": 2}
    keep.sort(key=lambda p: (order.get(p[0], 9) == 2, p[1], order.get(p[0], 9)))
    names = {"vllm_noprefix": "vLLM", "sgl_default": "SGLang", "sgl_default_greedy_decode": "SGLang, greedy"}
    import re
    colors = {"gemm": "#257de0", "attention": "#f47230", "linear_attn_gdn": "#00b894", "sampling": "#ee7fac"}

    def gen_tps(burst):
        for line in reversed(burst.get("decode_log_before_profile") or []):
            m = re.search(r"gen throughput \(token/s\): ([0-9.]+)", line) or re.search(r"generation throughput: ([0-9.]+)", line)
            if m:
                return float(m.group(1))
        return None

    fig, ax = plt.subplots(figsize=(7.2, 3.9), dpi=200)
    for i, (variant, level, temp, shares, a, burst) in enumerate(keep):
        left = 0.0
        for c in ("gemm", "attention", "linear_attn_gdn", "sampling"):
            v = shares[c] * 100
            ax.barh(i, max(v - 0.4, 0), left=left, height=0.62, color=colors[c])
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=7, color="white" if c in ("gemm",) else "#191919")
            left += v
        ax.barh(i, max(100 - left - 0.4, 0), left=left, height=0.62, color="#c9c9c9")
        tps = gen_tps(burst)
        ax.text(101.5, i, f"busy {a['gpu_busy_frac']*100:.0f}%" + (f", {tps:,.0f} tok/s" if tps else ""), va="center", fontsize=7)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([f"{names[v]}, batch {l}" for v, l, *_ in keep], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of GPU kernel time in steady decode (%); temperature 0.7, top-k 3, seeded requests unless noted", fontsize=7.5)
    ax.legend(handles=[Patch(color=colors[c], label=LABEL[c]) for c in colors] + [Patch(color="#c9c9c9", label="Other")],
              ncol=5, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout()
    fig.subplots_adjust(right=0.72)
    for ext in ("png", "pdf"):
        fig.savefig(f"deliverables/figures/gpu_time_breakdown.{ext}", facecolor="white")
    print("\nfigure written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
