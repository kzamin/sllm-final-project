"""Experiment 8: 2B load sweep (tokens/s vs requests in flight) for vLLM, TensorRT-LLM and SGLang variants, one panel.
    python scripts/exp08_engine_fig.py <data_dir> <out_dir>"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data, out = Path(sys.argv[1]), Path(sys.argv[2])
SERIES = [("vLLM BF16", "e8_vllm", "bf16", "#0072B2"), ("TensorRT-LLM", "e8_trtllm", "trt0", "#009E73"),
          ("SGLang, defaults", "e8_sglang", "docker_default", "#D55E00"),
          ("SGLang, BF16 state + radix off", "e8_sglang_tuned", "mamba_bf16_no_radix", "#CC79A7")]
fig, ax = plt.subplots(figsize=(7, 4.5))
for label, job, var, col in SERIES:
    p = data / job / "results" / "bench.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
    pts = {}
    for r in rows:
        if r["variant"] == var and r["model"] == "2b" and r["mode"] == "sweep":
            pts.setdefault(r["in_flight"], []).append(r["output_tokens_per_s"])
    for r in rows:  # production cell supplies the top point
        if r["variant"] == var and r["model"] == "2b" and r["mode"] == "production":
            pts.setdefault(r["in_flight"], []).append(r["output_tokens_per_s"])
    xs = sorted(pts)
    if xs:
        ax.plot(xs, [sum(pts[x]) / len(pts[x]) for x in xs], "o-", color=col, label=label)
ax.set_xscale("log", base=2); ax.set_xlabel("requests in flight"); ax.set_ylabel("output tokens per second (wall clock)")
ax.set_title("2B generator on one L4"); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=9)
for s in ("top", "right"): ax.spines[s].set_visible(False)
out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf"): fig.savefig(out / f"e8_engines_load_sweep.{ext}", dpi=200, bbox_inches="tight")
