"""Experiment 18: seeded vs unseeded requests, SGLang vs vLLM. Reads user/exp18_raw/{run2b,run9b}; writes
deliverables/figures/engine_seed_effect.{png,pdf}. Run with a Python that has matplotlib."""
import collections, json, os, statistics as st, sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = sys.argv[1] if len(sys.argv) > 1 else "user/exp18_raw"


def load(sub):
    p = os.path.join(ROOT, sub, "results", "bench.jsonl")
    if not os.path.exists(p):
        return {}
    g = collections.defaultdict(list)
    for l in open(p):
        r = json.loads(l)
        g[(r["variant"], r["in_flight"])].append(r["output_tokens_per_s"])
    return g


for sub in ("run2b", "run9b"):
    g = load(sub)
    print("==", sub)
    for (v, n), xs in g.items():
        print(f"{v:24s} {n:4d} n={len(xs)} mean={st.mean(xs):8.1f} sd={st.pstdev(xs) if len(xs) > 1 else 0:6.1f}  {[round(x) for x in xs]}")

g = load("run2b")
SURFACE, TEXT, MUTED = "#ffffff", "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
# (label, variant, colour, hatch)  seeded = hatched
BARS = [("vLLM", "vllm_pcoff_seeded", "vllm_pcoff_noseed", BLUE), ("SGLang", "sgl_seeded", "sgl_noseed", ORANGE)]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), dpi=200, facecolor=SURFACE, sharey=False)
for ax, n in zip(axes, (32, 256)):
    ax.set_facecolor(SURFACE)
    x = 0
    for eng, sv, nv, col in BARS:
        for lab, v, hatch in (("with seed", sv, "////"), ("no seed", nv, None)):
            xs = g[(v, n)]
            m, sd = st.mean(xs), st.pstdev(xs)
            ax.bar(x, m, width=0.8, color=col if hatch is None else SURFACE, edgecolor=col, hatch=hatch, linewidth=1.2)
            ax.errorbar(x, m, yerr=sd, color=TEXT, capsize=2, lw=0.8)
            ax.text(x, m + sd + 25, f"{m:,.0f}", ha="center", fontsize=7.5, color=TEXT)
            x += 1
        x += 0.6
    ax.set_xticks([0.5, 3.1])
    ax.set_xticklabels(["vLLM", "SGLang"], fontsize=8.5, color=TEXT)
    ax.set_title(f"{n} requests in flight", fontsize=9, color=TEXT, loc="left")
    ax.set_ylim(0, 1750)
    ax.tick_params(labelsize=8, colors=MUTED, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("output tokens/s (Qwen3.5-2B)", fontsize=8, color=TEXT)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(facecolor=SURFACE, edgecolor=MUTED, hatch="////", label="per-request seed (benchmark as in the paper)"),
                    Patch(facecolor=MUTED, edgecolor=MUTED, label="no seed")], loc="lower center", ncol=2, fontsize=7.5, frameon=False)
fig.text(0.99, 0.985, "prefix/radix cache off, 3 repeats, bars = mean, whiskers = sd", ha="right", va="top", fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, 0.08, 1, 0.97))
for ext in ("png", "pdf"):
    fig.savefig(f"deliverables/figures/engine_seed_effect.{ext}", facecolor=SURFACE)
print("ok")
