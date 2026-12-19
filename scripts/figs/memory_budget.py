"""GPU memory budget on one 24 GB L4 (vLLM, gpu-memory-utilization 0.92), from the server logs.

Rows are the values vLLM prints at startup: "Actual usage ... for consumed memory (weights + non-torch), ...
for peak activation, ... for CUDAGraph" and "Available KV cache memory" / "GPU KV cache size: N tokens".
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, MUTED = "#ffffff", "#191919", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

# label, weights+non-torch, activation+graphs, KV pool (GiB), KV tokens, source
ROWS = [
    ("2B INT4",           2.28, 1.13 + 0.27, 16.86, 792283, "e10_bench_wc"),
    ("2B BF16",           4.19, 1.11 + 0.28, 14.97, 703341, "e10_bench_wc"),
    ("9B FP8",           10.71, 2.37 + 0.25,  7.20, 130486, "e12_spec_draft_9b"),
    ("9B BF16",          16.85, 2.05 + 0.09,  1.37,  24868, "e12_spec_draft_9b"),
    ("9B BF16 + MTP-1",  17.28, 2.17 + 0.12,  0.82,  10842, "e12_spec_draft_9b"),
]

fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=200, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
ys = list(range(len(ROWS)))
GAP = 0.05  # surface-colored gap between segments
for y, (name, w, a, kv, tok, _) in zip(ys, ROWS):
    left = 0.0
    for val, col, lab in ((w, BLUE, f"{w:.1f}"), (a, ORANGE, ""), (kv, AQUA, f"{kv:.2f}" if kv < 2 else f"{kv:.1f}")):
        ax.barh(y, val - GAP, left=left, height=0.62, color=col, edgecolor="none")
        if lab and val > 2.0:
            ax.text(left + val / 2, y, lab, ha="center", va="center", fontsize=8, color="white" if col == BLUE else TEXT)
        left += val
    tok_s = f"KV {kv:.2f} GiB = {tok/1000:,.0f}k tokens" if kv < 2 else f"{tok/1000:,.0f}k tokens"
    ax.text(left + 0.25, y, tok_s, ha="left", va="center", fontsize=8, color=TEXT)
ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in ROWS], fontsize=9, color=TEXT)
ax.set_xlim(0, 28)
ax.set_ylim(-0.6, len(ROWS) + 0.3)
ax.set_xlabel("GiB of GPU memory (vLLM, one L4)", fontsize=9, color=TEXT)
ax.tick_params(axis="x", labelsize=8, colors=MUTED, length=2)
ax.tick_params(axis="y", length=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
ax.xaxis.grid(True, color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Weights"), Patch(color=ORANGE, label="Activations + CUDA graphs"),
                   Patch(color=AQUA, label="KV / state pool")], loc="upper center", ncol=3, fontsize=8,
          frameon=False, bbox_to_anchor=(0.45, 1.0))
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"deliverables/figures/memory_budget.{ext}", facecolor=SURFACE)
print("ok")
