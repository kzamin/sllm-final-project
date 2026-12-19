"""End-to-end pipeline diagram for the paper (numbers from the paper's setup and pool tables)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

TEXT, MUTED = "#191919", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
fig, ax = plt.subplots(figsize=(7.2, 3.5), dpi=200)
ax.set_xlim(0, 101)
ax.set_ylim(0, 50)
ax.axis("off")


def box(x, y, w, h, title, body="", edge="#191919", fill="#ffffff", lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", fc=fill, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top", fontsize=7.6, fontweight="bold", color=TEXT)
    if body:
        ax.text(x + w / 2, y + h - 6.0, body, ha="center", va="top", fontsize=6.4, color=MUTED, linespacing=1.35)


def arrow(x1, y1, x2, y2, color=TEXT, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=7, lw=0.9, color=color, linestyle=ls))


# stage 1: problems
box(1, 22, 14, 16, "1,000 MATH\ntrain problems", "Minerva 4-shot\nprompt, 1,024\ntokens", edge=MUTED)
# stage 2: generators
box(22, 31, 19, 15, "WC generator", "Qwen3.5-2B-Base\n29 samples / problem\ntemp 0.7, top-k 3", edge=BLUE, lw=1.4)
box(22, 12, 19, 15, "SE generator", "Qwen3.5-9B-Base\n7 samples / problem\ntemp 0.7, top-k 3", edge=ORANGE, lw=1.4)
# stage 3: filter
box(48, 22, 15, 16, "Filter", "math-verify\nfinal-answer match\nWC 28.7% / SE 46.9%\naccepted", edge=MUTED)
# stage 4: pools and audit
box(68, 31, 14, 15, "Training pools", "WC 8,322 rows\nSE 3,282 rows", edge=MUTED)
box(68, 12, 14, 15, "FPR audit", "gpt-oss-20b judge\n3 passes", edge=MUTED)
# stage 5: train and eval
box(86, 31, 14.5, 15, "SFT", "0.8B student\n1,000 steps\nbatch 16, 4 seeds", edge=AQUA, lw=1.4)
box(86, 12, 14.5, 15, "MATH-500", "4-shot greedy\nPass@1", edge=AQUA, lw=1.4)

arrow(15, 30, 22, 38)
arrow(15, 30, 22, 20)
arrow(41, 38.5, 48, 33)
arrow(41, 19.5, 48, 26)
arrow(63, 33, 68, 38.5)
arrow(63, 27, 68, 20)
arrow(82, 38.5, 86, 38.5)
arrow(93.2, 31, 93.2, 27)

# serving band
ax.add_patch(FancyBboxPatch((12, 1.5), 40, 6.5, boxstyle="round,pad=0.0,rounding_size=1.0", fc="#f4f4f4", ec=MUTED, lw=0.8))
ax.text(32, 4.8, "Generation optimization study on one L4:\nengine, concurrency, prefix cache, speculation, quantization",
        ha="center", va="center", fontsize=6.2, color=TEXT, linespacing=1.3)
arrow(28, 8, 28, 12, color=MUTED, ls=(0, (3, 2)))
arrow(36, 8, 36, 12, color=MUTED, ls=(0, (3, 2)))
ax.text(56, 4.8, "Same FLOP budget: 7.94B / 1.88B = 4.22, about 4.1 : 1 samples", ha="left", va="center", fontsize=6.4, color=MUTED)
fig.tight_layout(pad=0.3)
for ext in ("png", "pdf"):
    fig.savefig(f"deliverables/figures/pipeline.{ext}", facecolor="white")
print("ok")
