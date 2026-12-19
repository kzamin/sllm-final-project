"""9B MTP-1 vs plain decoding by KV pool size (experiment 17, and experiment 12 for the BF16 pools of 1.37 / 0.82 GiB)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, TEXT, MUTED = "#ffffff", "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"

FP8 = {
    "Plain FP8 (8.7 GiB pool)": ([4, 16, 32, 64], [88.4, 239.3, 338.3, 381.0], BLUE, "-"),
    "MTP-1 FP8 (6.7 GiB)": ([4, 16, 32, 64], [134.4, 332.8, 511.0, 468.7], ORANGE, "-"),
}
BF16 = {
    "Plain, 1.37 GiB (exp 12)": ([4, 16, 32], [57.0, 158.9, 169.7], BLUE, "-"),
    "Plain, 0.91 GiB (exp 17)": ([4, 16, 32], [56.9, 141.9, 129.8], BLUE, ":"),
    "MTP-1, 2.61 GiB (exp 17)": ([4, 16, 32], [91.2, 198.0, 280.8], ORANGE, "-"),
    "MTP-1, 0.82 GiB (exp 12)": ([4, 16, 32], [91.9, 108.5, 108.4], ORANGE, ":"),
}
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), dpi=200, facecolor=SURFACE)
for ax, data, title, dy in ((axes[0], FP8, "9B FP8", {}),
                            (axes[1], BF16, "9B BF16", {"Plain, 0.91 GiB (exp 17)": 6, "Plain, 1.37 GiB (exp 12)": 8,
                                                        "MTP-1, 0.82 GiB (exp 12)": -12, "MTP-1, 2.61 GiB (exp 17)": 0})):
    ax.set_facecolor(SURFACE)
    for name, (x, y, col, ls) in data.items():
        ax.plot(x, y, color=col, ls=ls, lw=1.8, marker="o", ms=4.5, markeredgecolor=SURFACE, markeredgewidth=1.0)
        ax.text(x[-1] + 1.5, y[-1] + dy.get(name, 0), name, fontsize=7, color=TEXT, va="center", ha="left")
    ax.set_title(title, fontsize=9, color=TEXT, loc="left")
    ax.set_xlabel("requests in flight", fontsize=8, color=TEXT)
    ax.set_xticks([4, 16, 32, 64] if data is FP8 else [4, 16, 32])
    ax.set_xlim(0, 112 if data is FP8 else 78)
    ax.set_ylim(0, 580 if data is FP8 else 320)
    ax.tick_params(labelsize=8, colors=MUTED, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#cccccc")
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("output tokens/s", fontsize=8, color=TEXT)
fig.text(0.01, 0.01, "Blue: plain decoding. Orange: MTP-1. Dotted: small KV pool. One run per cell; differences under about 10% are noise.",
         fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(f"deliverables/figures/mtp_pool.{ext}", facecolor=SURFACE)
print("ok")
