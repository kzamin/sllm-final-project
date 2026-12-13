"""Experiment 9 figures from results.json: seeds by arm (four-shot, one-shot) and accuracy against snapshot step.
    python scripts/exp09_figs.py <results.json> <out_dir>"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = json.loads(Path(sys.argv[1]).read_text()); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
COL = {"wc": "#0072B2", "se": "#D55E00"}; NAME = {"wc": "WC trained", "se": "SE trained"}

# Figure 1: per-run accuracy, four-shot (left) and one-shot (right). Filled: 4 training seeds (29 WC / 7 SE samples);
# open: single runs with fewer samples (WC at 7, SE at 4). Dashed: untuned.
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, (prompt, title) in zip(axes, (("fs", "four-shot"), ("os", "one-shot"))):
    m = res["main"][prompt]
    for x, arm in ((0, "wc"), (2, "se")):
        runs = m[arm]["per_run"]
        ax.scatter([x] * len(runs), runs, color=COL[arm], s=28, alpha=.8, zorder=3)
        ax.hlines(m[arm]["mean"], x - .25, x + .25, color=COL[arm], lw=2.5, zorder=4)
    for key, x, arm in (("c2", 1, "wc"), ("c3", 3, "se")):
        c = res.get(key, {}).get(prompt)
        if c:
            ax.scatter([x], [c["acc"]], facecolors="none", edgecolors=COL[arm], s=50, lw=1.8, zorder=3)
    ax.axhline(m["untuned"], color="#555", ls="--", lw=1)
    ax.text(3.45, m["untuned"], "untuned", va="bottom", ha="right", fontsize=8, color="#555")
    ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["WC\n29 samples", "WC\n7 samples", "SE\n7 samples", "SE\n4 samples"], fontsize=8)
    ax.set_xlim(-.6, 3.6); ax.set_title(f"MATH-500, {title}"); ax.set_ylabel("accuracy (%)"); ax.grid(axis="y", alpha=.25)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(out / f"e9_seeds.{e}", dpi=200)
plt.close(fig)

# Figure 2: val500 and MATH-500 accuracy against snapshot step (seed 3)
steps = ["200", "400", "600", "800", "final"]; xs = [200, 400, 600, 800, 1000]
fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.0), sharey=True)
for ax, (key, title) in zip(axes, (("val", "validation (val500), four-shot"), ("test4", "MATH-500, four-shot"))):
    for arm in ("wc", "se"):
        d = res["selection"][arm].get(key, {})
        pts = [(x, d[s]) for s, x in zip(steps, xs) if s in d]
        if pts:
            ax.plot(*zip(*pts), "o-", color=COL[arm], label=NAME[arm])
    u = res["selection"].get("val_untuned") if key == "val" else res["main"]["fs"]["untuned"]
    if u is not None: ax.axhline(u, color="#555", ls="--", lw=1)
    ax.set_title(title); ax.set_xlabel("training step (final = 1,000)"); ax.grid(alpha=.25)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_ylabel("accuracy (%), seed 3"); axes[0].legend(frameon=False)
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(out / f"e9_steps.{e}", dpi=200)
