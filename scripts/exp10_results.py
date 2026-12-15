"""Tables and figures for Experiment 10 (number formats and generation speed).

    python scripts/exp10_results.py <data_dir> <out_dir> [--bench <bench250.jsonl>]

<data_dir> holds runs copied from the bucket: <data_dir>/e10_bench_wc/{results/bench.jsonl,requests/*.jsonl},
<data_dir>/e10_bench_se/..., and optionally <data_dir>/e10_quant_*/recipe.json. Writes summary.json, tables.md,
slide.png/.pdf (two panels) and backup_sweep.png/.pdf (tokens per second against in-flight, one line per format).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

JOBS = {"2b": "e10_bench_wc", "9b": "e10_bench_se_b"}  # e10_bench_se: first 9B attempt, no format started (see the page)
TITLES = {"2b": "2B (WC)", "9b": "9B (SE)"}
FORMATS = ["bf16", "fp16", "fp8", "int4", "fp4"]  # fp4 (optional) is dropped when it was not run
LABELS = {"bf16": "BF16", "fp16": "FP16", "fp8": "FP8", "int4": "INT4 (W4A16)", "fp4": "FP4 (NVFP4)"}
COLORS = {"bf16": "#257de0", "fp16": "#f47230", "fp8": "#00b894", "int4": "#f2a600", "fp4": "#ee7fac"}  # categorical slots 1-5
HATCH = {"bf16": "", "fp16": "//", "fp8": "..", "int4": "xx", "fp4": "\\\\"}
EXP8 = {"2b": (256, 2275.0), "9b": (32, 275.0)}  # (in flight, output tokens per second), Exp 8 BF16 control
USD_PER_HOUR = 0.854


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def mean_or_none(vals):
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def correct_flags(requests: list[dict], golds: list[str]) -> list[int | None]:
    """1/0 per request (None where the request failed), graded as in the benchmark."""
    from scripts.bench.common import grade
    return [int(grade(r["text"], g)) if r.get("ok") else None for r, g in zip(requests, golds)]


def paired_diff(fmt: list[int | None], ref: list[int | None], per_problem: int, resamples: int = 2000, seed: int = 0):
    """Accuracy difference (points) fmt - ref, paired by request, bootstrap 95% interval over problems.

    Requests that failed in either run are dropped. Returns {diff, lo, hi, half_width, excludes_zero, n}.
    """
    n_prob = len(fmt) // per_problem
    per = []
    for p in range(n_prob):
        idx = [p * per_problem + k for k in range(per_problem) if fmt[p * per_problem + k] is not None and ref[p * per_problem + k] is not None]
        if idx:
            per.append((sum(fmt[i] for i in idx), sum(ref[i] for i in idx), len(idx)))
    if not per:
        return None
    tot = sum(n for _, _, n in per)
    diff = 100 * (sum(a for a, _, _ in per) - sum(b for _, b, _ in per)) / tot
    rng, stats = random.Random(seed), []
    for _ in range(resamples):
        s = [per[rng.randrange(len(per))] for _ in per]
        t = sum(n for _, _, n in s)
        stats.append(100 * (sum(a for a, _, _ in s) - sum(b for _, b, _ in s)) / t)
    stats.sort()
    lo, hi = stats[int(0.025 * resamples)], stats[int(0.975 * resamples) - 1]
    return {"diff": diff, "lo": lo, "hi": hi, "half_width": (hi - lo) / 2, "excludes_zero": lo > 0 or hi < 0, "n": tot}


def agreement(ref: list[dict], other: list[dict]) -> dict | None:
    """Greedy outputs: exact-match rate and mean share of the reference text matched before the first difference."""
    pairs = [(a["text"], b["text"]) for a, b in zip(ref, other) if a.get("ok") and b.get("ok")]
    if not pairs:
        return None

    def first_diff(a, b):
        for i in range(min(len(a), len(b))):
            if a[i] != b[i]:
                return i
        return min(len(a), len(b))

    return {"exact_match": sum(a == b for a, b in pairs) / len(pairs),
            "prefix_share": mean(first_diff(a, b) / max(1, len(a)) for a, b in pairs), "n": len(pairs)}


def speed_verdict(a: dict, b: dict) -> str:
    """Rule: a speed difference counts only if it exceeds 5% and the spread between the two repeats."""
    if not a.get("steady_tps") or not b.get("steady_tps"):
        return "n/a"
    rel = a["steady_tps"] / b["steady_tps"] - 1
    spread = max(a.get("spread_rel") or 0, b.get("spread_rel") or 0)
    return "faster" if rel > 0.05 and rel > spread else "slower" if rel < -0.05 and -rel > spread else "same"


def load(data: Path, bench_path: Path | None):
    out: dict = {}
    golds = None
    if bench_path and bench_path.exists():
        golds = [json.loads(l)["answer"] for l in bench_path.read_text().splitlines() if l.strip()]
    for mkey, job in JOBS.items():
        rows = read_jsonl(data / job / "results" / "bench.jsonl")
        errs = read_jsonl(data / job / "errors.jsonl")
        by: dict = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by[r["variant"]][r["mode"]].append(r)
        reqdir = data / job / "requests"

        def req(variant, mode, fl, rep):
            return read_jsonl(reqdir / f"{variant}_{mkey}_{mode}_{fl}_{rep}.jsonl")

        info: dict = {}
        for v in FORMATS:
            d = by.get(v)
            if not d:
                reason = [e["error"] for e in errs if e["variant"] == v and e.get("model") in (mkey, None)]
                info[v] = {"status": "not run" if not reason else f"unsupported or failed: {reason[-1][:140]}"}
                continue
            sweep = sorted(d.get("prod_sweep", []), key=lambda r: r["in_flight"])
            prod = sorted(d.get("production", []), key=lambda r: r["repeat"])
            greedy = sorted(d.get("greedy", []), key=lambda r: r["repeat"])
            best = prod[0]["in_flight"] if prod else None
            e = {"status": "ok" if prod else "sweep only", "best_level": best,
                 "sweep": [{k: r.get(k) for k in ("in_flight", "steady_output_tokens_per_s", "output_tokens_per_s",
                                                  "hard_failed_requests", "deadline_dropped", "preemptions",
                                                  "peak_gpu_gb", "accuracy", "n_requests", "wall_seconds", "sweep_failed")}
                           for r in sweep]}
            if prod:
                st = [r["steady_output_tokens_per_s"] for r in prod if r.get("steady_output_tokens_per_s")]
                e.update(steady_tps=mean_or_none(st), steady_min=min(st) if st else None, steady_max=max(st) if st else None,
                         spread_rel=((max(st) - min(st)) / mean(st)) if len(st) > 1 else None,
                         wall_tps=mean_or_none(r.get("output_tokens_per_s") for r in prod),
                         accuracy=mean_or_none(r.get("accuracy") for r in prod),
                         usd_per_1k_correct=mean_or_none(r.get("usd_per_1k_correct_answers") for r in prod),
                         peak_gpu_gb=max((r.get("peak_gpu_gb") or 0) for r in prod),
                         weights_gb=prod[0].get("weights_gb"), kv_cache_gb=prod[0].get("kv_cache_gb"),
                         kv_concurrency_x=prod[0].get("max_concurrency_x"), load_seconds=prod[0].get("load_seconds"),
                         dtype=prod[0].get("dtype"), model_path=prod[0].get("model_path"),
                         max_num_seqs=prod[0].get("max_num_seqs") or (512 if mkey == "2b" else None), max_num_batched_tokens=prod[0].get("max_num_batched_tokens"),
                         max_num_seqs_tried=prod[0].get("max_num_seqs_tried"),
                         checkpoint_sha256=prod[0].get("checkpoint_sha256"),
                         failed_requests=sum(r.get("failed_requests") or 0 for r in prod),
                         mean_output_tokens=mean_or_none(r.get("mean_output_tokens") for r in prod),
                         share_length_stop=mean_or_none(r.get("share_stopped_by_length") for r in prod))
            e["_greedy"] = [(r["in_flight"], r["repeat"]) for r in greedy]
            e["_prod0"] = (best, 0)
            info[v] = e
        # accuracy guard and agreement against BF16
        ref = info.get("bf16", {})
        if golds and ref.get("best_level") is not None:
            per = 4
            g4 = [g for g in golds for _ in range(per)]
            ref_flags = correct_flags(req("bf16", "production", *ref["_prod0"][:1], 0), g4)
            for v in FORMATS:
                e = info[v]
                if e.get("status") != "ok":
                    continue
                flags = correct_flags(req(v, "production", e["best_level"], 0), g4)
                if len(flags) == len(ref_flags) == len(g4):
                    e["acc_vs_bf16"] = paired_diff(flags, ref_flags, per) if v != "bf16" else None
                if e["_greedy"] and ref["_greedy"]:
                    a = req("bf16", "greedy", ref["_greedy"][0][0], 0)
                    b = req(v, "greedy", e["_greedy"][0][0], 0)
                    e["greedy_agreement_vs_bf16"] = agreement(a, b) if v != "bf16" else None
            if len(ref["_greedy"]) > 1:
                a, b = req("bf16", "greedy", ref["_greedy"][0][0], 0), req("bf16", "greedy", ref["_greedy"][1][0], 1)
                ref["bf16_run_to_run_agreement"] = agreement(a, b)
        for v in FORMATS:
            if info[v].get("steady_tps") and ref.get("steady_tps") and v != "bf16":
                info[v]["speed_vs_bf16"] = info[v]["steady_tps"] / ref["steady_tps"] - 1
                info[v]["speed_verdict"] = speed_verdict(info[v], ref)
            info[v].pop("_greedy", None)
            info[v].pop("_prod0", None)
        # control check against Exp 8
        lvl, tps = EXP8[mkey]
        at = [r for r in ref.get("sweep", []) if r["in_flight"] == lvl]
        if at:
            v = at[0]["steady_output_tokens_per_s"]
            ref["control_vs_exp8"] = {"level": lvl, "exp8_tps": tps, "this_tps": v, "rel": v / tps - 1}
        if info.get("fp4", {}).get("status") == "not run":
            del info["fp4"]
        out[mkey] = info
    return out


def fmt(x, nd=0, none="–"):
    return none if x is None else f"{x:,.{nd}f}"


def tables_md(res: dict) -> str:
    lines = []
    for mkey in ("2b", "9b"):
        lines += [f"### {TITLES[mkey]}: production workload at each format's best in-flight level", "",
                  "| format | max-num-seqs | best in-flight | steady tok/s (repeat spread) | wall tok/s | vs BF16 | $ per 1k correct | weights GB | KV GB / x concurrency | accuracy % | acc. diff vs BF16 [95% CI] | greedy agreement vs BF16 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for v in res[mkey]:
            e = res[mkey][v]
            if e.get("status") != "ok":
                lines.append(f"| {LABELS[v]} | {e['status']} |" + " |" * 10)
                continue
            d = e.get("acc_vs_bf16")
            dtxt = "reference" if v == "bf16" else (f"{d['diff']:+.1f} [{d['lo']:+.1f}, {d['hi']:+.1f}] " + ("quality change" if d["excludes_zero"] else "no change detected, ±" + f"{d['half_width']:.1f}")) if d else "–"
            g = e.get("greedy_agreement_vs_bf16")
            gtxt = f"{100*g['exact_match']:.0f}% exact, {100*g['prefix_share']:.0f}% prefix" if g else ("–" if v != "bf16" else "–")
            rel, verdict = e.get("speed_vs_bf16"), e.get("speed_verdict")
            lines.append(f"| {LABELS[v]} | {e.get('max_num_seqs') or '–'} | {e['best_level']} | {fmt(e['steady_tps'])} ({fmt(e.get('steady_min'))}–{fmt(e.get('steady_max'))}) | {fmt(e['wall_tps'])} | "
                         f"{'–' if rel is None else f'{round(100*rel):+d}% ({verdict})'.replace('-0%', '0%').replace('+0%', '0%')} | "
                         f"{fmt(e['usd_per_1k_correct'], 3)} | {fmt(e.get('weights_gb'), 1)} | {fmt(e.get('kv_cache_gb'), 1)} / {fmt(e.get('kv_concurrency_x'), 1)} | "
                         f"{fmt(e['accuracy'], 1)} | {dtxt} | {gtxt} |")
        ref = res[mkey]["bf16"]
        if ref.get("bf16_run_to_run_agreement"):
            a = ref["bf16_run_to_run_agreement"]
            lines += ["", f"BF16 greedy run-to-run agreement: {100*a['exact_match']:.0f}% exact, {100*a['prefix_share']:.0f}% prefix (n={a['n']})."]
        if ref.get("control_vs_exp8"):
            c = ref["control_vs_exp8"]
            lines += [f"Control: BF16 at {c['level']} in flight {fmt(c['this_tps'])} tok/s vs Exp 8 {fmt(c['exp8_tps'])} ({100*c['rel']:+.0f}%)."]
        lines += ["", f"#### {TITLES[mkey]}: production-workload sweep (steady tok/s; failed/dropped requests; vLLM preemptions; peak GB)", "",
                  "| format | " + " | ".join(str(l) for l in (16, 32, 64, 128, 256, 512)) + " |", "|---|" + "---|" * 6]
        for v in res[mkey]:
            e = res[mkey][v]
            cells = {s["in_flight"]: s for s in e.get("sweep", [])}
            row = []
            for l in (16, 32, 64, 128, 256, 512):
                s = cells.get(l)
                if not s:
                    mns = e.get("max_num_seqs")
                    row.append("does not fit" if mns and l > mns else "not needed" if e.get("sweep") else "–")
                else:
                    flag = "" if not (s.get("hard_failed_requests") or s.get("deadline_dropped")) else f" (failed {s.get('hard_failed_requests')}, capped {s.get('deadline_dropped')})"
                    row.append(f"{fmt(s['steady_output_tokens_per_s'])}{flag}; pre {fmt(s.get('preemptions'))}; {fmt(s.get('peak_gpu_gb'), 1)}")
            lines.append(f"| {LABELS[v]} | " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def slide_figure(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "black", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#191919"})
    fig = plt.figure(figsize=(13.33, 7.5), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 2.2], hspace=0.12, wspace=0.12, left=0.07, right=0.98, top=0.78, bottom=0.115)
    fig.text(0.07, 0.945, "Number format and generation speed on one L4", fontsize=22, fontweight="bold", ha="left")
    fig.text(0.07, 0.895, "Output tokens per second at each format's best in-flight level. Same workload, same recipe, both models.",
             fontsize=12.5, color="#666666", ha="left")
    for col, mkey in enumerate(("2b", "9b")):
        ax = fig.add_subplot(gs[0, col])
        okf = [v for v in res[mkey] if res[mkey][v].get("status") == "ok"]
        top = max([res[mkey][v]["steady_tps"] for v in okf] or [1])
        ax.set_ylim(0, top * 1.25)
        ax.set_xlim(-0.55, len(res[mkey]) - 0.45)
        for i, v in enumerate(res[mkey]):
            e = res[mkey][v]
            if e.get("status") != "ok":
                if e.get("status") == "sweep only" and e.get("sweep"):
                    sw = max(r["steady_output_tokens_per_s"] or 0 for r in e["sweep"])
                    ax.text(i, top * 0.03, f"sweep only\n(max {sw:,.0f} tok/s)\nno accuracy run", ha="center", fontsize=10, color="#666666")
                else:
                    ax.text(i, top * 0.03, "not run" if e.get("status") == "not run" else "unsupported", ha="center", fontsize=11, color="#666666")
                continue
            ax.bar(i, e["steady_tps"], width=0.62, color=COLORS[v], hatch=HATCH[v], edgecolor="white", linewidth=0)
            lo, hi = e.get("steady_min"), e.get("steady_max")
            if lo is not None and hi is not None and hi > lo:
                ax.plot([i, i], [lo, hi], color="#191919", lw=1.5)
            rel = e.get("speed_vs_bf16")
            label = f"{e['steady_tps']:,.0f}" + ("" if rel is None else "\n" + (f"{round(100*rel):+d}%" if round(100*rel) else "0%"))
            ax.text(i, (hi or e["steady_tps"]) + top * 0.015, label, ha="center", va="bottom", fontsize=13, fontweight="bold", color="#191919")
            ax.text(i, top * 0.035, f"{e['best_level']} in flight", ha="center", va="bottom", fontsize=10, fontweight="bold",
                    color="#0b0b0b" if v == "int4" else "white", bbox=dict(boxstyle="round,pad=0.2", fc=COLORS[v], ec="none"))
        ax.set_xticks(range(len(res[mkey])), [LABELS[v] for v in res[mkey]], fontsize=12)
        ax.set_title(TITLES[mkey], fontsize=15, loc="left", fontweight="bold", pad=10)
        ax.set_ylabel("output tokens / s" if col == 0 else "", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e7e7e7", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#666666")
        # values under each bar, same x positions
        tb = fig.add_subplot(gs[1, col], sharex=ax)
        tb.axis("off")
        tb.set_ylim(0, 4)
        names = ["$ per 1,000 correct answers", "weights GB (KV cache capacity in 4k-token requests)", "accuracy vs BF16, points [95% CI]", "most sequences the server held (max-num-seqs)"]
        for r, name in enumerate(names):
            y = 4 - r - 0.12
            tb.text(-0.55, y, name, ha="left", va="top", fontsize=9.5, color="#666666")
            for i, v in enumerate(res[mkey]):
                e = res[mkey][v]
                d = e.get("acc_vs_bf16") if e.get("status") == "ok" else None
                if e.get("status") != "ok":
                    txt = "–"
                elif r == 0:
                    txt = f"${e['usd_per_1k_correct']:.2f}" if e.get("usd_per_1k_correct") else "–"
                elif r == 1:
                    txt = f"{e['weights_gb']:.1f} ({e['kv_concurrency_x']:.0f}x)" if e.get("kv_concurrency_x") and e.get("weights_gb") else "–"
                elif r == 3:
                    txt = str(e.get("max_num_seqs") or "–")
                else:
                    txt = "reference" if v == "bf16" else (f"{d['diff']:+.1f}\n[{d['lo']:+.1f}, {d['hi']:+.1f}]" if d else "–")
                tb.text(i, y - 0.28, txt, ha="center", va="top", fontsize=10.5 if r == 2 else 11, linespacing=1.15, color="#191919", fontweight="bold" if r == 2 and d and d["excludes_zero"] else "normal")
            if r:
                tb.plot([-0.55, len(res[mkey]) - 0.45], [4 - r, 4 - r], color="#e7e7e7", lw=0.8)
    fig.text(0.07, 0.022, "One NVIDIA L4, vLLM, 250 MATH training problems x 4 samples (accuracy interval: bootstrap over problems, paired with BF16), $0.854/h.\n"
                          "Weight-only INT4 (GPTQ) is dequantized to 16-bit on this GPU: it saves memory, not arithmetic. Not in the paper. Training on quantized data was not tested.",
             fontsize=9.5, color="#666666", ha="left", va="bottom")
    fig.savefig(out.with_suffix(".png"), dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def backup_figure(res: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13.33, 5.6), facecolor="white")
    for ax, mkey in zip(axes, ("2b", "9b")):
        for v in res[mkey]:
            sw = res[mkey][v].get("sweep") or []
            if not sw:
                continue
            ax.plot([s["in_flight"] for s in sw], [s["steady_output_tokens_per_s"] for s in sw], marker="o", ms=6, lw=2,
                    color=COLORS[v], label=LABELS[v])
            best = res[mkey][v].get("best_level")
            for s in sw:
                if s["in_flight"] == best:
                    ax.plot([best], [s["steady_output_tokens_per_s"]], marker="o", ms=12, mfc="none", mec="#191919", mew=1.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 32, 64, 128, 256, 512], ["16", "32", "64", "128", "256", "512"])
        ax.set_title(TITLES[mkey], loc="left", fontweight="bold", fontsize=14)
        ax.set_xlabel("requests in flight")
        ax.set_ylabel("steady output tokens / s")
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e7e7e7", lw=0.8)
        ax.legend(frameon=False)
    fig.suptitle("Tokens per second against requests in flight (circled: level chosen by rule)", x=0.06, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out.with_suffix(".png"), dpi=200, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--bench", default=None, help="data/bench250.jsonl (gold answers, for the paired accuracy comparison)")
    a = ap.parse_args()
    data, out = Path(a.data_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bench = Path(a.bench) if a.bench else data / "bench250.jsonl"
    res = load(data, bench)
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=str))
    md = tables_md(res)
    (out / "tables.md").write_text(md)
    print(md)
    slide_figure(res, out / "slide")
    backup_figure(res, out / "backup_sweep")


if __name__ == "__main__":
    main()
