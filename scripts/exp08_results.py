"""Tables and figures for Experiment 8 (variant benchmark).

    python scripts/exp08_results.py <data_dir> <out_dir>

<data_dir> holds runs copied from the bucket: <data_dir>/e8_vllm/results/bench.jsonl, .../requests/*.jsonl, and so on
(gcloud storage rsync -r gs://scaling-llms-513902-sllm/runs/e8_vllm <data_dir>/e8_vllm). Writes summary.json,
tables.md and figures (PNG and PDF) to <out_dir>. Prints one small table per job and model.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

JOBS = ["e8_smoke", "e8_vllm", "e8_trtllm", "e8_sglang", "e8_sglang_tuned", "e8_vllm_tail"]
MODELS = ("2b", "9b")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def agg(rows: list[dict], key: str):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return (mean(vals), min(vals), max(vals)) if vals else (None, None, None)


def first_divergence(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def agreement(ref: list[dict], other: list[dict]) -> dict | None:
    """Greedy output agreement per request: exact match rate and mean share of the reference matched before the
    first different character. Requests that failed in either run are dropped."""
    pairs = [(a["text"], b["text"]) for a, b in zip(ref, other) if a.get("ok") and b.get("ok")]
    if not pairs:
        return None
    exact = sum(a == b for a, b in pairs) / len(pairs)
    prefix = mean(first_divergence(a, b) / max(1, len(a)) for a, b in pairs)
    return {"exact_match": exact, "prefix_share_before_divergence": prefix, "n": len(pairs)}


def cluster_ci(correct: list[int], per_problem: int, resamples: int = 2000, seed: int = 0) -> list[float] | None:
    """95% interval of accuracy (%), resampling problems (requests of one problem stay together)."""
    if not correct:
        return None
    groups = [correct[i:i + per_problem] for i in range(0, len(correct), per_problem)]
    rng = random.Random(seed)
    stats = []
    for _ in range(resamples):
        s = [x for g in (rng.choice(groups) for _ in groups) for x in g]
        stats.append(100 * sum(s) / len(s))
    stats.sort()
    return [stats[int(0.025 * resamples)], stats[int(0.975 * resamples)]]


def build(data: Path) -> dict:
    out: dict = {}
    golds = {}
    gp = data / "bench250.jsonl"
    if gp.exists():
        from scripts.bench.common import grade  # run from the repo root
        golds = {r["id"]: r["answer"] for r in read_jsonl(gp)}
        order = [r["id"] for r in read_jsonl(gp)]
    base_rows = read_jsonl(data / "e8_vllm" / "results" / "bench.jsonl")
    base_ctrl = {m: [r for r in base_rows if r["variant"] == "bf16" and r["model"] == m and r["mode"] == "production"]
                 for m in MODELS}
    for job in JOBS:
        root = data / job
        rows = read_jsonl(root / "results" / "bench.jsonl")
        if not rows:
            continue
        errors = read_jsonl(root / "errors.jsonl")
        summary: dict = {}
        for model in MODELS:
            mrows = [r for r in rows if r["model"] == model]
            variants = list(dict.fromkeys(r["variant"] for r in mrows))
            control = [r for r in mrows if r["variant"] == "bf16" and r["mode"] == "production"]
            ctrl_src = control or base_ctrl[model]  # other jobs are compared with e8_vllm's BF16 control
            ctrl_steady = agg(ctrl_src, "steady_output_tokens_per_s")[0]
            ctrl_wall = agg(ctrl_src, "output_tokens_per_s")[0]
            ref_path = lambda v, rep: root / "requests" / f"{v}_{model}_greedy_{_flight(mrows, v, 'greedy')}_{rep}.jsonl"
            ref = read_jsonl(ref_path("bf16", 0)) if control else []
            table = []
            for v in variants:
                prod = [r for r in mrows if r["variant"] == v and r["mode"] == "production"]
                greedy = [r for r in mrows if r["variant"] == v and r["mode"] == "greedy"]
                entry: dict = {"variant": v, "repeats": len(prod)}
                if prod:
                    for key in ("output_tokens_per_s", "steady_output_tokens_per_s", "answers_per_s", "correct_answers_per_s",
                                "usd_per_1k_correct_answers", "accuracy", "mean_output_tokens", "ttft_p95", "tpot_p50",
                                "joules_per_output_token", "prefix_cache_hit_rate", "spec_acceptance_rate",
                                "spec_mean_accepted_tokens", "peak_gpu_gb", "kv_cache_gb", "max_concurrency_x",
                                "load_seconds"):
                        entry[key] = agg(prod, key)
                    entry["failed_requests"] = sum(r["failed_requests"] for r in prod)
                    entry["in_flight"] = prod[0]["in_flight"]
                    entry["partial"] = any(r.get("partial") for r in prod)
                    if golds:
                        res = read_jsonl(root / "requests" / f"{v}_{model}_production_{prod[0]['in_flight']}_0.jsonl")
                        per = max(1, len(res) // len(order)) if res else 1
                        corr = [int(r.get("ok") and grade(r["text"], golds[order[i // per]])) for i, r in enumerate(res)
                                if r.get("ok")] if len(res) == per * len(order) and not entry["failed_requests"] else []
                        entry["accuracy_ci"] = cluster_ci(corr, per) if corr else None
                    s = entry["steady_output_tokens_per_s"][0]
                    entry["speedup_steady_vs_bf16"] = s / ctrl_steady if s and ctrl_steady else None
                    w = entry["output_tokens_per_s"][0]
                    entry["speedup_wall_vs_bf16"] = w / ctrl_wall if w and ctrl_wall else None
                if greedy and ref:
                    g = read_jsonl(ref_path(v, 0))
                    entry["greedy_vs_control"] = agreement(ref, g) if v != "bf16" else None
                    if v == "bf16" and len(greedy) > 1:
                        entry["control_vs_control"] = agreement(ref, read_jsonl(ref_path("bf16", 1)))
                    entry["greedy_accuracy"] = greedy[0].get("accuracy")
                table.append(entry)
            summary[model] = {"control": {"steady": ctrl_steady, "wall": ctrl_wall}, "variants": table}
        out[job] = {"summary": summary, "errors": errors,
                    "sweep": [r for r in rows if r["mode"] == "sweep"]}
    return out


def _flight(rows: list[dict], variant: str, mode: str) -> int | None:
    for r in rows:
        if r["variant"] == variant and r["mode"] == mode:
            return r["in_flight"]
    return None


def fmt(x, d=1):
    return "-" if x is None else f"{x:,.{d}f}"


def tables(out: dict) -> str:
    lines = []
    for job, data in out.items():
        for model in MODELS:
            vs = data["summary"].get(model, {}).get("variants", [])
            if not vs:
                continue
            lines.append(f"\n{job} {model.upper()} generator, production workload (mean of repeats)")
            lines.append(f"{'variant':<18}{'n':>2}{'flight':>7}{'steady tok/s':>13}{'wall tok/s':>11}{'x ctrl':>7}{'$/1k correct':>13}"
                         f"{'acc %':>7}{'95% CI':>12}{'len':>6}{'accept':>7}{'greedy=':>8}{'fail':>5}")
            for e in vs:
                if "steady_output_tokens_per_s" not in e:
                    continue
                gm = (e.get("greedy_vs_control") or e.get("control_vs_control") or {}).get("exact_match")
                lines.append(f"{e['variant']:<18}{e['repeats']:>2}{e.get('in_flight', ''):>7}"
                             f"{fmt(e['steady_output_tokens_per_s'][0], 0):>13}{fmt(e['output_tokens_per_s'][0], 0):>11}"
                             f"{fmt(e.get('speedup_steady_vs_bf16'), 2):>7}{fmt(e['usd_per_1k_correct_answers'][0], 3):>13}"
                             f"{fmt(e['accuracy'][0]):>7}{(' [%.0f,%.0f]' % tuple(e['accuracy_ci'])) if e.get('accuracy_ci') else '':>12}{fmt(e['mean_output_tokens'][0], 0):>6}"
                             f"{fmt(e['spec_acceptance_rate'][0], 2):>7}{fmt(None if gm is None else 100 * gm, 0):>8}{e['failed_requests']:>5}")
        for err in data["errors"]:
            lines.append(f"  ERROR {err.get('variant')}/{err.get('model')}: {err['error'][:140]}")
    return "\n".join(lines)


def figures(out: dict, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    def save(fig, stem):
        fig.tight_layout()
        for ext in (".png", ".pdf"):
            fig.savefig(fig_dir / f"{stem}{ext}", dpi=300)
        plt.close(fig)

    for job in ("e8_vllm", "e8_sglang", "e8_trtllm"):
        if job not in out:
            continue
        summ = out[job]["summary"]
        for key, ylabel, stem in (("steady_output_tokens_per_s", "output tokens per second (steady state)", "tokens"),
                                  ("usd_per_1k_correct_answers", "USD per 1,000 correct answers", "cost")):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
            for ax, model in zip(axes, MODELS):
                vs = [e for e in summ.get(model, {}).get("variants", []) if key in e and e[key][0] is not None]
                for i, e in enumerate(vs):
                    m, lo, hi = e[key]
                    ax.bar(i, m, color="#0072B2" if e["variant"].startswith("bf16") else "#D55E00",
                           yerr=[[m - lo], [hi - m]] if e["repeats"] > 1 else None, capsize=3)
                ax.set_xticks(range(len(vs)))
                ax.set_xticklabels([e["variant"] for e in vs], rotation=40, ha="right", fontsize=8)
                ax.set_title(f"{model.upper()} generator")
                ax.set_ylabel(ylabel)
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", alpha=0.25)
            save(fig, f"{job}_{stem}")
        sweeps = out[job]["sweep"]
        if sweeps:
            fig, axes = plt.subplots(2, 2, figsize=(11, 7))
            for col, model in enumerate(MODELS):
                for variant in dict.fromkeys(r["variant"] for r in sweeps if r["model"] == model):
                    pts = sorted((r["in_flight"], r.get("steady_output_tokens_per_s"), r.get("tpot_p50"))
                                 for r in sweeps if r["model"] == model and r["variant"] == variant)
                    axes[0][col].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=variant)
                    axes[1][col].plot([p[0] for p in pts], [p[2] and 1000 * p[2] for p in pts], marker="o", label=variant)
                axes[0][col].set_title(f"{model.upper()} generator")
                axes[0][col].set_ylabel("output tokens per second")
                axes[1][col].set_ylabel("time per output token, p50 (ms)")
                for ax in axes[:, col]:
                    ax.set_xscale("log", base=2)
                    ax.set_xlabel("requests in flight")
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.grid(alpha=0.25)
                axes[0][col].legend(frameon=False, fontsize=7)
            save(fig, f"{job}_load_sweep")


def main() -> None:
    data, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    out = build(data)
    text = tables(out)
    print(text)
    (out_dir / "tables.txt").write_text(text + "\n")
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, default=str) + "\n")
    figures(out, out_dir / "figures")


if __name__ == "__main__":
    main()
