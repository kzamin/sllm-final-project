"""GPU-hour and dollar budgets for sampling (Experiment 8, Part D). No GPU needed.

    python scripts/exp08_budget.py <summary.json from exp08_results.py> <pools_dir> <out_dir>

<pools_dir> has runs/<pool>/shard_*.jsonl for Experiment 6's pools (rows: id, sample_idx, correct). Rates come from
the production cells of the vLLM variants (steady-state is not used here: a budget is wall-clock, so answers per
second over the whole cell). Everything is ours, not the paper's: the paper matches sampling by FLOPs.

Reported:
  - GPU-hours and dollars to generate the 1,000-problem training sets (29 WC and 7 SE samples per problem) per variant
  - the GPU-hour-matched WC:SE sampling ratio per variant, next to the FLOP-matched 29:7 (4.1) and the paper's 3
  - coverage (share of problems with at least one correct sample) and correct samples per problem at equal GPU-hours,
    using the pools at k samples per problem (the pools hold 29 WC and 7 SE samples per problem, which bounds the range)
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

USD_PER_HOUR = 0.854
PROBLEMS = 1000
WC_N, SE_N = 29, 7  # samples per problem in the training sets
POOLS = {"wc": ["pilot_wc100", "e4_wc_p101_250", "e4_wc_p251_500", "e6_wc_p501_1000"],
         "se": ["pilot_se100", "e4_se_p101_250", "e4_se_p251_500", "e6_se_p501_1000"]}
TRAIN_HOURS = 1.1  # 0.8B student, 1,000 steps (Experiment 6/7 timings: 60-66 min)


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def pool_counts(pools_dir: Path, arm: str, cap: int) -> list[tuple[int, int]]:
    """(n, c) per problem over the arm's pools, using sample_idx < cap."""
    per: dict[str, list[int]] = defaultdict(list)
    for pool in POOLS[arm]:
        for shard in sorted((pools_dir / "runs" / pool).glob("shard_*.jsonl")):
            for r in read_jsonl(shard):
                if r["sample_idx"] < cap:
                    per[r["id"]].append(1 if r.get("correct") else 0)
    return [(len(v), sum(v)) for v in per.values()]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that k samples drawn without replacement from n contain a correct one."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def coverage(counts: list[tuple[int, int]], k: int) -> float:
    return 100 * sum(pass_at_k(n, c, min(k, n)) for n, c in counts) / len(counts)


def main() -> None:
    summary = json.loads(Path(sys.argv[1]).read_text())
    pools_dir, out_dir = Path(sys.argv[2]), Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = {m: {e["variant"]: e for e in summary["e8_vllm"]["summary"][m]["variants"] if "answers_per_s" in e}
                for m in ("2b", "9b")}
    rows = []
    for name in dict.fromkeys([*variants["2b"], *variants["9b"]]):
        wc, se = variants["2b"].get(name), variants["9b"].get(name)
        row: dict = {"variant": name}
        for tag, e in (("wc", wc), ("se", se)):
            if e:
                aps = e["answers_per_s"][0]
                row[f"{tag}_answers_per_s"] = aps
                row[f"{tag}_hours_for_training_set"] = (WC_N if tag == "wc" else SE_N) * PROBLEMS / aps / 3600
        if wc and se:
            row["gpu_hour_ratio_wc_to_se"] = wc["answers_per_s"][0] / se["answers_per_s"][0]
            hours = row["wc_hours_for_training_set"] + row["se_hours_for_training_set"]
            row["sampling_hours_both_sets"] = hours
            row["usd_both_sets"] = hours * USD_PER_HOUR
        rows.append(row)
    result: dict = {"variants": rows, "flop_ratio": WC_N / SE_N, "paper_ratio": 3}

    # Coverage per GPU-hour, for the BF16 control and the fastest measured variant of each model.
    counts = {"wc": pool_counts(pools_dir, "wc", WC_N), "se": pool_counts(pools_dir, "se", SE_N)}
    result["pool_problems"] = {a: len(c) for a, c in counts.items()}
    best = {}
    for tag, m in (("wc", "2b"), ("se", "9b")):
        vs = sorted(variants[m].values(), key=lambda e: -e["answers_per_s"][0])
        best[tag] = vs[0]["variant"] if vs else None
    result["fastest_variant"] = best
    curves = []
    for label, pick in (("control (bf16)", lambda t: "bf16"), ("fastest measured", lambda t: best[t])):
        rates = {}
        for tag, m in (("wc", "2b"), ("se", "9b")):
            e = variants[m].get(pick(tag))
            rates[tag] = e["answers_per_s"][0] if e else None
        if not all(rates.values()):
            continue
        for hours in (0.25, 0.5, 0.75, 1.0, 1.5):
            point: dict = {"setting": label, "gpu_hours": hours, "usd": hours * USD_PER_HOUR}
            for tag, cap in (("wc", WC_N), ("se", SE_N)):
                k = hours * 3600 * rates[tag] / PROBLEMS  # samples per problem the budget buys over 1,000 problems
                kk = int(k)
                point[f"{tag}_samples_per_problem"] = k
                point[f"{tag}_in_pool_range"] = kk <= cap
                point[f"{tag}_coverage_pct"] = coverage(counts[tag], min(kk, cap)) if kk >= 1 else 0.0
                n_c = counts[tag]
                point[f"{tag}_correct_per_problem"] = min(k, cap) * sum(c / n for n, c in n_c) / len(n_c)
            curves.append(point)
    result["coverage_per_budget"] = curves
    result["pipeline_hours_note"] = {"train_hours": TRAIN_HOURS,
                                     "per_student": "sampling hours for the WC or SE set plus training, evals excluded"}
    (out_dir / "budget.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{'variant':<18}{'WC h':>7}{'SE h':>7}{'both $':>8}{'WC:SE rate':>11}")
    for r in rows:
        print(f"{r['variant']:<18}{r.get('wc_hours_for_training_set', float('nan')):>7.2f}{r.get('se_hours_for_training_set', float('nan')):>7.2f}"
              f"{r.get('usd_both_sets', float('nan')):>8.2f}{r.get('gpu_hour_ratio_wc_to_se', float('nan')):>11.2f}")
    print(f"FLOP-matched ratio {WC_N}:{SE_N} = {WC_N / SE_N:.1f}; paper about 3")
    for p in curves:
        print(f"{p['setting']:<18} {p['gpu_hours']:>5.2f} h  WC k={p['wc_samples_per_problem']:.1f} cov {p['wc_coverage_pct']:.1f}%"
              f"   SE k={p['se_samples_per_problem']:.1f} cov {p['se_coverage_pct']:.1f}%")


if __name__ == "__main__":
    main()
