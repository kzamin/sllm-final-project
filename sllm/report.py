"""Write reports/midpoint.md and the coverage plot from finished jobs."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from sllm.config import load_config, setup_logging
from sllm.data import read_jsonl
from sllm.metrics import (
    MATCHED_PAIRS,
    accuracy_by_level,
    coverage_diversity_by_level,
    flop_ratio,
    gpu_time_ratio,
    length_adjusted_ratio,
    mean_coverage,
    mean_diversity,
    per_sample_accuracy,
    solution_cost,
)
from sllm.storage import Storage

logger = logging.getLogger(__name__)

ROLES = {
    "wc": "WC teacher",
    "se": "SE teacher",
    "t_small": "teacher candidate (0.8B)",
    "t_mid": "teacher candidate (4B)",
    "student_old": "student (Qwen3-1.7B)",
    "student_tiny": "student candidate (Qwen3-0.6B)",
}

STUDENT_ACC_MAX = 0.60
GAP_MIN = 0.05
SE_COVERAGE_MAX = 0.90
CONTAM_MAX = 0.05
PIPELINE_LABEL = "100 steps on 50 problems, one seed: pipeline check, not a result."


def _pct(value: float) -> str:
    if value != value:  # NaN
        return "n/a"
    return f"{100 * value:.1f}%"


def _num(value: float, digits: int = 2) -> str:
    if value != value:
        return "n/a"
    return f"{value:.{digits}f}"


def evaluate_gates(
    student_acc: float | None,
    gap: float | None,
    se_coverage_10: float | None,
    contam_rates: dict[str, float],
) -> list[dict]:
    gates = []
    if student_acc is None:
        gates.append({"name": "Student accuracy below 60%", "passed": False, "detail": "missing"})
    else:
        gates.append(
            {
                "name": "Student accuracy below 60%",
                "passed": student_acc < STUDENT_ACC_MAX,
                "detail": _pct(student_acc),
            }
        )
    if gap is None:
        gates.append(
            {
                "name": "SE minus WC per-sample accuracy at least 5 points",
                "passed": False,
                "detail": "missing",
            }
        )
    else:
        gates.append(
            {
                "name": "SE minus WC per-sample accuracy at least 5 points",
                "passed": gap >= GAP_MIN,
                "detail": f"{100 * gap:.1f} points",
            }
        )
    if se_coverage_10 is None:
        gates.append({"name": "SE coverage@10 below 90%", "passed": False, "detail": "missing"})
    else:
        gates.append(
            {
                "name": "SE coverage@10 below 90%",
                "passed": se_coverage_10 < SE_COVERAGE_MAX,
                "detail": _pct(se_coverage_10),
            }
        )
    if not contam_rates:
        gates.append(
            {
                "name": "Contamination match rate below 5%",
                "passed": False,
                "detail": "missing",
            }
        )
    else:
        parts = [f"{name} {_pct(rate)}" for name, rate in contam_rates.items()]
        flagged = [name for name, rate in contam_rates.items() if rate >= CONTAM_MAX]
        detail = ", ".join(parts)
        if flagged:
            detail += f"; FLAG {', '.join(flagged)}"
        gates.append(
            {
                "name": "Contamination match rate below 5%",
                "passed": not flagged,
                "detail": detail,
            }
        )
    return gates


def render_markdown(bundle: dict) -> str:
    lines = ["# Midpoint report", ""]
    lines.extend(_section_saturation(bundle))
    lines.extend(_section_gates(bundle))
    lines.extend(_section_ratios(bundle))
    lines.extend(_section_coverage(bundle))
    lines.extend(_section_poc(bundle))
    lines.extend(_section_facts(bundle))
    return "\n".join(lines).rstrip() + "\n"


def _section_saturation(bundle: dict) -> list[str]:
    lines = ["## 1. Saturation table", "", "| Model | Role | MATH-500 4-shot greedy | " + " | ".join(f"L{i}" for i in range(1, 6)) + " |", "|---|---|---:|" + "---:|" * 5]
    for row in bundle["saturation"]:
        levels = row["by_level"]
        cells = " | ".join(_pct(levels.get(i, float("nan"))) for i in range(1, 6))
        lines.append(f"| {row['model']} | {row['role']} | {_pct(row['accuracy'])} | {cells} |")
    if not bundle["saturation"]:
        lines.append("| n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
    lines.append("")
    return lines


def _section_gates(bundle: dict) -> list[str]:
    lines = ["## 2. Gate results", ""]
    for gate in bundle["gates"]:
        mark = "PASS" if gate["passed"] else "FAIL"
        lines.append(f"- {gate['name']}: {mark} ({gate['detail']})")
    lines.append("")
    return lines


def _section_ratios(bundle: dict) -> list[str]:
    ratios = bundle["ratios"]
    se = ratios["se"]
    wc = ratios["wc"]
    lines = [
        "## 3. Compute ratio",
        "",
        f"GPU: {ratios.get('gpu') or 'unknown'}",
        "",
        "| | SE | WC |",
        "|---|---:|---:|",
        f"| Model | {se['model']} | {wc['model']} |",
        f"| Tokens per solution | {_num(se['tokens_per_solution'], 1)} | {_num(wc['tokens_per_solution'], 1)} |",
        f"| GPU-seconds per solution | {_num(se['gpu_seconds_per_solution'], 3)} | {_num(wc['gpu_seconds_per_solution'], 3)} |",
        "",
        "| Ratio | Value |",
        "|---|---:|",
        f"| FLOP | {_num(ratios['flop'])} |",
        f"| Length-adjusted | {_num(ratios['length_adjusted'])} |",
        f"| GPU-time | {_num(ratios['gpu_time'])} |",
        "",
    ]
    return lines


def _section_coverage(bundle: dict) -> list[str]:
    lines = [
        "## 4. Coverage and diversity",
        "",
        "Matched pairs use the unbiased coverage estimator on the full pool, and diversity on the first k samples.",
        "",
        "| SE k | WC k | SE coverage | WC coverage | SE diversity | WC diversity |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for pair in bundle["pairs"]:
        lines.append(
            "| {se_k} | {wc_k} | {se_c} | {wc_c} | {se_d} | {wc_d} |".format(
                se_k=pair["se_k"],
                wc_k=pair["wc_k"],
                se_c=_pct(pair["se_coverage"]),
                wc_c=_pct(pair["wc_coverage"]),
                se_d=_num(pair["se_diversity"]),
                wc_d=_num(pair["wc_diversity"]),
            )
        )
    lines.append("")
    lines.append("By MATH level, for each matched pair:")
    lines.append("")
    for pair in bundle["by_level_pairs"]:
        lines.append(f"SE k={pair['se_k']}, WC k={pair['wc_k']}")
        lines.append("")
        lines.append("| Level | SE coverage | WC coverage | SE diversity | WC diversity |")
        lines.append("|---:|---:|---:|---:|---:|")
        for level in range(1, 6):
            row = pair["levels"].get(level) or pair["levels"].get(str(level)) or {}
            lines.append(
                f"| {level} | {_pct(row.get('se_coverage', float('nan')))} | {_pct(row.get('wc_coverage', float('nan')))} | {_num(row.get('se_diversity', float('nan')))} | {_num(row.get('wc_diversity', float('nan')))} |"
            )
        lines.append("")
    lines.append("Plot: [coverage_vs_k.png](coverage_vs_k.png)")
    lines.append("")
    return lines


def _section_poc(bundle: dict) -> list[str]:
    poc = bundle["poc"]
    lines = [
        "## 5. Proof of concept",
        "",
        PIPELINE_LABEL,
        "",
        "| Student | MATH-500 zero-shot greedy | SFT examples | Problems covered |",
        "|---|---:|---:|---:|",
        f"| Untuned | {_pct(poc['untuned'])} |  |  |",
        f"| Trained on WC | {_pct(poc['wc'])} | {poc['sft_wc_examples']} | {poc['sft_wc_problems']} |",
        f"| Trained on SE | {_pct(poc['se'])} | {poc['sft_se_examples']} | {poc['sft_se_problems']} |",
        "",
    ]
    return lines


def _section_facts(bundle: dict) -> list[str]:
    lines = ["## 6. Run facts", ""]
    for warning in bundle.get("length_warnings") or []:
        lines.append(f"- WARNING: {warning}")
    lines.append("")
    lines.append("| Job | GPU | Code | Wall clock (s) | Libraries |")
    lines.append("|---|---|---|---:|---|")
    for run in bundle["runs"]:
        versions = run.get("versions") or {}
        lib = ", ".join(f"{key} {value}" for key, value in versions.items())
        lines.append(
            f"| {run['job']} | {run.get('gpu') or ''} | {run.get('code_version') or ''} | {_num(float(run.get('seconds') or 0), 1)} | {lib} |"
        )
    lines.append("")
    return lines


def plot_coverage(bundle: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    for series in bundle["plot"]:
        axis.plot(series["x"], series["y"], marker="o", label=series["label"])
    axis.set_xlabel("Compute (WC-sample equivalents)")
    axis.set_ylabel("Coverage")
    axis.set_ylim(0, 1)
    axis.set_title("Coverage at matched compute")
    axis.legend()
    axis.grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _read_job_rows(storage: Storage, job: str) -> list[dict]:
    rows = []
    for name in sorted(storage.list(f"runs/{job}")):
        if name.startswith("shard_") and name.endswith(".jsonl"):
            rows.extend(read_jsonl(storage.ensure_local(f"runs/{job}/{name}")))
    return rows


def _read_metas(storage: Storage, job: str) -> list[dict]:
    metas = []
    for name in sorted(storage.list(f"runs/{job}")):
        if name.startswith("shard_") and name.endswith(".meta.json"):
            metas.append(json.loads(storage.ensure_local(f"runs/{job}/{name}").read_text(encoding="utf-8")))
    return metas


def _read_manifest(storage: Storage, job: str) -> dict:
    path = storage.ensure_local(f"runs/{job}/manifest.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _wall_seconds(manifest: dict) -> float:
    if "training_seconds" in manifest:
        return float(manifest["training_seconds"])
    if manifest.get("generate_seconds") is not None and "started_at" not in manifest:
        return float(manifest["generate_seconds"])
    start = manifest.get("started_at")
    end = manifest.get("ended_at")
    if start and end:
        try:
            return (datetime.fromisoformat(end) - datetime.fromisoformat(start)).total_seconds()
        except ValueError:
            pass
    return float(manifest.get("generate_seconds") or manifest.get("training_seconds") or 0.0)


def _id_levels(storage: Storage, rel: str) -> dict[str, object]:
    return {row["id"]: row.get("level") for row in read_jsonl(storage.ensure_local(rel))}


def _match_rate(rows: list[dict]) -> float:
    if not rows:
        return float("nan")
    hits = 0
    for row in rows:
        if "match" in row:
            hits += int(bool(row["match"]))
        else:
            hits += int(bool(row.get("correct")))
    return hits / len(rows)


def _require_done(storage: Storage, jobs: list[str]) -> None:
    missing = [job for job in jobs if not storage.exists(f"runs/{job}/DONE")]
    if missing:
        raise SystemExit("report is missing finished jobs: " + ", ".join(missing))


def load_bundle(cfg: dict, storage: Storage) -> dict:
    jobs = cfg["jobs"]
    needed = [name for name, job in jobs.items() if job.get("stage") in ("sample", "contamination", "train", "build_sft")]
    _require_done(storage, needed)

    levels_test = _id_levels(storage, "data/math500.jsonl")
    levels_pilot = _id_levels(storage, "data/pilot500.jsonl")
    params = cfg["flop_params_billion"]

    saturation = []
    for name, job in jobs.items():
        if not name.startswith("base_"):
            continue
        rows = _read_job_rows(storage, name)
        model_key = job["model"]
        saturation.append(
            {
                "job": name,
                "model": job.get("model_path") or cfg["models"].get(model_key, model_key),
                "role": ROLES.get(model_key, model_key),
                "accuracy": per_sample_accuracy(rows),
                "by_level": accuracy_by_level(rows, levels_test),
                "model_key": model_key,
            }
        )

    se_rows = _read_job_rows(storage, "pilot_se")
    wc_rows = _read_job_rows(storage, "pilot_wc")
    se_cost = solution_cost(_read_metas(storage, "pilot_se"))
    wc_cost = solution_cost(_read_metas(storage, "pilot_wc"))
    se_key = jobs["pilot_se"]["model"]
    wc_key = jobs["pilot_wc"]["model"]
    ratio = flop_ratio(params[se_key], params[wc_key])
    se_model = cfg["models"].get(se_key, se_key)
    wc_model = cfg["models"].get(wc_key, wc_key)
    gpu_names = []
    for meta in _read_metas(storage, "pilot_se") + _read_metas(storage, "pilot_wc"):
        if meta.get("gpu_name"):
            gpu_names.append(meta["gpu_name"])
    ratios = {
        "flop": ratio,
        "length_adjusted": length_adjusted_ratio(
            ratio, se_cost["tokens_per_solution"], wc_cost["tokens_per_solution"]
        ),
        "gpu_time": gpu_time_ratio(se_cost["gpu_seconds_per_solution"], wc_cost["gpu_seconds_per_solution"]),
        "gpu": gpu_names[0] if gpu_names else None,
        "se": {**se_cost, "model": se_model},
        "wc": {**wc_cost, "model": wc_model},
    }

    pairs = []
    by_level_pairs = []
    for se_k, wc_k in MATCHED_PAIRS:
        pairs.append(
            {
                "se_k": se_k,
                "wc_k": wc_k,
                "se_coverage": mean_coverage(se_rows, se_k),
                "wc_coverage": mean_coverage(wc_rows, wc_k),
                "se_diversity": mean_diversity(se_rows, se_k),
                "wc_diversity": mean_diversity(wc_rows, wc_k),
            }
        )
        se_levels = coverage_diversity_by_level(se_rows, levels_pilot, se_k)
        wc_levels = coverage_diversity_by_level(wc_rows, levels_pilot, wc_k)
        levels = {}
        for level in range(1, 6):
            se_row = se_levels.get(level, {})
            wc_row = wc_levels.get(level, {})
            levels[level] = {
                "se_coverage": se_row.get("coverage", float("nan")),
                "wc_coverage": wc_row.get("coverage", float("nan")),
                "se_diversity": se_row.get("diversity", float("nan")),
                "wc_diversity": wc_row.get("diversity", float("nan")),
            }
        by_level_pairs.append({"se_k": se_k, "wc_k": wc_k, "levels": levels})

    plot = [
        _curve("SE", se_rows, params[se_key] / params[wc_key]),
        _curve("WC", wc_rows, 1.0),
    ]

    student_job = "base_student_old" if "base_student_old" in jobs else "base_student_tiny"
    student_rows = _read_job_rows(storage, student_job) if student_job in jobs else []
    student_acc = per_sample_accuracy(student_rows) if student_rows else None
    gap = None
    if se_rows and wc_rows:
        gap = per_sample_accuracy(se_rows) - per_sample_accuracy(wc_rows)
    se_cov_10 = mean_coverage(se_rows, 10) if se_rows else None
    contam_rates = {}
    for name, job in jobs.items():
        if job.get("stage") == "contamination":
            contam_rates[name] = _match_rate(_read_job_rows(storage, name))

    sft_wc = json.loads(storage.ensure_local("runs/sft_wc/stats.json").read_text(encoding="utf-8"))
    sft_se = json.loads(storage.ensure_local("runs/sft_se/stats.json").read_text(encoding="utf-8"))
    poc = {
        "untuned": per_sample_accuracy(_read_job_rows(storage, "eval_untuned")),
        "wc": per_sample_accuracy(_read_job_rows(storage, "eval_poc_wc")),
        "se": per_sample_accuracy(_read_job_rows(storage, "eval_poc_se")),
        "sft_wc_examples": sft_wc.get("n_examples", 0),
        "sft_se_examples": sft_se.get("n_examples", 0),
        "sft_wc_problems": sft_wc.get("n_problems_covered", 0),
        "sft_se_problems": sft_se.get("n_problems_covered", 0),
    }

    runs = []
    length_warnings = []
    for name in jobs:
        if not storage.exists(f"runs/{name}/manifest.json"):
            continue
        manifest = _read_manifest(storage, name)
        runs.append(
            {
                "job": name,
                "gpu": manifest.get("gpu"),
                "code_version": manifest.get("code_version"),
                "seconds": _wall_seconds(manifest),
                "versions": manifest.get("versions") or {},
            }
        )
        counts = manifest.get("finish_reason_counts") or {}
        total = sum(counts.values()) if counts else 0
        length_rate = manifest.get("length_rate")
        if length_rate is None and total:
            length_rate = counts.get("length", 0) / total
        if length_rate is not None and length_rate > 0.10:
            length_warnings.append(
                f"{name} finish_reason length rate is {_pct(float(length_rate))}; stop strings need a look before these numbers are trusted"
            )

    return {
        "saturation": saturation,
        "gates": evaluate_gates(student_acc, gap, se_cov_10, contam_rates),
        "ratios": ratios,
        "pairs": pairs,
        "by_level_pairs": by_level_pairs,
        "plot": plot,
        "poc": poc,
        "runs": runs,
        "length_warnings": length_warnings,
    }


def _curve(label: str, rows: list[dict], scale: float) -> dict:
    by_problem: dict[str, list] = {}
    for row in rows:
        by_problem.setdefault(row["id"], []).append(row)
    n = min((len(group) for group in by_problem.values()), default=0)
    xs = []
    ys = []
    for k in range(1, n + 1):
        xs.append(k * scale)
        ys.append(mean_coverage(rows, k))
    return {"label": label, "x": xs, "y": ys}


def write_report(cfg: dict, storage: Storage) -> Path:
    bundle = load_bundle(cfg, storage)
    text = render_markdown(bundle)
    png = storage.local_path("reports/coverage_vs_k.png")
    plot_coverage(bundle, png)
    storage.write_text_remote("reports/midpoint.md", text)
    storage.push("reports/coverage_vs_k.png")
    logger.info("wrote reports/midpoint.md")
    return storage.local_path("reports/midpoint.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the midpoint report")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg["local"], "report")
    storage = Storage(cfg["local"], cfg["remote"])
    write_report(cfg, storage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
