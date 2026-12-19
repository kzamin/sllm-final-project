"""Saturation rows for experiment 14 (Gemma base models, MATH-500 4-shot greedy).

Reads finished jobs from the bucket. A job with FAILED and no DONE is reported as failed.
Writes user/experiments/exp_14/results.json and tables.md when user/ is present,
and always prints the table.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sllm.config import get_job, load_config
from sllm.data import read_jsonl
from sllm.metrics import accuracy_by_level, per_sample_accuracy
from sllm.report import _id_levels, _read_job_rows
from sllm.storage import Storage

CONFIG = "configs/exp14.yaml"
OUT_DIR = Path("user/experiments/exp_14")


def _pct(value: float) -> str:
    if value != value:
        return "n/a"
    return f"{100 * value:.1f}%"


def main() -> int:
    cfg = load_config(CONFIG)
    storage = Storage(cfg["local"], cfg["remote"])
    levels = _id_levels(storage, "data/math500.jsonl")
    rows_out = []
    lines = [
        "| Model | MATH-500 4-shot greedy | L1 | L2 | L3 | L4 | L5 | n |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in cfg["jobs"]:
        job = get_job(cfg, name)
        model = job["model_path"]
        if storage.exists(f"runs/{name}/FAILED") and not storage.exists(f"runs/{name}/DONE"):
            note = storage.ensure_local(f"runs/{name}/FAILED").read_text(encoding="utf-8")[-500:]
            rows_out.append({"job": name, "model": model, "status": "failed", "error": note.strip()})
            lines.append(f"| {model} | failed | | | | | | |")
            continue
        if not storage.exists(f"runs/{name}/DONE"):
            rows_out.append({"job": name, "model": model, "status": "pending"})
            lines.append(f"| {model} | pending | | | | | | |")
            continue
        rows = _read_job_rows(storage, name)
        by_level = accuracy_by_level(rows, levels)
        acc = per_sample_accuracy(rows)
        rows_out.append(
            {
                "job": name,
                "model": model,
                "status": "done",
                "n": len(rows),
                "accuracy": acc,
                "by_level": {str(k): v for k, v in by_level.items()},
            }
        )
        cells = " | ".join(_pct(by_level.get(i, float("nan"))) for i in range(1, 6))
        lines.append(f"| {model} | {_pct(acc)} | {cells} | {len(rows)} |")
    table = "\n".join(lines) + "\n"
    print(table)
    if OUT_DIR.parent.is_dir():
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "tables.md").write_text(table, encoding="utf-8")
        (OUT_DIR / "results.json").write_text(json.dumps(rows_out, indent=2) + "\n", encoding="utf-8")
    pending = [row for row in rows_out if row["status"] == "pending"]
    return 0 if not pending else 2


if __name__ == "__main__":
    sys.exit(main())
