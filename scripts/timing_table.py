"""One timing row per finished job: seconds, throughput, GPU-hours and cost.

    python -m scripts.timing_table --config configs/exp04.yaml [--price 0.51]

Writes runs/<config name>_timing.csv to the bucket and prints it. Sampling time is model
load plus generation. A resumed training job only reports its last session.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

from sllm.config import get_job, load_config
from sllm.storage import Storage

FIELDS = ["job", "stage", "model", "seconds", "load_seconds", "work_seconds", "units",
          "units_per_second", "output_tokens_per_second", "resumed_from_step", "gpu_hours", "cost_usd"]


def row_for(job_name: str, job: dict, manifest: dict, price: float) -> dict:
    train = job["stage"] == "train"
    load = float(manifest.get("load_seconds") or 0)
    work = float(manifest["training_seconds" if train else "generate_seconds"])
    resumed = int(manifest.get("resumed_from_step") or 0)
    units = manifest["steps"] - resumed if train else manifest.get("n_samples")
    total = load + work
    return {
        "job": job_name,
        "stage": job["stage"],
        "model": job.get("model", ""),
        "seconds": round(total, 1),
        "load_seconds": round(load, 1),
        "work_seconds": round(work, 1),
        "units": units,
        "units_per_second": round(units / work, 3) if units and work else None,
        "output_tokens_per_second": (
            round(manifest["output_tokens_per_second"], 1)
            if manifest.get("output_tokens_per_second") else None
        ),
        "resumed_from_step": resumed if train else None,
        "gpu_hours": round(total / 3600, 4),
        "cost_usd": round(total / 3600 * price, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--price", type=float, default=0.51, help="USD per GPU-hour (Spot L4, unverified)")
    parser.add_argument("--prefix", default="e4_")
    args = parser.parse_args()
    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    rows = []
    for name in cfg["jobs"]:
        job = get_job(cfg, name)
        if not name.startswith(args.prefix) or job["stage"] == "build_sft":
            continue
        if not storage.exists(f"runs/{name}/DONE"):
            continue
        storage.pull(f"runs/{name}/manifest.json")
        manifest = json.loads(storage.local_path(f"runs/{name}/manifest.json").read_text())
        rows.append(row_for(name, job, manifest, args.price))
    out = io.StringIO()
    writer = csv.DictWriter(out, FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    storage.write_text_remote(f"runs/{Path(args.config).stem}_timing.csv", out.getvalue())
    print(out.getvalue())
    hours = sum(r["gpu_hours"] for r in rows)
    print(f"jobs={len(rows)} job_gpu_hours={hours:.2f} job_cost_usd={hours * args.price:.2f}")


if __name__ == "__main__":
    main()
