"""Log the finished midpoint results to W&B from reports/midpoint.md in the bucket.

    export WANDB_API_KEY=$(scripts/get_wandb_key.sh)   # or rely on .env / wandb login
    python scripts/log_wandb.py [--project sllm-final-project] [--entity ENTITY]
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

import wandb

REMOTE = os.environ.get("SLLM_REMOTE", "gs://scaling-llms-513902-sllm")
PARAMS_B = {"Qwen3.5-0.8B-Base": 0.75, "Qwen3.5-2B-Base": 1.88,
            "Qwen3.5-4B-Base": 4.21, "Qwen3.5-9B-Base": 7.94}


def load_env() -> None:
    env = Path(__file__).resolve().parent.parent / ".env"
    if env.exists() and "WANDB_API_KEY" not in os.environ:
        for line in env.read_text().splitlines():
            if line.startswith("WANDB_API_KEY="):
                os.environ["WANDB_API_KEY"] = line.split("=", 1)[1].strip().strip("\"'")


def tables(md: str) -> dict[str, list[dict[str, str]]]:
    """Map each '## heading' (plus '###'-less subheads) to its first table as row dicts."""
    out, section, rows, header = {}, "", [], None
    for line in md.splitlines() + [""]:
        if line.startswith("## "):
            section = line[3:].strip()
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if header is None:
                header = cells
            elif not set("".join(cells)) <= set("-: "):
                rows.append(dict(zip(header, cells)))
        elif header is not None:
            out.setdefault(section, rows) if section not in out else None
            header, rows = None, []
    return out


def pct(s: str) -> float | None:
    s = s.replace("%", "").strip()
    try:
        return float(s) / 100 if s else None
    except ValueError:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="sllm-final-project")
    ap.add_argument("--entity", default=None)
    ap.add_argument("--only", choices=["contamination"], default=None,
                    help="log just the contamination probes (avoids duplicating other runs)")
    a = ap.parse_args()
    load_env()
    md = subprocess.check_output(
        ["gcloud", "storage", "cat", f"{REMOTE}/reports/midpoint.md"], text=True)
    if a.only == "contamination":
        gate = re.search(r"Contamination match rate below 5%: (\w+) \((.*?)\)", md)
        if not gate:
            raise SystemExit("no contamination gate line in report")
        for name, rate in re.findall(r"(contam_\w+) ([\d.]+)%", gate.group(2)):
            run = wandb.init(project=a.project, entity=a.entity, name=name,
                             group="contamination", job_type="probe",
                             config={"gpu": "NVIDIA L4 x1", "dtype": "bfloat16", "engine": "vLLM 0.33.0",
                                     "benchmark": "MATH-500", "gate": "match rate < 5%",
                                     "model": {"contam_student_old": "Qwen3-1.7B-Base",
                                               "contam_t_small": "Qwen3.5-0.8B-Base"}.get(name)})
            run.summary.update({"match_rate": float(rate) / 100,
                                "gate_pass": float(rate) < 5.0})
            run.finish()
        return
    T = tables(md)
    sat = T["1. Saturation table"]
    poc = T["5. Proof of concept"]
    facts = T["6. Run facts"]
    ratio = T["3. Compute ratio"]
    cov = T["4. Coverage and diversity"]
    common = {"gpu": "NVIDIA L4 x1", "dtype": "bfloat16", "engine": "vLLM 0.33.0",
              "benchmark": "MATH-500", "prompt": "4-shot Minerva, greedy"}
    wall = {r["Job"]: float(r["Wall clock (s)"]) for r in facts}

    # One run per baseline model.
    for r in sat:
        short = r["Model"].split("/")[-1]
        run = wandb.init(project=a.project, entity=a.entity, name=f"base/{short}",
                         group="baselines", job_type="eval",
                         config={**common, "model": r["Model"], "role": r["Role"],
                                 "params_b": PARAMS_B.get(short)})
        m = {"pass@1": pct(r["MATH-500 4-shot greedy"])}
        m.update({f"pass@1_L{i}": pct(r[f"L{i}"]) for i in range(1, 6)})
        run.summary.update(m)
        run.finish()

    # Student zero-shot evals after the proof-of-concept fine-tune.
    for r in poc:
        run = wandb.init(project=a.project, entity=a.entity,
                         name=f"poc/{r['Student'].lower().replace(' ', '_')}",
                         group="proof_of_concept", job_type="eval",
                         config={**common, "prompt": "zero-shot, greedy",
                                 "model": "Qwen3-1.7B-Base", "sft_steps": 100,
                                 "sft_problems": 50, "seed": 0})
        run.summary.update({
            "pass@1": pct(r["MATH-500 zero-shot greedy"]),
            "sft_examples": int(r["SFT examples"] or 0),
            "problems_covered": int(r["Problems covered"] or 0)})
        run.finish()

    # Summary run: wall clock, ratios, coverage tables and the charts.
    run = wandb.init(project=a.project, entity=a.entity, name="midpoint-summary",
                     group="summary", job_type="report", config=common)
    wc_tab = wandb.Table(columns=["job", "wall_clock_s"],
                         data=[[j, s] for j, s in wall.items()])
    run.log({"wall_clock": wandb.plot.bar(wc_tab, "job", "wall_clock_s",
                                          title="Wall clock per job (L4)")})
    acc = wandb.Table(columns=["model", "params_b", "pass@1"],
                      data=[[r["Model"].split("/")[-1],
                             PARAMS_B.get(r["Model"].split("/")[-1], 1.7),
                             pct(r["MATH-500 4-shot greedy"])] for r in sat])
    run.log({"baseline_accuracy": wandb.plot.bar(
        acc, "model", "pass@1", title="MATH-500 4-shot greedy Pass@1")})
    poc_tab = wandb.Table(columns=["student", "pass@1"],
                          data=[[r["Student"], pct(r["MATH-500 zero-shot greedy"])] for r in poc])
    run.log({"poc_accuracy": wandb.plot.bar(
        poc_tab, "student", "pass@1", title="Student zero-shot Pass@1 (100-step SFT)")})
    run.log({"coverage_table": wandb.Table(
        columns=list(cov[0]), data=[list(r.values()) for r in cov])})
    run.log({"compute_ratio": wandb.Table(
        columns=list(ratio[0]), data=[list(r.values()) for r in ratio])})
    png = subprocess.run(["gcloud", "storage", "cp",
                          f"{REMOTE}/reports/coverage_vs_k.png", "/tmp/coverage_vs_k.png"])
    if png.returncode == 0:
        run.log({"coverage_vs_k": wandb.Image("/tmp/coverage_vs_k.png")})
    run.finish()


if __name__ == "__main__":
    main()
