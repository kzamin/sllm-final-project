"""Load the midpoint YAML and resolve one job against the shared defaults."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path

import yaml

_ENV = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env(value):
    if isinstance(value, str):

        def repl(match: re.Match[str]) -> str:
            var, default = match.group(1), match.group(2)
            if var in os.environ and os.environ[var] != "":
                return os.environ[var]
            if default is not None:
                return default
            raise KeyError(f"environment variable {var} is not set")

        return _ENV.sub(repl, value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{path} did not contain a mapping")
    return _expand_env(raw)


def code_version() -> str:
    env = os.environ.get("CODE_VERSION")
    if env:
        return env.strip()
    path = Path(__file__).resolve().parents[1] / "CODE_VERSION"
    if path.is_file():
        return path.read_text(encoding="utf-8").strip()
    return "unknown"


def resolve_model_path(cfg: dict, model: str) -> str:
    """Map a config model key or ``train_job/final`` reference to a loadable path."""
    known = cfg.get("models", {})
    if model in known:
        return known[model]
    if model.startswith("runs/"):
        return model
    if "/" in model and not model.startswith("Qwen/"):
        return f"runs/{model}"
    return model


def get_job(cfg: dict, name: str) -> dict:
    jobs = cfg.get("jobs", {})
    if name not in jobs:
        raise KeyError(f"unknown job {name}")
    job = dict(jobs[name])
    stage = job.get("stage")
    if stage in ("sample", "contamination"):
        merged = {}
        merged.update(cfg.get("sampling_defaults", {}))
        merged.update(cfg.get("vllm_defaults", {}))
        merged.update(job)
    elif stage == "train":
        merged = {}
        merged.update(cfg.get("train_defaults", {}))
        merged.update(job)
    else:
        merged = dict(job)
    # Nested lists from defaults must not be shared across jobs.
    if "stop" in merged:
        merged["stop"] = list(merged["stop"])
    merged["name"] = name
    merged["shard_size"] = job.get("shard_size", cfg.get("shard_size", 50))
    if "model" in merged:
        merged["model_path"] = resolve_model_path(cfg, merged["model"])
    return merged


def prompt_kind(job: dict) -> str:
    if job.get("stage") == "contamination":
        return "contamination"
    name = job.get("prompt", "fewshot_math")
    if name == "fewshot_math":
        return "fewshot_math"
    if name == "fewshot_math1":
        return "fewshot_math1"
    if name == "fewshot_math2":
        return "fewshot_math2"
    if name == "zeroshot":
        return "zeroshot"
    raise KeyError(f"unknown prompt {name}")


def zeroshot_template(cfg: dict) -> str:
    return cfg["prompts"]["zeroshot"]


def job_plan(cfg: dict) -> list[tuple[str, str]]:
    """Stages in run order. The job name is empty for data prep and the report."""
    jobs = cfg["jobs"]
    plan: list[tuple[str, str]] = [("data", "")]
    if cfg.get("ordered"):
        # File order, so early results arrive before the long sampling jobs.
        for name, job in jobs.items():
            stage = job["stage"]
            plan.append(("sample" if stage == "contamination" else stage, name))
        plan.append(("report", ""))
        return plan
    added: set[str] = set()
    for name in jobs:
        if name.startswith("base_"):
            plan.append(("sample", name))
            added.add(name)
    for name in ("pilot_se", "pilot_wc"):
        if name in jobs:
            plan.append(("sample", name))
            added.add(name)
    for name, job in jobs.items():
        if job.get("stage") == "contamination":
            plan.append(("sample", name))
            added.add(name)
    for name, job in jobs.items():
        if job.get("stage") == "sample" and name not in added and not name.startswith("eval_"):
            plan.append(("sample", name))
            added.add(name)
    for name, job in jobs.items():
        if job.get("stage") == "build_sft":
            plan.append(("build_sft", name))
    for name, job in jobs.items():
        if job.get("stage") == "train":
            plan.append(("train", name))
    for name in jobs:
        if name.startswith("eval_"):
            plan.append(("sample", name))
    plan.append(("report", ""))
    return plan


def setup_logging(local: str | Path, name: str) -> None:
    log_dir = Path(local) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    if not any(isinstance(handler, logging.StreamHandler) for handler in root.handlers):
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        root.addHandler(stream)
    root.addHandler(logging.FileHandler(log_dir / f"{name}.log"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect the midpoint config")
    parser.add_argument("--config", required=True)
    parser.add_argument("--plan", action="store_true", help="Print stage and job name, tab separated")
    parser.add_argument("--job", help="Print one resolved job as JSON")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.plan:
        for stage, job in job_plan(cfg):
            print(f"{stage}\t{job}")
        return 0
    if args.job:
        print(json.dumps(get_job(cfg, args.job), indent=2, default=str))
        return 0
    print(f"jobs: {len(cfg.get('jobs', {}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
