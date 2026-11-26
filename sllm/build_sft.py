"""Turn a finished sampling pool into a prompt-completion SFT file."""

from __future__ import annotations

import argparse
import json
import logging

from sllm.config import get_job, load_config, setup_logging, zeroshot_template
from sllm.data import dumps_jsonl, read_jsonl
from sllm.storage import Storage

logger = logging.getLogger(__name__)


def keep_row(row: dict) -> bool:
    return row.get("correct") is True and row.get("finish_reason") == "stop"


def sft_example(problem: str, text: str, template: str) -> dict:
    return {
        "prompt": template.format(problem=problem),
        "completion": " " + text.strip(),
    }


def build(cfg: dict, storage: Storage, job_name: str) -> dict:
    job = get_job(cfg, job_name)
    if job.get("stage") != "build_sft":
        raise ValueError(f"{job_name} is not a build_sft job")
    done = f"runs/{job_name}/DONE"
    if storage.exists(done):
        print("already done")
        return json.loads(storage.ensure_local(f"runs/{job_name}/stats.json").read_text(encoding="utf-8"))

    pools = list(job.get("pools") or [job["pool"]])
    for pool in pools:
        if not storage.exists(f"runs/{pool}/DONE"):
            raise RuntimeError(f"{pool} is not finished; runs/{pool}/DONE is missing")
    template = zeroshot_template(cfg)

    cap = job.get("max_per_problem")
    max_sample_idx = job.get("max_sample_idx")
    problem_limit = job.get("problem_limit")
    dedup = bool(job.get("dedup", False))
    per_problem: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    duplicates = 0

    examples = []
    source = 0
    covered: set[str] = set()
    for pool in pools:
        problems_rel = get_job(cfg, pool)["problems"]
        problems = read_jsonl(storage.ensure_local(problems_rel))
        if problem_limit is not None:
            problems = problems[: int(problem_limit)]
        by_id = {row["id"]: row["problem"] for row in problems}
        names = [
            name
            for name in storage.list(f"runs/{pool}")
            if name.startswith("shard_") and name.endswith(".jsonl")
        ]
        for name in sorted(names):
            rel = f"runs/{pool}/{name}"
            for row in read_jsonl(storage.ensure_local(rel)):
                source += 1
                if max_sample_idx is not None and row["sample_idx"] >= max_sample_idx:
                    continue
                if not keep_row(row):
                    continue
                problem = by_id.get(row["id"])
                if problem is None:
                    if problem_limit is None:
                        logger.warning("sample %s is not in %s", row.get("id"), problems_rel)
                    continue
                if dedup:
                    key = (row["id"], (row.get("text") or "").strip())
                    if key in seen:
                        duplicates += 1
                        continue
                    seen.add(key)
                if cap is not None and per_problem.get(row["id"], 0) >= cap:
                    continue
                per_problem[row["id"]] = per_problem.get(row["id"], 0) + 1
                covered.add(row["id"])
                examples.append(sft_example(problem, row.get("text") or "", template))

    stats = {
        "pools": pools,
        "max_sample_idx": max_sample_idx,
        "problem_limit": problem_limit,
        "dedup": dedup,
        "max_per_problem": cap,
        "n_examples": len(examples),
        "n_problems_covered": len(covered),
        "n_duplicates_removed": duplicates,
        "n_source_rows": source,
    }

    storage.write_text_remote(f"runs/{job_name}/train.jsonl", dumps_jsonl(examples))
    storage.write_text_remote(f"runs/{job_name}/stats.json", json.dumps(stats, indent=2) + "\n")
    storage.write_text_remote(done, "ok\n")
    logger.info(
        "%s examples=%d problems=%d source=%d",
        job_name,
        stats["n_examples"],
        stats["n_problems_covered"],
        stats["n_source_rows"],
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build an SFT jsonl from a sampling pool")
    parser.add_argument("--config", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg["local"], args.job)
    storage = Storage(cfg["local"], cfg["remote"])
    build(cfg, storage, args.job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
