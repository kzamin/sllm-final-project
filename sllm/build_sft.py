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

    pool = job["pool"]
    pool_done = f"runs/{pool}/DONE"
    if not storage.exists(pool_done):
        raise RuntimeError(f"{pool} is not finished; {pool_done} is missing")
    pool_job = get_job(cfg, pool)
    problems_rel = pool_job["problems"]
    problems = read_jsonl(storage.ensure_local(problems_rel))
    by_id = {row["id"]: row["problem"] for row in problems}
    template = zeroshot_template(cfg)

    names = [name for name in storage.list(f"runs/{pool}") if name.startswith("shard_") and name.endswith(".jsonl")]
    examples = []
    source = 0
    covered: set[str] = set()
    for name in sorted(names):
        rel = f"runs/{pool}/{name}"
        for row in read_jsonl(storage.ensure_local(rel)):
            source += 1
            if not keep_row(row):
                continue
            problem = by_id.get(row["id"])
            if problem is None:
                logger.warning("sample %s is not in %s", row.get("id"), problems_rel)
                continue
            covered.add(row["id"])
            examples.append(sft_example(problem, row.get("text") or "", template))

    stats = {
        "pool": pool,
        "n_examples": len(examples),
        "n_problems_covered": len(covered),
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
