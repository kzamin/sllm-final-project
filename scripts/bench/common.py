"""Shared pieces for the engine benchmark (Experiment 7, Part D)."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from sllm.data import build_prompt, dumps_jsonl, read_jsonl
from sllm.grading import extract_pred, is_correct

STOP = ["I hope it is correct.", "\n\nProblem:"]
USD_PER_HOUR = 0.854  # on-demand list price used in the plan; generation time only


def make_bench250(pilot_rows: list[dict], n: int = 250, seed: int = 0) -> list[dict]:
    """n problems in proportion to the level mix of the 1,000, fixed seed."""
    rng = random.Random(seed)
    by_level: dict[str, list[dict]] = defaultdict(list)
    for r in pilot_rows:
        by_level[r["level"]].append(r)
    total = len(pilot_rows)
    out: list[dict] = []
    levels = sorted(by_level)
    quotas = {lv: round(n * len(by_level[lv]) / total) for lv in levels}
    while sum(quotas.values()) > n:
        quotas[max(quotas, key=quotas.get)] -= 1
    while sum(quotas.values()) < n:
        quotas[max(levels, key=lambda lv: len(by_level[lv]) / total - quotas[lv] / n)] += 1
    for lv in levels:
        rows = sorted(by_level[lv], key=lambda r: r["id"])
        out += rng.sample(rows, quotas[lv])
    out.sort(key=lambda r: r["id"])
    return out


def prompts_for(problems: list[dict]) -> list[str]:
    return [build_prompt(p["problem"], "fewshot_math") for p in problems]


def grade(text: str, gold: str) -> bool:
    return bool(is_correct(extract_pred(text), gold))


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def read_results(path: Path) -> list[dict]:
    return read_jsonl(path) if path.exists() else []


def steady_tokens_per_s(results: list[dict], wall: float, lo: float = 0.1, hi: float = 0.9) -> float | None:
    """Output tokens per second over the middle of a cell (10%-90% of wall time).

    Each request's tokens are spread evenly over its own start..end and counted where they fall inside the
    window. This removes the ramp-up and the tail, which dominate when requests are few compared with the
    number in flight (the Exp 7 sweep had 64 requests at "128 in flight").
    """
    if not wall:
        return None
    a, b = lo * wall, hi * wall
    total = 0.0
    for r in results:
        if not r.get("ok") or r.get("start") is None or not r.get("output_tokens") or r["end"] <= r["start"]:
            continue
        overlap = max(0.0, min(r["end"], b) - max(r["start"], a))
        total += r["output_tokens"] * overlap / (r["end"] - r["start"])
    return total / (b - a)
