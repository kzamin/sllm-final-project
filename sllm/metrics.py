"""Coverage, diversity, accuracy, and the three compute ratios."""

from __future__ import annotations

import math
import re

# 7.94B / 1.88B, the study's primary FLOP ratio, reported to two decimals.
PRIMARY_FLOP_RATIO = 4.22
MATCHED_PAIRS = ((1, 4), (2, 8), (5, 21), (10, 42))


def collapse_solution(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _flag(value) -> bool:
    return value is True or value == 1


def coverage_at_k(n: int, c: int, k: int) -> float:
    """Unbiased probability that k draws include at least one correct sample.

    ``1 - C(n - c, k) / C(n, k)``. ``k`` must be between 1 and ``n``.
    """
    if k < 1 or n < 1 or k > n:
        raise ValueError(f"need 1 <= k <= n, got n={n} c={c} k={k}")
    if c < 0 or c > n:
        raise ValueError(f"c must be in 0..n, got n={n} c={c}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def per_sample_accuracy(rows: list[dict]) -> float:
    if not rows:
        return float("nan")
    return sum(1.0 for row in rows if _flag(row.get("correct"))) / len(rows)


def _by_problem(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["id"], []).append(row)
    return grouped


def diversity_count(samples: list[dict], k: int) -> int:
    """Unique correct solutions among the first ``k`` samples of one problem."""
    ordered = sorted(samples, key=lambda row: row.get("sample_idx", 0))[:k]
    seen: set[str] = set()
    for row in ordered:
        if _flag(row.get("correct")):
            seen.add(collapse_solution(row.get("text") or ""))
    return len(seen)


def mean_coverage(rows: list[dict], k: int) -> float:
    grouped = _by_problem(rows)
    values = []
    for samples in grouped.values():
        n = len(samples)
        if k > n or n == 0:
            continue
        c = sum(1 for sample in samples if _flag(sample.get("correct")))
        values.append(coverage_at_k(n, c, k))
    if not values:
        return float("nan")
    return sum(values) / len(values)


def mean_diversity(rows: list[dict], k: int) -> float:
    grouped = _by_problem(rows)
    if not grouped:
        return float("nan")
    return sum(diversity_count(samples, k) for samples in grouped.values()) / len(grouped)


def level_number(level) -> int | None:
    if isinstance(level, int):
        return level
    match = re.search(r"(\d+)", str(level))
    if not match:
        return None
    return int(match.group(1))


def accuracy_by_level(rows: list[dict], id_to_level: dict[str, object]) -> dict[int, float]:
    buckets: dict[int, list[bool]] = {}
    for row in rows:
        level = level_number(id_to_level.get(row["id"]))
        if level is None:
            continue
        buckets.setdefault(level, []).append(_flag(row.get("correct")))
    return {
        level: (sum(flags) / len(flags) if flags else float("nan"))
        for level, flags in sorted(buckets.items())
    }


def coverage_diversity_by_level(
    rows: list[dict], id_to_level: dict[str, object], k: int
) -> dict[int, dict[str, float]]:
    buckets: dict[int, list[dict]] = {}
    for row in rows:
        level = level_number(id_to_level.get(row["id"]))
        if level is None:
            continue
        buckets.setdefault(level, []).append(row)
    out: dict[int, dict[str, float]] = {}
    for level, group in sorted(buckets.items()):
        out[level] = {
            "coverage": mean_coverage(group, k),
            "diversity": mean_diversity(group, k),
            "n_problems": float(len(_by_problem(group))),
        }
    return out


def solution_cost(metas: list[dict]) -> dict[str, float]:
    samples = sum(int(meta.get("n_samples") or 0) for meta in metas)
    tokens = sum(int(meta.get("output_tokens") or 0) for meta in metas)
    seconds = sum(float(meta.get("generate_seconds") or 0.0) for meta in metas)
    if samples == 0:
        return {
            "n_samples": 0.0,
            "output_tokens": float(tokens),
            "generate_seconds": seconds,
            "tokens_per_solution": float("nan"),
            "gpu_seconds_per_solution": float("nan"),
        }
    return {
        "n_samples": float(samples),
        "output_tokens": float(tokens),
        "generate_seconds": seconds,
        "tokens_per_solution": tokens / samples,
        "gpu_seconds_per_solution": seconds / samples,
    }


def flop_ratio(se_params_b: float, wc_params_b: float) -> float:
    return se_params_b / wc_params_b


def length_adjusted_ratio(ratio: float, se_tokens: float, wc_tokens: float) -> float:
    if not wc_tokens:
        return float("nan")
    return ratio * (se_tokens / wc_tokens)


def gpu_time_ratio(se_gpu_seconds: float, wc_gpu_seconds: float) -> float:
    if not wc_gpu_seconds:
        return float("nan")
    return se_gpu_seconds / wc_gpu_seconds
