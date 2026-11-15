from __future__ import annotations

from itertools import combinations

import pytest

from sllm.metrics import (
    PRIMARY_FLOP_RATIO,
    collapse_solution,
    coverage_at_k,
    diversity_count,
    flop_ratio,
    gpu_time_ratio,
    length_adjusted_ratio,
    mean_coverage,
    mean_diversity,
    per_sample_accuracy,
    solution_cost,
)


def _brute(n: int, c: int, k: int) -> float:
    correct = set(range(c))
    total = 0
    hit = 0
    for combo in combinations(range(n), k):
        total += 1
        if any(index in correct for index in combo):
            hit += 1
    return hit / total


def test_coverage_matches_brute_force():
    for n in range(1, 7):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert coverage_at_k(n, c, k) == pytest.approx(_brute(n, c, k))


def test_coverage_edges():
    assert coverage_at_k(10, 0, 10) == 0.0
    assert coverage_at_k(10, 10, 1) == 1.0
    assert coverage_at_k(5, 1, 5) == 1.0
    with pytest.raises(ValueError):
        coverage_at_k(4, 1, 5)


def test_primary_flop_ratio():
    assert PRIMARY_FLOP_RATIO == pytest.approx(round(7.94 / 1.88, 2))
    assert flop_ratio(7.94, 1.88) == pytest.approx(7.94 / 1.88)
    assert length_adjusted_ratio(4.22, 110, 100) == pytest.approx(4.22 * 1.1)
    assert gpu_time_ratio(0.4, 0.1) == pytest.approx(4.0)
    assert gpu_time_ratio(0.4, 0.0) != gpu_time_ratio(0.4, 0.0)


def test_diversity_hand_built():
    samples = [
        {"sample_idx": 0, "correct": True, "text": "A  B"},
        {"sample_idx": 1, "correct": True, "text": "a b"},
        {"sample_idx": 2, "correct": True, "text": "C"},
        {"sample_idx": 3, "correct": False, "text": "A b"},
    ]
    assert collapse_solution("A  B") == collapse_solution("a b")
    assert diversity_count(samples, 1) == 1
    assert diversity_count(samples, 2) == 1
    assert diversity_count(samples, 3) == 2
    assert diversity_count(samples, 4) == 2
    rows = [dict(sample, id="p") for sample in samples]
    assert mean_diversity(rows, 2) == 1
    assert per_sample_accuracy(rows) == pytest.approx(0.75)


def test_mean_coverage_skips_short_problems():
    rows = [
        {"id": "a", "correct": True, "sample_idx": 0},
        {"id": "a", "correct": False, "sample_idx": 1},
        {"id": "b", "correct": False, "sample_idx": 0},
    ]
    # Problem b has one sample, so k=2 uses problem a only: n=2, c=1 -> 1.0
    assert mean_coverage(rows, 2) == pytest.approx(1.0)


def test_solution_cost():
    cost = solution_cost(
        [
            {"n_samples": 4, "output_tokens": 40, "generate_seconds": 2.0},
            {"n_samples": 6, "output_tokens": 60, "generate_seconds": 3.0},
        ]
    )
    assert cost["tokens_per_solution"] == pytest.approx(10)
    assert cost["gpu_seconds_per_solution"] == pytest.approx(0.5)
