from __future__ import annotations

import pytest

from scripts.data_metrics import curves, pass_at_k
from scripts.exp06_results import bootstrap_ci, eval_job, paired


def _sample(text: str, correct: bool, finish: str = "stop") -> dict:
    return {"text": text, "correct": correct, "finish_reason": finish}


def test_pass_at_k():
    assert pass_at_k(0, 7, 3) == 0.0
    assert pass_at_k(7, 7, 1) == 1.0
    assert pass_at_k(1, 4, 1) == pytest.approx(0.25)
    assert pass_at_k(2, 4, 2) == pytest.approx(1 - 1 / 6)


def test_curves_count_unique_correct_stop_solutions():
    first = {0: _sample("a", True), 1: _sample("a ", True), 2: _sample("b", True), 3: _sample("c", False)}
    second = {0: _sample("x", False), 1: _sample("y", True, "length"),
              2: _sample("z", False), 3: _sample("w", True)}
    result = curves([first, second], 4)
    assert result["k"] == [1, 2, 3, 4]
    # Problem 1 has 3 of 4 correct, problem 2 has 1 of 4 (a length stop does not count).
    assert result["coverage"][0] == pytest.approx((0.75 + 0.25) / 2)
    assert result["coverage"][-1] == 1.0
    assert result["diversity_exact"] == [0.5, 0.5, 1.0, 1.5]


def test_bootstrap_interval_brackets_the_mean():
    correct = [1] * 150 + [0] * 350
    low, high = bootstrap_ci(correct)
    assert 25 < low < 30 < high < 35
    assert bootstrap_ci(correct) == (low, high)
    assert bootstrap_ci([1] * 10) == (100.0, 100.0)


def test_paired_counts_and_p():
    a = {str(i): int(i < 6) for i in range(10)}
    b = {str(i): int(i >= 5) for i in range(10)}
    row = paired(a, b)
    assert (row["only_first"], row["only_second"]) == (5, 4)
    assert row["p"] == 1.0
    assert paired({"1": 1, "2": 1, "3": 1}, {"1": 0, "2": 0, "3": 0})["p"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        paired({"1": 1}, {"2": 1})


def test_eval_job_names():
    assert eval_job("untuned", 250, "fs") == "e6_eval_untuned_fs"
    assert eval_job("wc", 500, "fs") == "e5_eval_wc_500_s0_fs"
    assert eval_job("se", 1000, "2s") == "e6_eval_se_1000_s0_2s"
