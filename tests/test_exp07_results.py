import random

from scripts.exp07_results import eval_job, two_level_bootstrap, verdict


def test_job_names_reuse_experiment_6_except_one_shot():
    assert eval_job("wc", 0, "fs") == "e6_eval_wc_1000_s0_fs"
    assert eval_job("wc", 0, "os") == "e7_eval_wc_1000_s0_os"
    assert eval_job("se", 2, "zs") == "e7_eval_se_1000_s2_zs"
    assert eval_job("untuned", 0, "2s") == "e6_eval_untuned_2s"
    assert eval_job("untuned", 0, "os") == "e7_eval_untuned_os"


def test_bootstrap_interval_excludes_zero_for_a_clear_gap():
    rng = random.Random(0)
    good = [[int(rng.random() < 0.6) for _ in range(500)] for _ in range(3)]
    bad = [[int(rng.random() < 0.3) for _ in range(500)] for _ in range(3)]
    point, low, high = two_level_bootstrap(good, bad, resamples=500)
    assert low > 0 and point > 20


def test_bootstrap_interval_covers_zero_for_identical_arms():
    runs = [[i % 2 for i in range(500)]] * 3
    point, low, high = two_level_bootstrap(runs, runs, resamples=500)
    assert point == 0 and low <= 0 <= high


def test_verdict_needs_both_conditions():
    assert verdict([30, 31, 32], [20, 21, 22], 5, 15)["verdict"] == "supported"
    assert verdict([30, 31, 32], [20, 21, 22], -1, 15)["verdict"] == "not established"
    assert verdict([30, 25, 32], [20, 27, 22], 1, 9)["verdict"] == "not established"
    assert verdict([20, 21, 22], [30, 31, 32], -15, -5)["better"] == "second"
