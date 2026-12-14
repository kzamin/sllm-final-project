from __future__ import annotations

import json
import random
from pathlib import Path

from scripts.exp11_results import compute_results, m2000_job, m500_job, plot_slide
from sllm.config import get_job, job_plan, load_config
from sllm.data import dumps_jsonl
from sllm.storage import Storage


def _write_eval(storage: Storage, job: str, rows: list[dict]) -> None:
    storage.write_text_remote(f"runs/{job}/shard_0000.jsonl", dumps_jsonl(rows))
    storage.write_text_remote(f"runs/{job}/DONE", "ok\n")


def test_exp11_config_resolves_and_plans_in_priority_order():
    cfg = load_config("configs/exp11.yaml")
    plan = job_plan(cfg)
    assert plan[0] == ("data", "")
    names = [name for stage, name in plan if stage == "sample" and name.startswith("e11_")]
    assert names[0] == "e11_eval_untuned_m2000_fs"
    assert "e11_eval_wc_s3_m500_zs" in names
    assert "e11_contam_t_small_m2500" in names
    assert names[-1] == "e11_eval_se_s3_m2000_os"
    job = get_job(cfg, "e11_eval_wc_s0_m2000_fs")
    assert job["problems"] == "data/math_test2000.jsonl"
    assert job["prompt"] == "fewshot_math"
    assert job["model_path"] == "runs/e6_train_wc_1000_s0/final"


def test_exp11_results_merge_bootstrap_levels_and_plot(tmp_path: Path):
    storage = Storage(tmp_path / "local", str(tmp_path / "remote"))
    levels = [f"Level {(i % 5) + 1}" for i in range(60)]
    m500_probs = [{"id": f"m500_{i:03d}", "problem": f"p{i}", "answer": "1", "level": levels[i]} for i in range(20)]
    m2000_probs = [{"id": f"m2k_{i:03d}", "problem": f"q{i}", "answer": "1", "level": levels[i + 20]} for i in range(40)]
    storage.write_text_remote("data/math500.jsonl", dumps_jsonl(m500_probs))
    storage.write_text_remote("data/math_test2000.jsonl", dumps_jsonl(m2000_probs))

    rng = random.Random(42)
    for arm, p_corr in (("untuned", 0.25), ("se", 0.35), ("wc", 0.70)):
        seeds = (0,) if arm == "untuned" else (0, 1, 2, 3)
        for s in seeds:
            r500 = [
                {"id": p["id"], "correct": rng.random() < p_corr, "pred": "1", "finish_reason": "stop"}
                for p in m500_probs
            ]
            r2000 = [
                {"id": p["id"], "correct": rng.random() < p_corr, "pred": "1", "finish_reason": "stop"}
                for p in m2000_probs
            ]
            _write_eval(storage, m500_job(arm, s, "fs"), r500)
            _write_eval(storage, m2000_job(arm, s, "fs"), r2000)

    # Add contamination manifest
    storage.write_text_remote(
        "runs/e11_contam_t_small_m2500/manifest.json",
        json.dumps({"n_samples": 60, "match_rate": 0.01}),
    )
    storage.write_text_remote("runs/e11_contam_t_small_m2500/DONE", "ok\n")

    res = compute_results(storage, resamples=500)
    fs2500 = res["main"]["fs"]["math2500"]
    assert fs2500["wc"]["n_problems"] == 60
    assert fs2500["wc_minus_se"]["complete"] is True
    assert fs2500["wc_minus_se"]["verdict"] == "supported"
    assert all(fs2500["wc"]["by_level"][f"Level {lv}"] is not None for lv in range(1, 6))
    assert res["contamination"]["t_small_0.8b"]["match_rate_pct"] == 1.0
    assert res["flags"] == []

    stem = tmp_path / "exp11_fig"
    plot_slide(res, stem)
    assert stem.with_suffix(".png").is_file()
    assert stem.with_suffix(".pdf").is_file()
