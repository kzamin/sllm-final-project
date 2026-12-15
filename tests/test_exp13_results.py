from __future__ import annotations

import json
from pathlib import Path

from scripts.exp11_results import m2000_job, m500_job
from scripts.exp13_results import compute_lr1e6, compute_tok2048, plot_checks, render_tables_md
from sllm.data import dumps_jsonl
from sllm.storage import Storage


def _write_eval(storage: Storage, job: str, rows: list[dict]) -> None:
    storage.write_text_remote(f"runs/{job}/shard_0000.jsonl", dumps_jsonl(rows))
    storage.write_text_remote(f"runs/{job}/DONE", "ok\n")


def test_exp13_tok2048_and_lr1e6_rules_tables_and_plot(tmp_path: Path):
    storage = Storage(tmp_path / "local", str(tmp_path / "remote"))
    m500 = [{"id": f"m500_{i:03d}", "problem": f"p{i}", "answer": "1"} for i in range(40)]
    m2000 = [{"id": f"m2k_{i:03d}", "problem": f"q{i}", "answer": "1"} for i in range(60)]
    storage.write_text_remote("data/math500.jsonl", dumps_jsonl(m500))
    storage.write_text_remote("data/math_test2000.jsonl", dumps_jsonl(m2000))

    # 13.2: WC gains +25 pts (10 -> 20 / 40, p < 0.05) while SE stays flat (10 -> 10 / 40) -> asymmetric penalty
    _write_eval(storage, "e6_eval_untuned_fs",
                [{"id": p["id"], "correct": i < 8, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(m500)])
    _write_eval(storage, "e13_eval_untuned_tok2048_fs",
                [{"id": p["id"], "correct": i < 8, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(m500)])
    _write_eval(storage, "e6_eval_wc_1000_s0_fs",
                [{"id": p["id"], "correct": i < 10, "pred": None if i >= 30 else "1",
                  "finish_reason": "length" if i >= 30 else "stop"} for i, p in enumerate(m500)])
    _write_eval(storage, "e13_eval_wc_s0_tok2048_fs",
                [{"id": p["id"], "correct": i < 20, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(m500)])
    _write_eval(storage, "e6_eval_se_1000_s0_fs",
                [{"id": p["id"], "correct": i < 10, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(m500)])
    _write_eval(storage, "e13_eval_se_s0_tok2048_fs",
                [{"id": p["id"], "correct": i < 10, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(m500)])

    # 13.1: reference lr=1e-5 4 seeds on MATH-2500 (WC 30%, SE 25%) vs lr=1e-6 (WC 29%, SE 25%) -> robust to LR
    for arm, n500, n2000 in (("wc", 12, 18), ("se", 10, 15)):
        for s in (0, 1, 2, 3):
            if not (arm == "wc" and s == 0) and not (arm == "se" and s == 0):
                _write_eval(storage, m500_job(arm, s, "fs"),
                            [{"id": p["id"], "correct": i < n500, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(m500)])
            _write_eval(storage, m2000_job(arm, s, "fs"),
                        [{"id": p["id"], "correct": i < n2000, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(m2000)])
    all_probs = m500 + m2000
    _write_eval(storage, "e13_eval_wc_lr1e6_m2500_fs",
                [{"id": p["id"], "correct": i < 29, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(all_probs)])
    _write_eval(storage, "e13_eval_se_lr1e6_m2500_fs",
                [{"id": p["id"], "correct": i < 25, "pred": "1", "finish_reason": "stop"} for i, p in enumerate(all_probs)])
    storage.write_text_remote("runs/e13_train_wc_1000_lr1e6_s0/manifest.json", json.dumps({"steps": 1000, "final_loss": 0.35}))
    storage.write_text_remote("runs/e13_train_se_1000_lr1e6_s0/manifest.json", json.dumps({"steps": 1000, "final_loss": 0.31}))

    res = {
        "tok2048": compute_tok2048(storage, resamples=500),
        "lr1e6": compute_lr1e6(storage, resamples=500),
    }
    assert res["tok2048"]["verdict"] == "1,024-token cap asymmetrically penalized WC"
    assert res["lr1e6"]["prompts"]["fs"]["verdict"] == "robust to LR"
    assert res["lr1e6"]["prompts"]["fs"]["splits"]["math500"]["wc_lr1e6"]["n"] == 40
    assert res["lr1e6"]["prompts"]["fs"]["splits"]["math2500"]["wc_lr1e6"]["n"] == 100
    assert res["lr1e6"]["prompts"]["zs"]["verdict"] == "pending"

    md = render_tables_md(res)
    assert "13.2 Length-Cap Check" in md and "robust to LR" in md
    plot_checks(res, tmp_path / "exp13_checks")
    assert (tmp_path / "exp13_checks.png").is_file() and (tmp_path / "exp13_checks.pdf").is_file()
