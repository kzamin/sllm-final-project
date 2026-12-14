import json
import random

from scripts import exp10_results as R


def test_paired_diff_zero_and_shift():
    a = [1, 0, 1, 1] * 50
    d = R.paired_diff(a, a, 4)
    assert d["diff"] == 0 and not d["excludes_zero"] and d["lo"] <= 0 <= d["hi"]
    rng = random.Random(1)
    ref = [int(rng.random() < 0.3) for _ in range(800)]
    worse = [0 if (x and rng.random() < 0.6) else x for x in ref]  # drops many correct answers
    d = R.paired_diff(worse, ref, 4)
    assert d["diff"] < -5 and d["excludes_zero"] and d["hi"] < 0
    # failed requests are dropped from both sides
    f = ref[:]
    f[0] = None
    assert R.paired_diff(f, ref, 4)["n"] == 799


def test_agreement_and_speed_verdict():
    a = [{"ok": True, "text": "abcdef"}, {"ok": True, "text": "xyz"}, {"ok": False}]
    b = [{"ok": True, "text": "abcxef"}, {"ok": True, "text": "xyz"}, {"ok": True, "text": "q"}]
    g = R.agreement(a, b)
    assert g["n"] == 2 and g["exact_match"] == 0.5 and abs(g["prefix_share"] - (0.5 + 1.0) / 2) < 1e-9
    assert R.speed_verdict({"steady_tps": 120, "spread_rel": 0.02}, {"steady_tps": 100, "spread_rel": 0.01}) == "faster"
    assert R.speed_verdict({"steady_tps": 103, "spread_rel": 0.0}, {"steady_tps": 100}) == "same"
    assert R.speed_verdict({"steady_tps": 110, "spread_rel": 0.2}, {"steady_tps": 100}) == "same"  # inside repeat spread
    assert R.speed_verdict({"steady_tps": 80}, {"steady_tps": 100}) == "slower"


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_end_to_end_tables_and_figures(tmp_path):
    bench = [{"id": f"p{i}", "answer": "2"} for i in range(10)]
    _write(tmp_path / "bench250.jsonl", bench)
    ok = {"ok": True, "text": "The final answer is $2$. I hope it is correct."}
    bad = {"ok": True, "text": "The final answer is $3$. I hope it is correct."}
    for mkey, job in R.JOBS.items():
        rows = []
        for v, speeds, best, acc_bad in (("bf16", [100, 160, 165, 166], 32, 0), ("fp8", [150, 240, 250, 251], 32, 8)):
            for lv, s in zip((16, 32, 64, 128), speeds):
                rows.append({"variant": v, "model": mkey, "engine": "vllm", "mode": "prod_sweep", "in_flight": lv, "repeat": 0,
                             "steady_output_tokens_per_s": s, "output_tokens_per_s": s * 0.9, "hard_failed_requests": 0, "preemptions": 0,
                             "peak_gpu_gb": 20.0, "n_requests": 256})
            for rep in range(2):
                rows.append({"variant": v, "model": mkey, "engine": "vllm", "mode": "production", "in_flight": best, "repeat": rep,
                             "steady_output_tokens_per_s": speeds[1] * (1 + 0.01 * rep), "output_tokens_per_s": 90, "accuracy": 80.0,
                             "usd_per_1k_correct_answers": 0.12, "peak_gpu_gb": 21.0, "max_concurrency_x": 11.0, "kv_cache_gb": 6.0, "weights_gb": 3.5,
                             "failed_requests": 0, "dtype": "bfloat16"})
                rows.append({"variant": v, "model": mkey, "engine": "vllm", "mode": "greedy", "in_flight": best, "repeat": rep})
                reqs = [ok if (i % 40) >= acc_bad else bad for i in range(40)]
                _write(tmp_path / job / "requests" / f"{v}_{mkey}_production_{best}_{rep}.jsonl", reqs)
                _write(tmp_path / job / "requests" / f"{v}_{mkey}_greedy_{best}_{rep}.jsonl", [ok] * 10)
        _write(tmp_path / job / "results" / "bench.jsonl", rows)
        _write(tmp_path / job / "errors.jsonl", [{"variant": "int4", "model": mkey, "error": "no INT4 checkpoint"}])
    res = R.load(tmp_path, tmp_path / "bench250.jsonl")
    e = res["2b"]
    assert e["bf16"]["best_level"] == 32 and abs(e["fp8"]["speed_vs_bf16"] - 0.5) < 0.01 and e["fp8"]["speed_verdict"] == "faster"
    assert e["fp8"]["acc_vs_bf16"]["diff"] < 0 and e["bf16"]["bf16_run_to_run_agreement"]["exact_match"] == 1.0
    assert e["int4"]["status"].startswith("unsupported") and e["fp16"]["status"] == "not run"
    md = R.tables_md(res)
    assert "FP8" in md and "unsupported" in md
    R.slide_figure(res, tmp_path / "slide")
    R.backup_figure(res, tmp_path / "backup")
    assert (tmp_path / "slide.png").stat().st_size > 10000 and (tmp_path / "slide.pdf").exists() and (tmp_path / "backup.png").exists()
