from __future__ import annotations

import json
from pathlib import Path

from scripts.exp12_results import compute_part_a, compute_part_b, plot_part_a, plot_part_b, render_tables_md
from sllm.data import dumps_jsonl
from sllm.storage import Storage


def _write_train_and_eval(storage: Storage, tr_job: str, ev_job: str, mf: dict, correct_flags: list[bool]) -> None:
    storage.write_text_remote(f"runs/{tr_job}/manifest.json", json.dumps(mf))
    storage.write_text_remote(f"runs/{tr_job}/DONE", "ok\n")
    rows = [{"id": f"p{i:03d}", "correct": c, "pred": "1", "finish_reason": "stop"} for i, c in enumerate(correct_flags)]
    storage.write_text_remote(f"runs/{ev_job}/shard_0000.jsonl", dumps_jsonl(rows))
    storage.write_text_remote(f"runs/{ev_job}/DONE", "ok\n")


def test_exp12_results_part_a_and_b_tables_and_figures(tmp_path: Path):
    storage = Storage(tmp_path / "local", str(tmp_path / "remote"))
    # Untuned baseline (25%)
    u_rows = [{"id": f"p{i:03d}", "correct": i < 10, "pred": "1", "finish_reason": "stop"} for i in range(40)]
    storage.write_text_remote("runs/e6_eval_untuned_fs/shard_0000.jsonl", dumps_jsonl(u_rows))
    storage.write_text_remote("runs/e6_eval_untuned_fs/DONE", "ok\n")

    # Part A: baseline (35% acc, 8 GB, 18 min), QLoRA (35% acc, 4 GB, 20 min), Packing (35% acc, 8 GB, 6 min)
    gb = 1024**3
    _write_train_and_eval(
        storage, "e12_train_bf16_full", "e12_eval_bf16_full_fs",
        {"training_mode": "full", "packing": False, "steps": 300, "trainable_pct": 100.0,
         "peak_gpu_memory_bytes": int(8.0 * gb), "training_seconds": 1080.0, "seconds_per_step": 3.6,
         "tokens_per_second": 900.0, "final_loss": 0.25},
        [i < 14 for i in range(40)],
    )
    _write_train_and_eval(
        storage, "e12_train_qlora_nf4", "e12_eval_qlora_nf4_fs",
        {"training_mode": "qlora", "packing": False, "steps": 300, "trainable_pct": 1.8,
         "peak_gpu_memory_bytes": int(4.0 * gb), "training_seconds": 1200.0, "seconds_per_step": 4.0,
         "tokens_per_second": 800.0, "final_loss": 0.28},
        [i < 14 for i in range(40)],
    )
    _write_train_and_eval(
        storage, "e12_train_packed_fused", "e12_eval_packed_fused_fs",
        {"training_mode": "full", "packing": True, "steps": 60, "trainable_pct": 100.0,
         "peak_gpu_memory_bytes": int(8.1 * gb), "training_seconds": 360.0, "seconds_per_step": 6.0,
         "tokens_per_second": 2700.0, "final_loss": 0.24},
        [i < 14 for i in range(40)],
    )

    # Part B: S1 prefix caching
    bench_rows = [
        {"mode": "production", "model": "2b", "variant": "prefix_on_2b", "in_flight": 256,
         "samples_per_request": 1, "enable_prefix_caching": True, "steady_output_tokens_per_s": 2500.0,
         "output_tokens_per_s": 2300.0, "ttft_p95": 1.2, "usd_per_1k_correct_answers": 0.10,
         "accuracy": 28.0, "prefix_cache_hit_rate": 0.72, "preemptions": 0.0, "hard_failed_requests": 0},
        {"mode": "production", "model": "2b", "variant": "prefix_off_2b", "in_flight": 256,
         "samples_per_request": 1, "enable_prefix_caching": False, "steady_output_tokens_per_s": 1900.0,
         "output_tokens_per_s": 1750.0, "ttft_p95": 3.5, "usd_per_1k_correct_answers": 0.13,
         "accuracy": 28.2, "prefix_cache_hit_rate": 0.0, "preemptions": 0.0, "hard_failed_requests": 0},
    ]
    storage.write_text_remote("runs/e12_serve_prefix/results/bench.jsonl", dumps_jsonl(bench_rows))

    res = {"part_a": compute_part_a(storage), "part_b": compute_part_b(storage)}
    by_k = {r["key"]: r for r in res["part_a"]["methods"]}
    assert by_k["qlora_nf4"]["meaningful_vram_gain"] is True
    assert by_k["packed_fused"]["meaningful_speed_gain"] is True
    assert abs(by_k["packed_fused"]["speedup_vs_base"] - 3.0) < 1e-6
    assert by_k["qlora_nf4"]["acc_verdict"].startswith("no accuracy drop")
    assert res["part_b"]["prefix"]["status"] == "ok" and res["part_b"]["batchn"]["status"] == "pending"

    md = render_tables_md(res)
    assert "QLoRA" in md and "prefix_on_2b" in md and "72%" in md
    plot_part_a(res, tmp_path / "exp12_train")
    plot_part_b(res, tmp_path / "exp12_serve")
    assert (tmp_path / "exp12_train.png").is_file() and (tmp_path / "exp12_serve.pdf").is_file()
