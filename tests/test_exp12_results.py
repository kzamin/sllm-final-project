from __future__ import annotations

from pathlib import Path

from scripts.exp12_results import compute_serving, plot_serving, render_tables_md
from sllm.data import dumps_jsonl
from sllm.storage import Storage


def test_exp12_serving_results_tables_errors_and_figure(tmp_path: Path):
    storage = Storage(tmp_path / "local", str(tmp_path / "remote"))

    # Draft-model spec dec on 2B
    spec_rows = [
        {"mode": "production", "engine": "vllm", "model": "2b", "variant": "nospec_2b", "format": "bf16",
         "in_flight": 16, "steady_output_tokens_per_s": 760.0, "output_tokens_per_s": 720.0,
         "peak_gpu_gb": 20.5, "usd_per_1k_correct_answers": 0.25, "accuracy": 28.0,
         "preemptions": 0.0, "hard_failed_requests": 0},
        {"mode": "production", "engine": "vllm", "model": "2b", "variant": "draft08_sft_wc_k3_2b", "format": "bf16",
         "in_flight": 16, "draft_model": "runs/e6_train_wc_1000_s0/final", "spec_method": "draft_model",
         "spec_acceptance_rate": 0.78, "spec_mean_accepted_tokens": 3.34,
         "steady_output_tokens_per_s": 1120.0, "output_tokens_per_s": 1050.0,
         "peak_gpu_gb": 21.8, "usd_per_1k_correct_answers": 0.18, "accuracy": 28.1,
         "preemptions": 0.0, "hard_failed_requests": 0},
    ]
    storage.write_text_remote("runs/e12_spec_draft_2b/results/bench.jsonl", dumps_jsonl(spec_rows))
    storage.write_text_remote("runs/e12_spec_draft_2b/DONE", "ok\n")

    # TRT-LLM 9B error-only outcome (OOM)
    storage.write_text_remote(
        "runs/e12_trtllm_9b/errors.jsonl",
        dumps_jsonl([{"variant": "trt9b_bf16_min", "model": "9b", "error": "CUDA out of memory loading lm_head"}]),
    )
    storage.write_text_remote("runs/e12_trtllm_9b/DONE", "ok\n")

    sections = compute_serving(storage)
    assert sections["spec_draft_2b"]["status"] == "ok"
    assert sections["trtllm_9b"]["status"] == "error_only"
    assert sections["sglang_diag"]["status"] == "pending"

    md = render_tables_md(sections)
    assert "draft08_sft_wc_k3_2b" in md and "78.0%" in md and "CUDA out of memory" in md
    plot_serving(sections, tmp_path / "exp12_serving")
    assert (tmp_path / "exp12_serving.png").is_file() and (tmp_path / "exp12_serving.pdf").is_file()
