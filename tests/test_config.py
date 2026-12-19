from __future__ import annotations

import json

from sllm.config import get_job, job_plan, load_config, prompt_kind, resolve_model_path


def test_midpoint_jobs_and_defaults(monkeypatch):
    monkeypatch.delenv("SLLM_LOCAL", raising=False)
    monkeypatch.delenv("SLLM_REMOTE", raising=False)
    cfg = load_config("configs/midpoint.yaml")
    assert cfg["remote"] == "gs://scaling-llms-513902-sllm"
    assert cfg["local"] == "/content/work"
    assert set(cfg["jobs"]) >= {
        "base_wc",
        "base_se",
        "base_t_small",
        "base_t_mid",
        "base_student_old",
        "pilot_se",
        "pilot_wc",
        "sft_wc",
        "sft_se",
        "train_poc_wc",
        "train_poc_se",
        "eval_untuned",
        "eval_poc_wc",
        "eval_poc_se",
    }
    base = get_job(cfg, "base_wc")
    assert base["temperature"] == 0.0
    assert base["n"] == 1
    assert base["model_path"] == "Qwen/Qwen3.5-2B-Base"
    assert base["max_model_len"] == 4096
    assert "max_num_seqs" not in base
    assert base["gpu_memory_utilization"] == 0.92
    se = get_job(cfg, "base_se")
    assert se["max_num_seqs"] == 4
    assert se["max_num_batched_tokens"] == 4096
    assert base["dtype"] == "bfloat16"
    assert base["enable_prefix_caching"] is True
    assert "quantization" not in base
    pilot = get_job(cfg, "pilot_wc")
    assert pilot["n"] == 42
    assert pilot["limit"] == 50
    assert "max_num_seqs" not in pilot
    assert pilot["temperature"] == 0.7
    assert pilot["top_k"] == 3
    pilot_se = get_job(cfg, "pilot_se")
    assert pilot_se["n"] == 10
    assert pilot_se["limit"] == 50
    assert pilot_se["max_num_seqs"] == 4
    train = get_job(cfg, "train_poc_wc")
    assert train["max_steps"] == 100
    assert train["lr"] == 1.0e-5
    assert train["per_device_batch_size"] == 4
    assert train["grad_accum"] == 4
    assert train["model_path"] == "Qwen/Qwen3-1.7B-Base"
    assert train["dtype"] == "bfloat16"
    evaluation = get_job(cfg, "eval_poc_wc")
    assert evaluation["model_path"] == "runs/train_poc_wc/final"
    assert evaluation["temperature"] == 0.0
    assert prompt_kind(evaluation) == "zeroshot"
    assert prompt_kind(base) == "fewshot_math"


def test_job_plan_order():
    cfg = load_config("configs/midpoint.yaml")
    plan = job_plan(cfg)
    assert plan[0] == ("data", "")
    assert plan[-1] == ("report", "")
    names = [job for stage, job in plan if stage == "sample"]
    assert names[:5] == [
        "base_wc",
        "base_se",
        "base_t_small",
        "base_t_mid",
        "base_student_old",
    ]
    assert names[5:7] == ["pilot_se", "pilot_wc"]
    assert "contam_student_old" not in names
    assert names[-3:] == ["eval_untuned", "eval_poc_wc", "eval_poc_se"]
    assert [job for stage, job in plan if stage == "train"] == ["train_poc_wc", "train_poc_se"]


def test_env_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("SLLM_LOCAL", str(tmp_path / "local"))
    monkeypatch.setenv("SLLM_REMOTE", str(tmp_path / "remote"))
    cfg = load_config("configs/midpoint.yaml")
    assert cfg["local"] == str(tmp_path / "local")
    assert cfg["remote"] == str(tmp_path / "remote")


def test_model_path_rules():
    cfg = {"models": {"wc": "Qwen/Qwen3.5-2B-Base"}}
    assert resolve_model_path(cfg, "wc") == "Qwen/Qwen3.5-2B-Base"
    assert resolve_model_path(cfg, "train_poc_wc/final") == "runs/train_poc_wc/final"
    assert resolve_model_path(cfg, "Qwen/Qwen3-1.7B-Base") == "Qwen/Qwen3-1.7B-Base"


def test_smoke_uses_small_models_and_short_training():
    cfg = load_config("configs/midpoint_smoke.yaml")
    assert get_job(cfg, "pilot_se")["model_path"].endswith("0.8B-Base")
    assert get_job(cfg, "pilot_wc")["model_path"].endswith("0.8B-Base")
    assert get_job(cfg, "train_poc_wc")["model_path"].endswith("0.6B-Base")
    assert get_job(cfg, "train_poc_wc")["max_steps"] == 10
    assert get_job(cfg, "train_poc_wc")["save_steps"] == 5
    dumped = json.dumps(get_job(cfg, "base_t_small"))
    assert "quantization" not in dumped
    assert "fp8" not in dumped.lower()


def test_two_shot_prompt_kind():
    assert prompt_kind({"stage": "sample", "prompt": "fewshot_math2"}) == "fewshot_math2"


def test_ordered_plan_follows_file_order():
    cfg = {
        "ordered": True,
        "jobs": {
            "e_train": {"stage": "train"},
            "e_eval": {"stage": "sample"},
            "e_more": {"stage": "build_sft"},
        },
    }
    assert job_plan(cfg) == [
        ("data", ""),
        ("train", "e_train"),
        ("sample", "e_eval"),
        ("build_sft", "e_more"),
        ("report", ""),
    ]


def test_one_shot_prompt_kind():
    assert prompt_kind({"stage": "sample", "prompt": "fewshot_math1"}) == "fewshot_math1"


def test_exp14_is_math500_gemma_only():
    cfg = load_config("configs/exp14.yaml")
    assert "math_test_extra" not in cfg
    dumped = json.dumps(cfg)
    assert "math2500" not in dumped
    assert "math_test2000" not in dumped
    plan = [job for stage, job in job_plan(cfg) if stage == "sample"]
    assert plan == [
        "e14_gemma3_270m",
        "e14_gemma3_1b",
        "e14_gemma2_2b",
        "e14_gemma3_4b",
        "e14_gemma2_9b",
    ]
    assert get_job(cfg, "e14_gemma2_2b")["model_path"] == "google/gemma-2-2b"
    assert get_job(cfg, "e14_gemma3_4b")["model_path"] == "google/gemma-3-4b-pt"
    assert get_job(cfg, "e14_gemma2_2b")["temperature"] == 0.0
    assert get_job(cfg, "e14_gemma2_2b")["problems"] == "data/math500.jsonl"
    assert get_job(cfg, "e14_gemma2_9b")["max_num_seqs"] == 2
    for name in plan:
        job = get_job(cfg, name)
        assert job["n"] == 1
        assert not str(job["model_path"]).startswith("runs/")
