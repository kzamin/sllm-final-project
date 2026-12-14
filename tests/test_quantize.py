import json

from scripts import quantize_w4a16 as Q


def test_calibration_texts_use_production_prompt_and_reference_solution():
    rows = [{"id": f"{i:02d}", "problem": f"Problem number {i}?"} for i in range(30)]
    sols = {r["id"]: f"Work {r['id']}. The answer is $\\boxed{{{i}}}$." for i, r in enumerate(rows) if r["id"] != "05"}
    a = Q.calibration_texts(rows, sols, 10, seed=0)
    assert len(a) == 10 and a == Q.calibration_texts(rows, sols, 10, seed=0) and a != Q.calibration_texts(rows, sols, 10, seed=1)
    assert "05" not in {c["id"] for c in a}  # no reference solution: not used
    t = a[0]["text"]
    assert t.count("Solution:") == 5  # four exemplars plus the problem's own
    assert t.endswith(sols[a[0]["id"]].strip()) and f"Problem:\n{rows[int(a[0]['id'])]['problem']}\n\nSolution:\n" in t
    assert len(Q.calibration_texts(rows, sols, 1000)) == 29


def test_quant_configs_share_one_recipe():
    from sllm.config import get_job, load_config
    cfg = load_config("configs/exp10.yaml")
    wc, se = get_job(cfg, "e10_quant_wc_int4"), get_job(cfg, "e10_quant_se_int4")
    for k in ("problems", "n_calibration", "max_seq_len", "time_cap_s", "ignore", "stage"):
        assert wc[k] == se[k]
    assert wc["model_path"] == "Qwen/Qwen3.5-2B-Base" and se["model_path"] == "Qwen/Qwen3.5-9B-Base"
    assert "lm_head" in wc["ignore"] and wc["n_calibration"] == 256 and wc["max_seq_len"] == 2048
    # the 2B and 9B jobs differ only in what the server can hold; int4/fp4 point at the checkpoint of the right model
    wb, sb = get_job(cfg, "e10_bench_wc"), get_job(cfg, "e10_bench_se_b")
    assert [v["name"] for v in wb["variants"]] == [v["name"] for v in sb["variants"]] == ["bf16", "fp8", "int4", "fp16", "fp4"]
    assert wb["variants"][2]["model_path"]["2b"] == "runs/e10_quant_wc_int4/model"
    assert sb["variants"][2]["model_path"]["9b"] == "runs/e10_quant_se_int4/model"
    assert all(v["max_num_batched_tokens"] == 2048 for v in sb["variants"])
