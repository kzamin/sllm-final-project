from __future__ import annotations

from sllm.metrics import PRIMARY_FLOP_RATIO
from sllm.report import PIPELINE_LABEL, evaluate_gates, plot_coverage, render_markdown


def _bundle():
    return {
        "saturation": [
            {
                "model": "Qwen/Qwen3-1.7B-Base",
                "role": "student (Qwen3-1.7B)",
                "accuracy": 0.42,
                "by_level": {1: 0.8, 2: 0.6, 3: 0.4, 4: 0.2, 5: 0.1},
            }
        ],
        "gates": evaluate_gates(0.42, 0.08, 0.7, {"contam_student_old": 0.01}),
        "ratios": {
            "flop": PRIMARY_FLOP_RATIO,
            "length_adjusted": 4.5,
            "gpu_time": 3.8,
            "gpu": "NVIDIA L4",
            "se": {"model": "Qwen/Qwen3.5-9B-Base", "tokens_per_solution": 180, "gpu_seconds_per_solution": 0.4},
            "wc": {"model": "Qwen/Qwen3.5-2B-Base", "tokens_per_solution": 160, "gpu_seconds_per_solution": 0.1},
        },
        "pairs": [
            {
                "se_k": 1,
                "wc_k": 4,
                "se_coverage": 0.2,
                "wc_coverage": 0.3,
                "se_diversity": 0.2,
                "wc_diversity": 0.4,
            }
        ],
        "by_level_pairs": [
            {
                "se_k": 10,
                "wc_k": 42,
                "levels": {
                    level: {"se_coverage": 0.5, "wc_coverage": 0.6, "se_diversity": 1.0, "wc_diversity": 2.0}
                    for level in range(1, 6)
                },
            }
        ],
        "plot": [
            {"label": "SE", "x": [4.22, 8.44], "y": [0.2, 0.4]},
            {"label": "WC", "x": [1, 2], "y": [0.1, 0.3]},
        ],
        "poc": {
            "untuned": 0.2,
            "wc": 0.3,
            "se": 0.25,
            "sft_wc_examples": 100,
            "sft_se_examples": 80,
            "sft_wc_problems": 40,
            "sft_se_problems": 30,
        },
        "runs": [
            {
                "job": "pilot_se",
                "gpu": "NVIDIA L4",
                "code_version": "abc",
                "seconds": 12.0,
                "versions": {"vllm": "0.33.0"},
            }
        ],
        "length_warnings": [],
    }


def test_report_has_six_sections_and_the_pipeline_label(tmp_path):
    text = render_markdown(_bundle())
    for heading in (
        "## 1. Saturation table",
        "## 2. Gate results",
        "## 3. Compute ratio",
        "## 4. Coverage and diversity",
        "## 5. Proof of concept",
        "## 6. Run facts",
    ):
        assert heading in text
    assert PIPELINE_LABEL in text
    assert "PASS" in text
    assert "4.22" in text
    assert "NVIDIA L4" in text
    plot_coverage(_bundle(), tmp_path / "coverage_vs_k.png")
    assert (tmp_path / "coverage_vs_k.png").stat().st_size > 0


def test_gate_thresholds():
    assert evaluate_gates(0.59, 0.05, 0.89, {"a": 0.049})[0]["passed"]
    failed = evaluate_gates(0.60, 0.049, 0.90, {"a": 0.05})
    assert [gate["passed"] for gate in failed] == [False, False, False, False]
    assert "FLAG" in failed[-1]["detail"]
