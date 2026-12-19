from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sllm.data import collapse_ws, contamination_split, dumps_jsonl, problem_seed
from sllm.sample import needs_text_only, run_job
from sllm.storage import Storage


def _cfg(local: Path, remote: Path) -> dict:
    return {
        "local": str(local),
        "remote": str(remote),
        "shard_size": 2,
        "prompts": {
            "fewshot_math": "minerva4",
            "zeroshot": "Problem:\n{problem}\n\nSolution:",
        },
        "sampling_defaults": {
            "temperature": 0.7,
            "top_k": 3,
            "max_tokens": 37,
            "stop": ["I hope it is correct.", "\n\nProblem:"],
            "include_stop_str_in_output": True,
        },
        "vllm_defaults": {
            "max_model_len": 4096,
            "gpu_memory_utilization": 0.90,
            "enable_prefix_caching": True,
            "dtype": "bfloat16",
        },
        "models": {"student": "Qwen/Qwen3-0.6B-Base"},
        "jobs": {
            "sample_job": {
                "stage": "sample",
                "model": "student",
                "problems": "data/problems.jsonl",
                "prompt": "zeroshot",
                "n": 2,
                "seed": 11,
            },
            "contam_job": {
                "stage": "contamination",
                "model": "student",
                "problems": "data/problems.jsonl",
                "seed": 23,
            },
        },
    }


def _problems() -> list[dict]:
    return [
        {
            "id": "p0",
            "problem": "Short: compute zero.",
            "answer": "0",
            "level": "1",
            "type": "algebra",
        },
        {
            "id": "p1",
            "problem": "This is a substantially longer problem statement: compute one.",
            "answer": "1",
            "level": "1",
            "type": "algebra",
        },
        {
            "id": "p2",
            "problem": "Medium length: compute two.",
            "answer": "2",
            "level": "1",
            "type": "algebra",
        },
        {
            "id": "p3",
            "problem": "An exceptionally long final problem statement with padding: compute three.",
            "answer": "3",
            "level": "1",
            "type": "algebra",
        },
    ]


def _write_remote_problems(remote: Path, rows: list[dict]) -> None:
    path = remote / "data" / "problems.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _result(texts: list[str], prompt_tokens: int = 5):
    outputs = [
        SimpleNamespace(text=text, token_ids=[1, 2, 3], finish_reason="stop")
        for text in texts
    ]
    return SimpleNamespace(outputs=outputs, prompt_token_ids=list(range(prompt_tokens)))


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_sample_resume_rows_sorting_seeds_and_done(tmp_path, capsys):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    rows = _problems()
    _write_remote_problems(remote, rows)
    cfg = _cfg(local, remote)
    storage = Storage(local, str(remote))
    prompt_to_row = {
        cfg["prompts"]["zeroshot"].format(problem=row["problem"]): row for row in rows
    }
    calls: list[list[str]] = []
    observed_seeds: dict[str, int] = {}

    def interrupted_generate(_llm, prompts, params):
        calls.append(prompts)
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")
        results = []
        for prompt, sampling in zip(prompts, params):
            row = prompt_to_row[prompt]
            observed_seeds[row["id"]] = sampling.seed
            results.append(
                _result(
                    [
                        f"The final answer is ${row['answer']}$. I hope it is correct.",
                        f"work then \\boxed{{{row['answer']}}}",
                    ]
                )
            )
        return results

    factory_calls = []

    def factory(model_path, kwargs):
        factory_calls.append((model_path, kwargs))
        return object()

    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_job(
            cfg,
            storage,
            "sample_job",
            llm_factory=factory,
            generate=interrupted_generate,
        )
    assert (remote / "runs/sample_job/shard_0000.jsonl").is_file()
    first_shard_prompts = set(calls[0])

    resumed_prompts: list[str] = []

    def resumed_generate(_llm, prompts, params):
        resumed_prompts.extend(prompts)
        results = []
        for prompt, sampling in zip(prompts, params):
            row = prompt_to_row[prompt]
            observed_seeds[row["id"]] = sampling.seed
            results.append(
                _result(
                    [
                        f"The final answer is ${row['answer']}$. I hope it is correct.",
                        f"work then \\boxed{{{row['answer']}}}",
                    ]
                )
            )
        return results

    assert (
        run_job(
            cfg,
            storage,
            "sample_job",
            llm_factory=factory,
            generate=resumed_generate,
        )
        == 0
    )
    assert first_shard_prompts.isdisjoint(resumed_prompts)
    assert len(resumed_prompts) == 2
    assert len(factory_calls) == 2

    output = _read_jsonl(remote / "runs/sample_job/shard_0000.jsonl")
    output += _read_jsonl(remote / "runs/sample_job/shard_0001.jsonl")
    assert [row["id"] for row in output] == [
        problem_id for problem_id in ("p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3")
    ]
    for problem in rows:
        problem_rows = [row for row in output if row["id"] == problem["id"]]
        assert [row["sample_idx"] for row in problem_rows] == [0, 1]
        assert all(row["pred"] == problem["answer"] for row in problem_rows)
        assert all(row["correct"] is True for row in problem_rows)
        assert all(row["finish_reason"] == "stop" for row in problem_rows)
        assert observed_seeds[problem["id"]] == problem_seed(11, problem["id"])

    capsys.readouterr()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("completed run must not load or generate")

    assert (
        run_job(
            cfg,
            storage,
            "sample_job",
            llm_factory=forbidden,
            generate=forbidden,
        )
        == 0
    )
    assert capsys.readouterr().out == "already done\n"


def test_contamination_params_matches_and_seeds(tmp_path):
    remote = tmp_path / "remote"
    local = tmp_path / "local"
    rows = _problems()[:2]
    _write_remote_problems(remote, rows)
    cfg = _cfg(local, remote)
    storage = Storage(local, str(remote))
    prefix_to_row = {contamination_split(row["problem"])[0]: row for row in rows}
    seen_params = {}

    def generate(_llm, prompts, params):
        results = []
        for index, (prompt, sampling) in enumerate(zip(prompts, params)):
            row = prefix_to_row[prompt]
            seen_params[row["id"]] = sampling
            _, remainder = contamination_split(row["problem"])
            continuation = collapse_ws(remainder)[:50] if index == 0 else "not a match"
            results.append(_result([continuation]))
        return results

    run_job(
        cfg,
        storage,
        "contam_job",
        llm_factory=lambda _path, _kwargs: object(),
        generate=generate,
    )
    output = _read_jsonl(remote / "runs/contam_job/shard_0000.jsonl")
    assert {row["match"] for row in output} == {True, False}
    assert all(row["correct"] is row["match"] for row in output)
    assert all(row["pred"] is None for row in output)
    for row in rows:
        params = seen_params[row["id"]]
        assert params.n == 1
        assert params.temperature == 0.0
        assert params.max_tokens == 128
        assert params.stop is None
        assert params.include_stop_str_in_output is False
        assert params.seed == problem_seed(23, row["id"])


def test_offset_and_limit_select_a_later_slice(tmp_path):
    local, remote = tmp_path / "local", tmp_path / "remote"
    cfg = _cfg(local, remote)
    cfg["jobs"]["sample_job"].update(offset=1, limit=2)
    storage = Storage(local, str(remote))
    storage.write_text_remote("data/problems.jsonl", dumps_jsonl(_problems()))
    seen = []

    def generate(model, prompts, params):
        seen.extend(prompts)
        output = SimpleNamespace(text="x", token_ids=[1, 2], finish_reason="stop")
        return [SimpleNamespace(outputs=[output] * p.n, prompt_token_ids=[1]) for p in params]

    run_job(cfg, storage, "sample_job", llm_factory=lambda: object(), generate=generate)
    ids = {
        json.loads(line)["id"]
        for line in storage.local_path("runs/sample_job/shard_0000.jsonl").read_text().splitlines()
    }
    assert ids == {"p1", "p2"}
    manifest = json.loads(storage.local_path("runs/sample_job/manifest.json").read_text())
    assert manifest["n_samples"] == 4
    assert manifest["output_tokens"] == 8
    assert "load_seconds" in manifest and "speed_settings" in manifest


def test_needs_text_only_covers_gemma3_vision_sizes():
    assert needs_text_only("Qwen/Qwen3.5-9B-Base")
    assert needs_text_only("google/gemma-3-4b-pt")
    assert needs_text_only("google/gemma-3-12b-pt")
    assert needs_text_only("google/gemma-3-27b-pt")
    assert not needs_text_only("google/gemma-3-1b-pt")
    assert not needs_text_only("google/gemma-3-270m")
    assert not needs_text_only("google/gemma-2-2b")
    assert not needs_text_only("google/gemma-2-9b")
