from __future__ import annotations

import json

from sllm.build_sft import build, keep_row, sft_example
from sllm.config import load_config
from sllm.data import dumps_jsonl
from sllm.storage import Storage


def test_keep_and_format():
    assert keep_row({"correct": True, "finish_reason": "stop"})
    assert not keep_row({"correct": True, "finish_reason": "length"})
    assert not keep_row({"correct": False, "finish_reason": "stop"})
    example = sft_example("x", "  answer  ", "Problem:\n{problem}\n\nSolution:")
    assert example["prompt"] == "Problem:\nx\n\nSolution:"
    assert example["completion"] == " answer"


def test_build_keeps_duplicate_correct_stop_rows(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SLLM_LOCAL", str(tmp_path / "local"))
    monkeypatch.setenv("SLLM_REMOTE", str(tmp_path / "remote"))
    cfg = load_config("configs/midpoint.yaml")
    storage = Storage(cfg["local"], cfg["remote"])
    problems = [
        {"id": "p1", "problem": "one", "answer": "1", "level": "Level 1", "type": "Algebra"},
        {"id": "p2", "problem": "two", "answer": "2", "level": "Level 2", "type": "Algebra"},
    ]
    storage.write_text_remote("data/pilot500.jsonl", dumps_jsonl(problems))
    rows = [
        {"id": "p1", "sample_idx": 0, "text": "yes", "finish_reason": "stop", "correct": True},
        {"id": "p1", "sample_idx": 1, "text": "yes", "finish_reason": "stop", "correct": True},
        {"id": "p1", "sample_idx": 2, "text": "long", "finish_reason": "length", "correct": True},
        {"id": "p2", "sample_idx": 0, "text": "no", "finish_reason": "stop", "correct": False},
    ]
    storage.write_text_remote("runs/pilot_wc/shard_0000.jsonl", dumps_jsonl(rows))
    storage.write_text_remote("runs/pilot_wc/DONE", "ok\n")
    stats = build(cfg, storage, "sft_wc")
    assert stats["n_examples"] == 2
    assert stats["n_problems_covered"] == 1
    assert stats["n_source_rows"] == 4
    written = storage.local_path("runs/sft_wc/train.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(written) == 2
    assert json.loads(written[0])["completion"] == " yes"
    assert storage.exists("runs/sft_wc/DONE")
    build(cfg, storage, "sft_wc")
    assert capsys.readouterr().out.strip().splitlines()[-1] == "already done"
