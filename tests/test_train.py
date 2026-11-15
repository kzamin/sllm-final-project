from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sllm.config import load_config
from sllm.storage import Storage
from sllm.train import next_oom_profile, publish_checkpoint, run_job


def _storage(tmp_path: Path) -> Storage:
    return Storage(tmp_path / "local", str(tmp_path / "remote"))


def _checkpoint(storage: Storage, job: str, step: int, text: str) -> None:
    path = storage.local_path(f"runs/{job}/checkpoints/checkpoint-{step}")
    path.mkdir(parents=True)
    (path / "state.txt").write_text(text, encoding="utf-8")


def test_publish_checkpoint_replaces_previous_remote(tmp_path):
    storage = _storage(tmp_path)
    _checkpoint(storage, "train", 5, "first")
    first = publish_checkpoint(storage, "train", 5, None)
    _checkpoint(storage, "train", 10, "second")
    second = publish_checkpoint(storage, "train", 10, first)

    latest = storage.remote_path("runs/train/LATEST").read_text(encoding="utf-8")
    assert latest == "checkpoints/checkpoint-10\n"
    assert storage.remote_path("runs/train/checkpoints/checkpoint-10/state.txt").read_text() == "second"
    assert not storage.remote_path("runs/train/checkpoints/checkpoint-5").exists()
    assert second == "checkpoints/checkpoint-10"


def test_publish_order_is_push_latest_delete(tmp_path):
    events = []

    class RecordingStorage(Storage):
        def push(self, rel_path: str) -> None:
            events.append(("push", rel_path))
            super().push(rel_path)

        def write_text_remote(self, rel_path: str, text: str) -> None:
            events.append(("latest", rel_path))
            super().write_text_remote(rel_path, text)

        def delete(self, rel_path: str) -> None:
            assert self.remote_path("runs/train/LATEST").read_text().strip() == (
                "checkpoints/checkpoint-10"
            )
            events.append(("delete", rel_path))
            super().delete(rel_path)

    storage = RecordingStorage(tmp_path / "local", str(tmp_path / "remote"))
    _checkpoint(storage, "train", 5, "first")
    previous = publish_checkpoint(storage, "train", 5, None)
    events.clear()
    _checkpoint(storage, "train", 10, "second")
    publish_checkpoint(storage, "train", 10, previous)

    relevant = [
        event
        for event in events
        if event[1] != "runs/train/LATEST" or event[0] == "latest"
    ]
    assert relevant == [
        ("push", "runs/train/checkpoints/checkpoint-10"),
        ("latest", "runs/train/LATEST"),
        ("delete", "runs/train/checkpoints/checkpoint-5"),
    ]


class FakeTrainer:
    def __init__(self):
        self.train_calls = []
        self.state = SimpleNamespace(global_step=7)
        self.processing_class = None

    def train(self, *args, **kwargs):
        self.train_calls.append((args, kwargs))
        return SimpleNamespace(metrics={"train_loss": 1.25})

    def save_model(self, output_dir: str):
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        (path / "weights.txt").write_text("fake", encoding="utf-8")


def _config_and_storage(monkeypatch, tmp_path):
    monkeypatch.setenv("SLLM_LOCAL", str(tmp_path / "local"))
    monkeypatch.setenv("SLLM_REMOTE", str(tmp_path / "remote"))
    monkeypatch.delenv("SLLM_OOM_ATTEMPT", raising=False)
    cfg = load_config("configs/midpoint_smoke.yaml")
    storage = Storage(cfg["local"], cfg["remote"])
    storage.write_text_remote(
        "runs/sft_wc/train.jsonl",
        json.dumps({"prompt": "p", "completion": " c"}) + "\n",
    )
    return cfg, storage


def test_done_short_circuits_before_trainer_factory(monkeypatch, tmp_path, capsys):
    cfg, storage = _config_and_storage(monkeypatch, tmp_path)
    storage.write_text_remote("runs/train_poc_wc/DONE", "ok\n")
    called = False

    def factory(**kwargs):
        nonlocal called
        called = True
        return FakeTrainer()

    assert run_job(cfg, storage, "train_poc_wc", factory) is None
    assert capsys.readouterr().out == "already done\n"
    assert called is False


def test_latest_is_pulled_and_passed_to_train(monkeypatch, tmp_path):
    cfg, storage = _config_and_storage(monkeypatch, tmp_path)
    checkpoint_rel = "runs/train_poc_wc/checkpoints/checkpoint-5"
    checkpoint = storage.local_path(checkpoint_rel)
    checkpoint.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text("{}", encoding="utf-8")
    storage.push(checkpoint_rel)
    storage.write_text_remote(
        "runs/train_poc_wc/LATEST",
        "checkpoints/checkpoint-5\n",
    )
    trainer = FakeTrainer()

    run_job(cfg, storage, "train_poc_wc", lambda **kwargs: trainer)

    _, kwargs = trainer.train_calls[0]
    assert kwargs["resume_from_checkpoint"] == str(checkpoint)
    assert checkpoint.is_dir()


def test_oom_profiles():
    job = {"per_device_batch_size": 4, "grad_accum": 4}
    assert next_oom_profile(0, job) == {
        "per_device_batch_size": 4,
        "grad_accum": 4,
        "optim": "adamw_torch",
    }
    assert next_oom_profile(1, job) == {
        "per_device_batch_size": 2,
        "grad_accum": 8,
        "optim": "adamw_torch",
    }
    assert next_oom_profile(2, job)["optim"] == "adamw_bnb_8bit"
    with pytest.raises(RuntimeError, match="exhausted"):
        next_oom_profile(3, job)
