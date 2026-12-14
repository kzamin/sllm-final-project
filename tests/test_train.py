from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sllm.config import load_config
from sllm.storage import Storage
from sllm.train import next_oom_profile, publish_checkpoint, publish_snapshot, run_job, steps_for_epochs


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
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return trainer

    manifest = run_job(cfg, storage, "train_poc_wc", factory)
    # The factory must load weights from the checkpoint, not the base model.
    assert seen["resume_path"] == checkpoint
    assert manifest["resume_weights_from_checkpoint"] is True

    _, kwargs = trainer.train_calls[0]
    assert kwargs["resume_from_checkpoint"] == str(checkpoint)
    assert checkpoint.is_dir()


def test_oom_profiles_never_change_optimizer():
    job = {"per_device_batch_size": 4, "grad_accum": 4, "gradient_checkpointing": False}
    assert next_oom_profile(0, job) == {
        "per_device_batch_size": 4,
        "grad_accum": 4,
        "optim": "adamw_torch",
        "gradient_checkpointing": False,
    }
    first = next_oom_profile(1, job)
    assert first["gradient_checkpointing"] is True
    assert (first["per_device_batch_size"], first["grad_accum"]) == (4, 4)
    second = next_oom_profile(2, job)
    assert (second["per_device_batch_size"], second["grad_accum"]) == (2, 8)
    assert second["optim"] == "adamw_torch"
    with pytest.raises(RuntimeError, match="exhausted"):
        next_oom_profile(3, job)


def test_steps_for_epochs():
    assert steps_for_epochs(2, 690, 4, 4) == 87
    assert steps_for_epochs(2, 1, 4, 4) == 1


def test_epochs_sets_max_steps_and_cleanup(monkeypatch, tmp_path):
    cfg, storage = _config_and_storage(monkeypatch, tmp_path)
    cfg["jobs"]["train_poc_wc"].update(epochs=2, cleanup_checkpoints=True)
    storage.write_text_remote(
        "runs/sft_wc/train.jsonl",
        "".join(json.dumps({"prompt": "p", "completion": " c"}) + "\n" for _ in range(40)),
    )
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs["job"])
        _checkpoint(storage, "train_poc_wc", 5, "x")
        publish_checkpoint(storage, "train_poc_wc", 5, None)
        return FakeTrainer()

    manifest = run_job(cfg, storage, "train_poc_wc", factory)
    assert seen["max_steps"] == 5
    assert (manifest["rows"], manifest["max_steps"], manifest["epochs"]) == (40, 5, 2)
    assert not storage.exists("runs/train_poc_wc/checkpoints")
    assert storage.exists("runs/train_poc_wc/final")


def test_snapshots_are_kept_pushed_and_removed_locally(monkeypatch, tmp_path):
    cfg, storage = _config_and_storage(monkeypatch, tmp_path)
    cfg["jobs"]["train_poc_wc"].update(cleanup_checkpoints=True, snapshot_steps=[2, 4])
    storage.write_text_remote(
        "runs/sft_wc/train.jsonl",
        "".join(json.dumps({"prompt": "p", "completion": " c"}) + "\n" for _ in range(8)),
    )

    def factory(**kwargs):
        for step in kwargs["job"]["snapshot_steps"]:
            publish_snapshot(storage, "train_poc_wc", step,
                             lambda path, step=step: (Path(path) / "model.txt").write_text(f"w{step}"))
        _checkpoint(storage, "train_poc_wc", 5, "x")
        publish_checkpoint(storage, "train_poc_wc", 5, None)
        return FakeTrainer()

    manifest = run_job(cfg, storage, "train_poc_wc", factory)
    assert manifest["snapshot_steps"] == [2, 4]
    # both snapshots survive checkpoint cleanup, and the local copies are gone
    assert storage.remote_path("runs/train_poc_wc/snap/step-2/model.txt").read_text() == "w2"
    assert storage.remote_path("runs/train_poc_wc/snap/step-4/model.txt").read_text() == "w4"
    assert not storage.local_path("runs/train_poc_wc/snap/step-2").exists()
    assert not storage.exists("runs/train_poc_wc/checkpoints")


def test_training_mode_validation_and_lora_config():
    from sllm.train import build_lora_config, validate_training_mode

    assert validate_training_mode({"training_mode": "full", "full_finetune": True, "dtype": "bfloat16"}) == "full"
    assert validate_training_mode({"training_mode": "lora", "full_finetune": False, "dtype": "bfloat16"}) == "lora"
    assert validate_training_mode({"training_mode": "qlora", "full_finetune": False, "dtype": "bfloat16"}) == "qlora"
    with pytest.raises(ValueError, match="unsupported training_mode"):
        validate_training_mode({"training_mode": "dora", "dtype": "bfloat16"})
    with pytest.raises(ValueError, match="full_finetune=true"):
        validate_training_mode({"training_mode": "full", "full_finetune": False, "dtype": "bfloat16"})
    cfg = build_lora_config({"lora_r": 8, "lora_alpha": 16, "lora_target_modules": ["q_proj", "v_proj"]})
    assert cfg["r"] == 8 and cfg["lora_alpha"] == 16 and cfg["target_modules"] == ["q_proj", "v_proj"]
    assert build_lora_config({})["target_modules"] == "all-linear"


def test_manifest_logs_mode_packing_and_param_counts(monkeypatch, tmp_path):
    cfg, storage = _config_and_storage(monkeypatch, tmp_path)
    cfg["jobs"]["train_poc_wc"].update(
        training_mode="lora", full_finetune=False, packing=True, lora_r=16, lora_alpha=32
    )

    class _P:
        def __init__(self, n, grad):
            self._n, self.requires_grad = n, grad

        def numel(self):
            return self._n

    class _Model:
        def parameters(self):
            return [_P(900, False), _P(100, True)]

    class _TrainerWithModel(FakeTrainer):
        def __init__(self):
            super().__init__()
            self.model = _Model()

    manifest = run_job(cfg, storage, "train_poc_wc", lambda **kw: _TrainerWithModel())
    assert manifest["training_mode"] == "lora"
    assert manifest["packing"] is True
    assert manifest["trainable_params"] == 100
    assert manifest["total_params"] == 1000
    assert manifest["trainable_pct"] == 10.0
    assert manifest["lora_config"]["r"] == 16
    # Packed token estimate: 7 steps x 16 batch x 1024 max_seq_len
    assert manifest["trained_tokens_estimate"] == 7 * 16 * 1024


def test_exp12_train_config_resolves_all_five_methods():
    from sllm.config import get_job, job_plan

    cfg = load_config("configs/exp12_train.yaml")
    plan = job_plan(cfg)
    trains = [name for stage, name in plan if stage == "train"]
    assert trains == [
        "e12_train_bf16_full",
        "e12_train_qlora_nf4",
        "e12_train_lora_bf16",
        "e12_train_adamw8bit",
        "e12_train_packed_fused",
    ]
    assert get_job(cfg, "e12_train_qlora_nf4")["training_mode"] == "qlora"
    assert get_job(cfg, "e12_train_packed_fused")["packing"] is True
