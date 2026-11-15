"""BF16 full fine-tuning with remotely resumable checkpoints."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sllm.config import code_version, get_job, load_config, setup_logging
from sllm.storage import Storage


def publish_checkpoint(
    storage: Storage,
    job_name: str,
    step: int,
    previous_rel: str | None,
) -> str:
    """Push a checkpoint, publish LATEST, then remove the prior checkpoint."""
    checkpoint_rel = f"checkpoints/checkpoint-{step}"
    run_rel = f"runs/{job_name}/{checkpoint_rel}"
    local = storage.local_path(run_rel)
    if not local.is_dir():
        raise FileNotFoundError(local)

    storage.push(run_rel)
    storage.write_text_remote(f"runs/{job_name}/LATEST", checkpoint_rel + "\n")
    if previous_rel and previous_rel != checkpoint_rel:
        storage.delete(f"runs/{job_name}/{previous_rel}")
    return checkpoint_rel


def next_oom_profile(attempt: int, job: dict) -> dict:
    """Return the settings for OOM attempt 0, 1, or 2."""
    if attempt >= 3:
        raise RuntimeError("CUDA OOM fallbacks exhausted after attempt 2")
    profile = {
        "per_device_batch_size": job["per_device_batch_size"],
        "grad_accum": job["grad_accum"],
        "optim": job.get("optim", "adamw_torch"),
    }
    if attempt >= 1:
        profile.update(per_device_batch_size=2, grad_accum=8)
    if attempt >= 2:
        profile["optim"] = "adamw_bnb_8bit"
    return profile


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unavailable"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _gpu_name() -> str:
    try:
        import torch

        return torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _default_trainer_factory(
    *,
    job: dict,
    train_path: Path,
    output_dir: Path,
    storage: Storage,
    job_name: str,
    previous_rel: str | None,
):
    # Heavy training dependencies stay out of module import so CPU tests do not
    # need torch, datasets, transformers, or TRL installed.
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    if job.get("full_finetune") is not True:
        raise ValueError("train.py supports BF16 full fine-tuning only")
    if job.get("dtype") != "bfloat16":
        raise ValueError("train.py requires dtype=bfloat16; weight quantization is not supported")

    tokenizer = AutoTokenizer.from_pretrained(job["model_path"])
    model = AutoModelForCausalLM.from_pretrained(job["model_path"], dtype=torch.bfloat16)
    if job.get("gradient_checkpointing"):
        model.config.use_cache = False

    dataset = load_dataset("json", data_files=str(train_path), split="train")
    if not {"prompt", "completion"}.issubset(dataset.column_names):
        raise ValueError("SFT data must contain prompt and completion columns")
    if "completion_only_loss" not in inspect.signature(SFTConfig).parameters:
        raise RuntimeError(
            "installed TRL cannot explicitly enable completion-only loss; "
            "install TRL 1.17.1 or newer"
        )

    class PublishCheckpointCallback(TrainerCallback):
        def __init__(self) -> None:
            self.previous_rel = previous_rel

        def on_save(self, args, state, control, **kwargs):
            self.previous_rel = publish_checkpoint(
                storage,
                job_name,
                int(state.global_step),
                self.previous_rel,
            )
            return control

    args = SFTConfig(
        output_dir=str(output_dir),
        max_steps=int(job["max_steps"]),
        per_device_train_batch_size=int(job["per_device_batch_size"]),
        gradient_accumulation_steps=int(job["grad_accum"]),
        learning_rate=float(job["lr"]),
        lr_scheduler_type=job["lr_scheduler"],
        # newer TRL/transformers dropped warmup_ratio; same schedule as explicit steps.
        warmup_steps=math.ceil(float(job["warmup_ratio"]) * int(job["max_steps"])),
        max_length=int(job["max_seq_len"]),
        # keep_start would drop the completion once prompt + solution exceeds
        # max_length, and that completion is the only supervised span.
        truncation_mode="keep_end",
        gradient_checkpointing=bool(job["gradient_checkpointing"]),
        save_steps=int(job["save_steps"]),
        save_total_limit=int(job["save_total_limit"]),
        report_to="none",
        logging_steps=10,
        seed=int(job.get("seed", 0)),
        data_seed=int(job.get("seed", 0)),
        shuffle_dataset=True,
        bf16=True,
        optim=job["optim"],
        completion_only_loss=True,
    )
    # TRL 1.17.1's dataset preparation appends tokenizer.eos_token to a
    # completion only when it does not already end with that token.
    return SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[PublishCheckpointCallback()],
    )


def _read_latest(storage: Storage, job_name: str) -> tuple[str | None, Path | None]:
    latest_rel = f"runs/{job_name}/LATEST"
    if not storage.exists(latest_rel):
        return None, None
    storage.pull(latest_rel)
    checkpoint_rel = storage.local_path(latest_rel).read_text(encoding="utf-8").strip()
    if not checkpoint_rel.startswith("checkpoints/checkpoint-"):
        raise ValueError(f"invalid LATEST value for {job_name}: {checkpoint_rel!r}")
    full_rel = f"runs/{job_name}/{checkpoint_rel}"
    storage.pull(full_rel)
    return checkpoint_rel, storage.local_path(full_rel)


def run_job(
    cfg: dict,
    storage: Storage,
    job_name: str,
    trainer_factory: Callable[..., Any] | None = None,
) -> dict | None:
    """Run one training job, using ``trainer_factory`` for dependency-free tests."""
    done_rel = f"runs/{job_name}/DONE"
    if storage.exists(done_rel):
        print("already done")
        return None

    job = get_job(cfg, job_name)
    if job.get("stage") != "train":
        raise ValueError(f"{job_name} is not a train job")
    attempt = int(os.environ.get("SLLM_OOM_ATTEMPT", "0"))
    job.update(next_oom_profile(attempt, job))

    data_rel = f"runs/{job['data']}/train.jsonl"
    storage.pull(data_rel)
    train_text = storage.local_path(data_rel).read_text(encoding="utf-8")
    if not train_text.strip():
        raise RuntimeError(f"{data_rel} has no training rows")
    previous_rel, resume_path = _read_latest(storage, job_name)
    output_dir = storage.local_path(f"runs/{job_name}/checkpoints")
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at = _utc_now()
    factory = trainer_factory or _default_trainer_factory
    trainer = factory(
        job=job,
        train_path=storage.local_path(data_rel),
        output_dir=output_dir,
        storage=storage,
        job_name=job_name,
        previous_rel=previous_rel,
    )
    training_started = time.perf_counter()
    if resume_path is None:
        result = trainer.train()
    else:
        result = trainer.train(resume_from_checkpoint=str(resume_path))
    training_seconds = time.perf_counter() - training_started

    final_rel = f"runs/{job_name}/final"
    final_path = storage.local_path(final_rel)
    final_path.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(final_path))
    tokenizer = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(final_path)
    storage.push(final_rel)

    metrics = getattr(result, "metrics", {}) or {}
    state = getattr(trainer, "state", None)
    manifest = {
        "job": job_name,
        "config": job,
        "code_version": code_version(),
        "versions": {
            "trl": _version("trl"),
            "torch": _version("torch"),
            "transformers": _version("transformers"),
        },
        "gpu": _gpu_name(),
        "started_at": started_at,
        "ended_at": _utc_now(),
        "training_seconds": training_seconds,
        "steps": int(getattr(state, "global_step", 0)),
        "final_loss": metrics.get("train_loss"),
        "per_device_batch_size": job["per_device_batch_size"],
        "grad_accum": job["grad_accum"],
        "optim": job["optim"],
        "oom_attempt": attempt,
    }
    storage.write_text_remote(
        f"runs/{job_name}/manifest.json",
        json.dumps(manifest, indent=2, default=str) + "\n",
    )
    storage.write_text_remote(done_rel, "ok\n")
    return manifest


def _is_cuda_oom(exc: BaseException) -> bool:
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except ImportError:
        pass
    return "cuda" in str(exc).lower() and "out of memory" in str(exc).lower()


def _reexec_after_oom(current_attempt: int, job: dict) -> None:
    next_attempt = current_attempt + 1
    next_oom_profile(next_attempt, job)  # raises once the two fallbacks are exhausted
    env = os.environ.copy()
    env["SLLM_OOM_ATTEMPT"] = str(next_attempt)
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run resumable BF16 SFT")
    parser.add_argument("--config", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    job = get_job(cfg, args.job)
    setup_logging(cfg["local"], args.job)
    version = code_version()
    storage = Storage(cfg["local"], cfg["remote"])
    try:
        run_job(cfg, storage, args.job)
    except Exception as exc:
        attempt = int(os.environ.get("SLLM_OOM_ATTEMPT", "0"))
        if not _is_cuda_oom(exc):
            raise
        _reexec_after_oom(attempt, job)
    _ = version  # Resolve the code version before training as part of CLI setup.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
