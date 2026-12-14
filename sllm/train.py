"""BF16 full fine-tuning, LoRA, QLoRA, and sequence packing with remotely resumable checkpoints."""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sllm.config import code_version, get_job, load_config, setup_logging
from sllm.storage import Storage

TRAINING_MODES = ("full", "lora", "qlora")


def validate_training_mode(job: dict) -> str:
    """Validate and return ``training_mode`` (full | lora | qlora)."""
    mode = str(job.get("training_mode", "full")).strip().lower()
    if mode not in TRAINING_MODES:
        raise ValueError(f"unsupported training_mode {mode!r}; expected one of {TRAINING_MODES}")
    if mode == "full" and job.get("full_finetune") is not True:
        raise ValueError("training_mode=full requires full_finetune=true")
    if job.get("dtype") != "bfloat16":
        raise ValueError("train.py requires dtype=bfloat16 as compute/weight dtype")
    return mode


def build_lora_config(job: dict) -> dict[str, Any]:
    """Build PEFT LoraConfig keyword arguments from a job dict (dependency-free)."""
    target = job.get("lora_target_modules", "all-linear")
    return {
        "r": int(job.get("lora_r", 16)),
        "lora_alpha": int(job.get("lora_alpha", 32)),
        "lora_dropout": float(job.get("lora_dropout", 0.05)),
        "target_modules": list(target) if isinstance(target, (list, tuple)) else str(target),
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }


def _param_counts(model: Any) -> tuple[int | None, int | None]:
    if model is None or not hasattr(model, "parameters"):
        return None, None
    trainable = total = 0
    for p in model.parameters():
        n = int(p.numel())
        total += n
        if getattr(p, "requires_grad", False):
            trainable += n
    return trainable, total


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


def publish_snapshot(storage: Storage, job_name: str, step: int, save_fn: Callable[[str], None]) -> str:
    """Save and push a weights-only snapshot at ``runs/<job>/snap/step-<step>``.

    Unlike checkpoints, snapshots are kept after later saves and after cleanup_checkpoints.
    The local copy is removed once pushed, since the VM disk is small.
    """
    rel = f"runs/{job_name}/snap/step-{step}"
    local = storage.local_path(rel)
    local.mkdir(parents=True, exist_ok=True)
    save_fn(str(local))
    storage.push(rel)
    shutil.rmtree(local, ignore_errors=True)
    return rel


def next_oom_profile(attempt: int, job: dict) -> dict:
    """Return the settings for OOM attempt 0, 1, or 2."""
    if attempt >= 3:
        raise RuntimeError("CUDA OOM fallbacks exhausted after attempt 2")
    profile = {
        "per_device_batch_size": job["per_device_batch_size"],
        "grad_accum": job["grad_accum"],
        "optim": job.get("optim", "adamw_torch"),
        "gradient_checkpointing": job.get("gradient_checkpointing", True),
    }
    # Fallbacks trade speed for memory only. The optimizer is never changed,
    # because that would change training.
    if attempt >= 1:
        profile["gradient_checkpointing"] = True
    if attempt >= 2:
        batch = int(job["per_device_batch_size"])
        accum = int(job["grad_accum"])
        profile.update(per_device_batch_size=max(1, batch // 2), grad_accum=accum * (batch // max(1, batch // 2)))
    return profile


def steps_for_epochs(epochs: float, rows: int, batch: int, accum: int) -> int:
    """Optimizer steps needed to pass over ``rows`` examples ``epochs`` times."""
    return max(1, math.ceil(epochs * rows / (batch * accum)))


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
    resume_path: Path | None = None,
):
    # Heavy training dependencies stay out of module import so CPU tests do not
    # need torch, datasets, transformers, peft, or TRL installed.
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    mode = validate_training_mode(job)
    packing = bool(job.get("packing", False))

    tokenizer = AutoTokenizer.from_pretrained(job["model_path"])
    # Qwen3.5 checkpoints are saved with "model.language_model." key names that
    # Trainer's resume loader does not map back, so it silently loads no weights.
    # from_pretrained maps them, so load the checkpoint weights here. Trainer
    # then restores the optimizer, scheduler and step.
    weights = str(resume_path) if resume_path is not None else job["model_path"]
    if mode == "qlora":
        from transformers import BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            weights, quantization_config=bnb_config, dtype=torch.bfloat16, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(weights, dtype=torch.bfloat16)
    model.config.use_cache = False

    peft_config = None
    if mode in ("lora", "qlora"):
        from peft import LoraConfig

        peft_config = LoraConfig(**build_lora_config(job))

    dataset = load_dataset("json", data_files=str(train_path), split="train")
    if not {"prompt", "completion"}.issubset(dataset.column_names):
        raise ValueError("SFT data must contain prompt and completion columns")
    sft_params = inspect.signature(SFTConfig).parameters
    if "completion_only_loss" not in sft_params:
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

    snapshot_steps = {int(x) for x in job.get("snapshot_steps") or []}

    class SnapshotCallback(TrainerCallback):
        trainer = None  # set after the trainer exists

        def on_step_end(self, args, state, control, **kwargs):
            step = int(state.global_step)
            if step in snapshot_steps and self.trainer is not None:
                def save(path: str) -> None:
                    self.trainer.save_model(path)
                    tok = getattr(self.trainer, "processing_class", None)
                    if tok is not None:
                        tok.save_pretrained(path)

                try:
                    publish_snapshot(storage, job_name, step, save)
                except Exception as exc:  # a failed snapshot must not kill an hour of training
                    print(f"SNAPSHOT FAILED at step {step}: {exc!r}", flush=True)
            return control

    snapshot_callback = SnapshotCallback()
    sft_kwargs: dict[str, Any] = dict(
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
        report_to="wandb" if os.environ.get("WANDB_API_KEY") and importlib.util.find_spec("wandb") else "none",
        run_name=job_name,
        logging_steps=10,
        seed=int(job.get("seed", 0)),
        data_seed=int(job.get("seed", 0)),
        shuffle_dataset=True,
        bf16=True,
        optim=job["optim"],
        completion_only_loss=True,
    )
    if packing:
        if "packing" not in sft_params:
            raise RuntimeError("installed TRL SFTConfig does not support packing=True")
        sft_kwargs["packing"] = True
    args = SFTConfig(**sft_kwargs)
    # TRL 1.17.1's dataset preparation appends tokenizer.eos_token to a
    # completion only when it does not already end with that token.
    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[PublishCheckpointCallback(), snapshot_callback],
    )
    if peft_config is not None:
        trainer_kwargs["peft_config"] = peft_config
    trainer = SFTTrainer(**trainer_kwargs)
    snapshot_callback.trainer = trainer
    return trainer


def _reset_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def _peak_memory_bytes() -> int | None:
    try:
        import torch

        return int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None
    except ImportError:
        return None


def _dataset_tokens(trainer) -> int | None:
    dataset = getattr(trainer, "train_dataset", None)
    if dataset is None or "input_ids" not in getattr(dataset, "column_names", []):
        return None
    return sum(len(ids) for ids in dataset["input_ids"])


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
    mode = validate_training_mode(job)
    packing = bool(job.get("packing", False))
    attempt = int(os.environ.get("SLLM_OOM_ATTEMPT", "0"))
    job.update(next_oom_profile(attempt, job))

    data_rel = f"runs/{job['data']}/train.jsonl"
    storage.pull(data_rel)
    train_text = storage.local_path(data_rel).read_text(encoding="utf-8")
    if not train_text.strip():
        raise RuntimeError(f"{data_rel} has no training rows")
    rows = sum(1 for line in train_text.splitlines() if line.strip())
    if job.get("epochs") is not None:
        job["max_steps"] = steps_for_epochs(
            float(job["epochs"]), rows, int(job["per_device_batch_size"]), int(job["grad_accum"])
        )
    previous_rel, resume_path = _read_latest(storage, job_name)
    resumed_from_step = int(resume_path.name.rsplit("-", 1)[1]) if resume_path else 0
    output_dir = storage.local_path(f"runs/{job_name}/checkpoints")
    output_dir.mkdir(parents=True, exist_ok=True)

    started_at = _utc_now()
    factory = trainer_factory or _default_trainer_factory
    wall_started = time.perf_counter()
    _reset_peak_memory()
    trainer = factory(
        job=job,
        train_path=storage.local_path(data_rel),
        output_dir=output_dir,
        storage=storage,
        job_name=job_name,
        previous_rel=previous_rel,
        resume_path=resume_path,
    )
    load_seconds = time.perf_counter() - wall_started
    training_started = time.perf_counter()
    if resume_path is None:
        result = trainer.train()
    else:
        result = trainer.train(resume_from_checkpoint=str(resume_path))
    training_seconds = time.perf_counter() - training_started
    peak_memory = _peak_memory_bytes()
    trainable_params, total_params = _param_counts(getattr(trainer, "model", None))
    trainable_pct = (
        100.0 * trainable_params / total_params
        if trainable_params is not None and total_params
        else None
    )

    final_rel = f"runs/{job_name}/final"
    final_path = storage.local_path(final_rel)
    final_path.mkdir(parents=True, exist_ok=True)
    tokenizer = getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None)
    merge_adapter = bool(job.get("merge_adapter", mode in ("lora", "qlora")))
    if mode in ("lora", "qlora") and merge_adapter and hasattr(getattr(trainer, "model", None), "merge_and_unload"):
        # Always keep the raw adapter copy; for QLoRA reload the BF16 base before merging
        # so merged weights do not inherit 4-bit NF4 dequantization artefacts.
        adapter_rel = f"runs/{job_name}/adapter"
        adapter_path = storage.local_path(adapter_rel)
        adapter_path.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(adapter_path))
        storage.push(adapter_rel)
        if mode == "qlora":
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM

            del trainer.model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            base = AutoModelForCausalLM.from_pretrained(job["model_path"], dtype=torch.bfloat16)
            merged = PeftModel.from_pretrained(base, str(adapter_path)).merge_and_unload()
            merged.save_pretrained(str(final_path))
            del merged, base
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            merged = trainer.model.merge_and_unload()
            merged.save_pretrained(str(final_path))
    else:
        trainer.save_model(str(final_path))
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(final_path)
    storage.push(final_rel)

    metrics = getattr(result, "metrics", {}) or {}
    state = getattr(trainer, "state", None)
    steps = int(getattr(state, "global_step", 0))
    session_steps = max(0, steps - resumed_from_step)
    token_count = _dataset_tokens(trainer)
    trained_tokens = None
    if packing:
        # Packed sequences fill up to max_seq_len tokens per row.
        drawn = session_steps * int(job["per_device_batch_size"]) * int(job["grad_accum"])
        trained_tokens = int(drawn * int(job["max_seq_len"]))
    elif token_count is not None and rows:
        # Estimate: mean tokens per row times examples drawn in this session.
        drawn = session_steps * int(job["per_device_batch_size"]) * int(job["grad_accum"])
        trained_tokens = int(token_count / rows * drawn)
    manifest = {
        "job": job_name,
        "config": job,
        "code_version": code_version(),
        "versions": {
            "trl": _version("trl"),
            "torch": _version("torch"),
            "transformers": _version("transformers"),
            "peft": _version("peft"),
            "bitsandbytes": _version("bitsandbytes"),
        },
        "gpu": _gpu_name(),
        "started_at": started_at,
        "ended_at": _utc_now(),
        "training_mode": mode,
        "packing": packing,
        "lora_config": build_lora_config(job) if mode in ("lora", "qlora") else None,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": trainable_pct,
        "training_seconds": training_seconds,
        "steps": steps,
        "max_steps": int(job["max_steps"]),
        "epochs": job.get("epochs"),
        "rows": rows,
        # Timings cover this invocation; resumed_from_step is 0 for a fresh run.
        "resumed_from_step": resumed_from_step,
        # Marks runs made after the resume fix; earlier resumed runs lost their weights.
        "resume_weights_from_checkpoint": resume_path is not None,
        "load_seconds": load_seconds,
        "wall_seconds": time.perf_counter() - wall_started,
        "seconds_per_step": training_seconds / session_steps if session_steps else None,
        "trained_tokens_estimate": trained_tokens,
        "tokens_per_second": (
            trained_tokens / training_seconds if trained_tokens and training_seconds else None
        ),
        "peak_gpu_memory_bytes": peak_memory,
        "gradient_checkpointing": job.get("gradient_checkpointing"),
        "final_loss": metrics.get("train_loss"),
        "per_device_batch_size": job["per_device_batch_size"],
        "grad_accum": job["grad_accum"],
        "optim": job["optim"],
        "oom_attempt": attempt,
        "snapshot_steps": job.get("snapshot_steps"),
    }
    storage.write_text_remote(
        f"runs/{job_name}/manifest.json",
        json.dumps(manifest, indent=2, default=str) + "\n",
    )
    storage.write_text_remote(done_rel, "ok\n")
    if job.get("cleanup_checkpoints"):
        # The final model is uploaded, so the resume state is no longer needed.
        storage.delete(f"runs/{job_name}/checkpoints")
        shutil.rmtree(output_dir, ignore_errors=True)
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
    os.execvpe(sys.executable, [sys.executable, "-m", "sllm.train", *sys.argv[1:]], env)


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
