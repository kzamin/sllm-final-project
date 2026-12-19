"""Resumable, sharded vLLM sampling and contamination probes."""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import logging
import os
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sllm.config import (
    code_version,
    get_job,
    load_config,
    prompt_kind,
    setup_logging,
    zeroshot_template,
)
from sllm.data import build_prompt, contamination_match, dumps_jsonl, problem_seed, read_jsonl
from sllm.grading import extract_pred, is_correct
from sllm.storage import Storage


@dataclass
class _TestSamplingParams:
    """Small stand-in used only when generation is injected by a CPU test."""

    n: int
    temperature: float
    top_k: int
    max_tokens: int
    stop: list[str] | None
    include_stop_str_in_output: bool
    seed: int


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _package_versions() -> dict[str, str]:
    versions = {}
    for package in ("vllm", "torch", "transformers"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except (ImportError, RuntimeError):
        pass
    return "cpu"


def _is_qwen35(model_path: str) -> bool:
    lowered = model_path.lower()
    return "qwen3.5" in lowered or "qwen3_5" in lowered


def needs_text_only(model_path: str) -> bool:
    """True when the checkpoint has a vision tower that should not be loaded.

    Qwen3.5 and Gemma 3 from 4B up ship a vision encoder. Gemma 3 270M and 1B,
    and every Gemma 2 checkpoint, are text-only.
    """
    lowered = model_path.lower()
    if _is_qwen35(model_path):
        return True
    if "gemma-3" in lowered or "gemma3" in lowered:
        return any(size in lowered for size in ("-4b", "-12b", "-27b"))
    return False


def _load_vllm(model_path: str, job: dict) -> tuple[Any, dict[str, Any]]:
    """Import and construct vLLM lazily so CPU-only imports remain possible."""
    try:
        from vllm import LLM
    except ImportError as exc:
        raise RuntimeError("vLLM is required to run sampling") from exc

    kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "max_model_len": job["max_model_len"],
        "gpu_memory_utilization": job["gpu_memory_utilization"],
        "enable_prefix_caching": True,
        "seed": job.get("seed", 0),
    }
    # The 9B profile forward on an L4 fills the card (weights 16.7 GiB)
    # before gpu_memory_utilization can shrink the KV cache. Cap the
    # profile batch so the linear-attention workspace fits.
    for key in ("max_num_seqs", "max_num_batched_tokens"):
        if job.get(key) is not None:
            kwargs[key] = job[key]
    if needs_text_only(model_path):
        # vLLM 0.33 accepts these on EngineArgs through LLM(**kwargs). They are
        # not named parameters of LLM.__init__, so a signature lookup misses them.
        # language_model_only sets every modality limit to 0 and skips the
        # vision-encoder cache profile, which OOMs an L4 on Qwen3.5 and would
        # waste memory on Gemma 3 4B.
        accepted = set(inspect.signature(LLM.__init__).parameters)
        try:
            from vllm.engine.arg_utils import EngineArgs

            accepted |= set(getattr(EngineArgs, "__dataclass_fields__", {}))
        except Exception:
            if any(
                parameter.kind == inspect.Parameter.VAR_KEYWORD
                for parameter in inspect.signature(LLM.__init__).parameters.values()
            ):
                accepted |= {"limit_mm_per_prompt", "language_model_only"}
        if "limit_mm_per_prompt" in accepted:
            kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        if "language_model_only" in accepted:
            kwargs["language_model_only"] = True
    try:
        return LLM(**kwargs), kwargs
    except Exception as exc:
        if _is_qwen35(model_path):
            raise RuntimeError(
                f"vLLM could not load Qwen3.5 model {model_path}; "
                "no substitute model will be used"
            ) from exc
        raise


def _call_llm_factory(factory: Any, model_path: str, kwargs: dict[str, Any]) -> Any:
    """Accept the common factory shapes used by lightweight test doubles."""
    if not callable(factory):
        return factory
    signature = inspect.signature(factory)
    candidates = (
        ((model_path, kwargs), {}),
        ((), kwargs),
        ((model_path,), {}),
        ((), {}),
    )
    for args, keyword_args in candidates:
        try:
            signature.bind(*args, **keyword_args)
        except TypeError:
            continue
        return factory(*args, **keyword_args)
    raise TypeError("llm_factory must accept (model_path, kwargs), model kwargs, or no arguments")


def _sampling_values(job: dict) -> dict[str, Any]:
    if job["stage"] == "contamination":
        return {
            "n": 1,
            "temperature": 0.0,
            "top_k": job.get("top_k", -1),
            "max_tokens": 128,
            "stop": None,
            "include_stop_str_in_output": False,
        }
    return {
        "n": job["n"],
        "temperature": job["temperature"],
        "top_k": job["top_k"],
        "max_tokens": job["max_tokens"],
        "stop": job.get("stop"),
        "include_stop_str_in_output": job.get("include_stop_str_in_output", False),
    }


def _make_sampling_params(
    values: dict[str, Any], seed: int, injected_generation: bool
) -> Any:
    kwargs = dict(values, seed=seed)
    if injected_generation:
        return _TestSamplingParams(**kwargs)
    from vllm import SamplingParams

    return SamplingParams(**kwargs)


def _shard_complete(storage: Storage, run_dir: str, index: int) -> bool:
    """A shard is finished only when both the jsonl and its meta file are remote."""
    stem = f"{run_dir}/shard_{index:04d}"
    return storage.exists(f"{stem}.jsonl") and storage.exists(f"{stem}.meta.json")


def _load_existing_shard(storage: Storage, rel: str) -> list[dict]:
    local = storage.local_path(rel)
    if not local.exists():
        storage.pull(rel)
    return read_jsonl(local)


def _read_existing_meta(storage: Storage, rel: str) -> dict:
    local = storage.local_path(rel)
    if not local.exists():
        storage.pull(rel)
    return json.loads(local.read_text(encoding="utf-8"))


def _write_and_push(storage: Storage, rel: str, text: str) -> None:
    storage.atomic_write(storage.local_path(rel), text)
    storage.push(rel)


def run_job(
    cfg: dict,
    storage: Storage,
    job_name: str,
    limit: int | None = None,
    llm_factory: Callable[[str, dict[str, Any]], Any] | None = None,
    generate: Callable[[Any, list[str], list[Any]], list[Any]] | None = None,
) -> int:
    """Run one sample or contamination job, with injectable CPU test doubles."""
    run_dir = f"runs/{job_name}"
    if storage.exists(f"{run_dir}/DONE"):
        print("already done")
        return 0
    job = get_job(cfg, job_name)
    if limit is None and job.get("limit") is not None:
        limit = int(job["limit"])
    if limit is not None and limit < 0:
        raise ValueError("--limit must be non-negative")

    if job.get("stage") not in ("sample", "contamination"):
        raise ValueError(f"{job_name} is not a sampling job")
    problems = read_jsonl(storage.ensure_local(job["problems"]))
    # offset selects a later slice so new jobs extend an existing pool without
    # resampling it. Shard files are numbered from 0 within the job.
    offset = int(job.get("offset", 0))
    if offset < 0:
        raise ValueError("offset must be non-negative")
    problems = problems[offset:]
    if limit is not None:
        problems = problems[:limit]

    started_at = _utc_now()
    wall_started = time.perf_counter()
    load_seconds = 0.0
    shard_size = int(job["shard_size"])
    shard_count = (len(problems) + shard_size - 1) // shard_size if shard_size else 0
    missing_shards = [
        index
        for index in range(shard_count)
        if not _shard_complete(storage, run_dir, index)
    ]

    llm = None
    llm_kwargs: dict[str, Any] = {}
    model_path = str(job["model_path"])
    injected_generation = llm_factory is not None or generate is not None
    if missing_shards:
        if model_path.startswith("runs/"):
            model_path = str(storage.ensure_local(model_path))
        load_started = time.perf_counter()
        if llm_factory is None:
            llm, llm_kwargs = _load_vllm(model_path, job)
        else:
            desired_kwargs = {
                "model": model_path,
                "dtype": "bfloat16",
                "max_model_len": job["max_model_len"],
                "gpu_memory_utilization": job["gpu_memory_utilization"],
                "enable_prefix_caching": True,
                "seed": job.get("seed", 0),
            }
            llm = _call_llm_factory(llm_factory, model_path, desired_kwargs)
            llm_kwargs = getattr(llm, "llm_kwargs", desired_kwargs)
        load_seconds = time.perf_counter() - load_started

    generate_fn = generate or (lambda model, prompts, params: model.generate(prompts, params))
    values = _sampling_values(job)
    kind = prompt_kind(job)
    template = zeroshot_template(cfg) if kind == "zeroshot" else None
    gpu = _gpu_name()

    for shard_index in range(shard_count):
        shard_rel = f"{run_dir}/shard_{shard_index:04d}.jsonl"
        if _shard_complete(storage, run_dir, shard_index):
            continue
        shard = problems[shard_index * shard_size : (shard_index + 1) * shard_size]
        prepared = []
        for original_index, row in enumerate(shard):
            prompt = build_prompt(row["problem"], kind, template)
            params = _make_sampling_params(
                values,
                problem_seed(int(job.get("seed", 0)), row["id"]),
                injected_generation,
            )
            prepared.append((len(prompt), original_index, row, prompt, params))
        prepared.sort(key=lambda item: item[0])
        prompts = [item[3] for item in prepared]
        params = [item[4] for item in prepared]

        before = time.perf_counter()
        results = generate_fn(llm, prompts, params)
        elapsed = time.perf_counter() - before
        if len(results) != len(prepared):
            raise RuntimeError(
                f"generator returned {len(results)} results for {len(prepared)} prompts"
            )

        rows_by_original: list[list[dict] | None] = [None] * len(shard)
        output_tokens = 0
        prompt_token_counts: list[int] = []
        for (_, original_index, source, _, _), result in zip(prepared, results):
            if hasattr(result, "prompt_token_ids") and result.prompt_token_ids is not None:
                prompt_token_counts.append(len(result.prompt_token_ids))
            output_rows = []
            for sample_index, output in enumerate(result.outputs):
                text = output.text
                token_count = len(output.token_ids)
                output_tokens += token_count
                if kind == "contamination":
                    match = bool(contamination_match(source["problem"], text))
                    output_rows.append(
                        {
                            "id": source["id"],
                            "sample_idx": sample_index,
                            "text": text,
                            "n_output_tokens": token_count,
                            "finish_reason": output.finish_reason,
                            "pred": None,
                            "match": match,
                            "correct": match,
                        }
                    )
                else:
                    pred = extract_pred(text)
                    output_rows.append(
                        {
                            "id": source["id"],
                            "sample_idx": sample_index,
                            "text": text,
                            "n_output_tokens": token_count,
                            "finish_reason": output.finish_reason,
                            "pred": pred,
                            "correct": bool(is_correct(pred, source["answer"])),
                        }
                    )
            rows_by_original[original_index] = output_rows

        output_rows = [row for group in rows_by_original if group is not None for row in group]
        expected_samples = len(shard) * int(values["n"])
        if len(output_rows) != expected_samples:
            raise RuntimeError(
                f"generator returned {len(output_rows)} samples, expected {expected_samples}"
            )
        meta = {
            "n_problems": len(shard),
            "n_samples": len(output_rows),
            "output_tokens": output_tokens,
            "prompt_tokens": (
                sum(prompt_token_counts) if len(prompt_token_counts) == len(shard) else None
            ),
            "generate_seconds": elapsed,
            "gpu_name": gpu,
        }
        _write_and_push(storage, shard_rel, dumps_jsonl(output_rows))
        meta_rel = f"{run_dir}/shard_{shard_index:04d}.meta.json"
        _write_and_push(storage, meta_rel, json.dumps(meta, indent=2) + "\n")

    all_rows: list[dict] = []
    metas: list[dict] = []
    for shard_index in range(shard_count):
        stem = f"{run_dir}/shard_{shard_index:04d}"
        all_rows.extend(_load_existing_shard(storage, f"{stem}.jsonl"))
        metas.append(_read_existing_meta(storage, f"{stem}.meta.json"))
    finish_counts = Counter(str(row.get("finish_reason")) for row in all_rows)
    total_samples = len(all_rows)
    generate_seconds = sum(float(meta["generate_seconds"]) for meta in metas)
    output_token_total = sum(int(meta.get("output_tokens") or 0) for meta in metas)
    manifest = {
        "job": job_name,
        "config": _json_safe(job),
        "code_version": code_version(),
        "versions": _package_versions(),
        "gpu": metas[0]["gpu_name"] if metas else gpu,
        "llm_kwargs": _json_safe(llm_kwargs),
        "started_at": started_at,
        "ended_at": _utc_now(),
        # wall_seconds and load_seconds cover this invocation only. A resumed job
        # keeps generate_seconds for all shards.
        "wall_seconds": time.perf_counter() - wall_started,
        "load_seconds": load_seconds,
        "generate_seconds": generate_seconds,
        "n_samples": total_samples,
        "output_tokens": output_token_total,
        "answers_per_second": total_samples / generate_seconds if generate_seconds else None,
        "output_tokens_per_second": (
            output_token_total / generate_seconds if generate_seconds else None
        ),
        "speed_settings": {
            "max_num_seqs": job.get("max_num_seqs"),
            "max_num_batched_tokens": job.get("max_num_batched_tokens"),
            "max_model_len": job.get("max_model_len"),
            "dtype": "bfloat16",
            "quantization": None,
            "kv_cache_dtype": None,
        },
        "finish_reason_counts": dict(sorted(finish_counts.items())),
        "length_rate": (
            finish_counts.get("length", 0) / total_samples if total_samples else 0.0
        ),
    }
    if job["stage"] == "contamination":
        manifest["match_rate"] = (
            sum(bool(row.get("match")) for row in all_rows) / total_samples
            if total_samples
            else 0.0
        )
    _write_and_push(storage, f"{run_dir}/manifest.json", json.dumps(manifest, indent=2) + "\n")
    storage.write_text_remote(f"{run_dir}/DONE", "ok\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a sharded vLLM sampling job")
    parser.add_argument("--config", required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg["local"], args.job)
    storage = Storage(cfg["local"], cfg["remote"])
    try:
        return run_job(cfg, storage, args.job, args.limit)
    except Exception:
        if not os.environ.get("SLLM_CONTINUE_ON_FAIL"):
            raise
        logging.getLogger(__name__).exception("job %s failed", args.job)
        try:
            storage.write_text_remote(f"runs/{args.job}/FAILED", traceback.format_exc())
        except Exception:
            logging.getLogger(__name__).exception("could not write FAILED marker for %s", args.job)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
