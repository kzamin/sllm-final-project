"""GPTQ weight-only INT4 (W4A16) with llm-compressor (Experiment 10).

    python -m scripts.quantize_w4a16 --config configs/exp10.yaml --job e10_quant_wc_int4

Same recipe for every model: group size 128, symmetric, 256 calibration samples from val500 (the production
four-shot prompt followed by the problem's reference MATH solution, cut at 2,048 tokens), ``lm_head`` and the
embeddings left in BF16. Layer types that cannot be quantized go in the job's ``ignore`` list, which the config
shares between both models. Output: ``runs/<job>/model/`` (compressed-tensors checkpoint + tokenizer),
``runs/<job>/recipe.json`` and a ``DONE`` marker. A failure is written to recipe.json (status "failed") and the job
still ends with DONE, so the orchestrator does not retry it forever; the benchmark then records INT4 as unsupported.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import traceback
from importlib import metadata

from sllm.config import get_job, load_config, setup_logging
from sllm.data import build_prompt, problem_id, read_jsonl
from sllm.storage import Storage

SCHEME = "W4A16"  # llm-compressor preset: 4-bit integer weights, group size 128, symmetric, 16-bit activations
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
            "prealgebra", "precalculus")


def calibration_texts(rows: list[dict], solutions: dict[str, str], n: int, seed: int = 0) -> list[dict]:
    """n val rows in a fixed random order that have a reference solution: {id, text}.

    The text is the production prompt (Minerva four-shot, ending in "Solution:") plus the reference solution, so the
    calibration activations look like what the model sees when it generates an answer.
    """
    rows = sorted((r for r in rows if solutions.get(r["id"])), key=lambda r: r["id"])
    picked = random.Random(seed).sample(rows, min(n, len(rows)))
    return [{"id": r["id"], "text": build_prompt(r["problem"], "fewshot_math") + "\n" + solutions[r["id"]].strip()}
            for r in picked]


def load_reference_solutions(ids: set[str]) -> dict[str, str]:
    """Reference solutions for the given problem ids from the MATH train set (val500 does not store them)."""
    from datasets import load_dataset

    out: dict[str, str] = {}
    for subject in SUBJECTS:
        for doc in load_dataset("EleutherAI/hendrycks_math", subject, split="train"):
            pid = problem_id(doc["problem"])
            if pid in ids:
                out[pid] = doc["solution"]
    return out


def versions() -> dict:
    out = {}
    for pkg in ("llmcompressor", "compressed-tensors", "transformers", "torch", "vllm"):
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def quantize(job: dict, storage: Storage, recipe: dict) -> None:
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, max_len, n = job["model_path"], int(job.get("max_seq_len", 2048)), int(job.get("n_calibration", 256))
    tok = AutoTokenizer.from_pretrained(name)
    method, scheme = job.get("method", "gptq"), job.get("scheme", SCHEME)
    ds, calib = None, []
    if method == "gptq":  # RTN (data-free) needs no calibration data
        rows = read_jsonl(storage.ensure_local(job["problems"]))
        solutions = load_reference_solutions({r["id"] for r in rows})
        calib = calibration_texts(rows, solutions, n, seed=int(job.get("seed", 0)))
        recipe["calibration_ids"] = [c["id"] for c in calib]
        enc = [tok(c["text"], truncation=True, max_length=max_len, add_special_tokens=False) for c in calib]
        recipe["calibration_tokens_mean"] = sum(len(e["input_ids"]) for e in enc) / len(enc)
        recipe["calibration_truncated"] = sum(len(e["input_ids"]) >= max_len for e in enc)
        ds = Dataset.from_dict({"input_ids": [e["input_ids"] for e in enc],
                                "attention_mask": [e["attention_mask"] for e in enc]})

    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)  # stays on the CPU: sequential onloading
    ignore = list(job.get("ignore", ["lm_head"]))
    if method == "gptq":
        mod = GPTQModifier(targets="Linear", scheme=scheme, ignore=ignore, dampening_frac=float(job.get("dampening_frac", 0.01)))
    else:  # "rtn": round-to-nearest weights, no calibration (the NVFP4 weight-only trial)
        mod = QuantizationModifier(targets="Linear", scheme=scheme, ignore=ignore)
    t0 = time.time()
    if ds is not None:
        oneshot(model=model, dataset=ds, recipe=mod, max_seq_length=max_len, num_calibration_samples=len(calib),
                pipeline=job.get("pipeline", "sequential"))
    else:
        oneshot(model=model, recipe=mod)
    recipe["quantize_seconds"] = time.time() - t0
    out = storage.local_path(f"runs/{job['name']}/model")
    model.save_pretrained(out, save_compressed=True)
    tok.save_pretrained(out)
    from scripts.strip_visual import strip_visual  # the 9B carries a vision tower that vLLM's language-only loader rejects
    recipe["strip_visual"] = strip_visual(out)
    recipe["model_class"] = type(model).__name__
    cfg = json.loads((out / "config.json").read_text())
    recipe["quantization_config"] = cfg.get("quantization_config")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--job", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    job = get_job(cfg, args.job)
    setup_logging(cfg["local"], args.job)
    storage = Storage(cfg["local"], cfg["remote"])
    rel = f"runs/{args.job}"
    if storage.exists(f"{rel}/DONE"):
        print("already done")
        return
    scheme, method = job.get("scheme", SCHEME), job.get("method", "gptq")
    recipe = {"job": args.job, "model": job["model_path"], "scheme": scheme,
              "method": "GPTQ (llm-compressor)" if method == "gptq" else "round-to-nearest, no calibration (llm-compressor)",
              "group_size": 128 if scheme == SCHEME else None, "symmetric": True, "ignore": list(job.get("ignore", ["lm_head"])),
              "max_seq_len": int(job.get("max_seq_len", 2048)), "n_calibration": int(job.get("n_calibration", 256)),
              "calibration_source": job.get("problems") if method == "gptq" else None, "versions": versions(), "started": time.strftime("%F %T")}
    cap = float(job.get("time_cap_s", 3600))

    def too_slow() -> None:  # a hung or very slow job must not hold the VM: record it and exit
        recipe.update(status="failed", error=f"time cap {cap:.0f}s reached")
        storage.write_text_remote(f"{rel}/recipe.json", json.dumps(recipe, indent=2))
        storage.write_text_remote(f"{rel}/DONE", "failed\n")
        os._exit(3)

    timer = threading.Timer(cap, too_slow)
    timer.daemon = True
    timer.start()
    t0 = time.time()
    try:
        quantize(job, storage, recipe)
        recipe["status"] = "ok"
        storage.push(f"{rel}/model")
    except Exception as exc:
        traceback.print_exc()
        recipe.update(status="failed", error=repr(exc)[:2000])
    finally:
        timer.cancel()
    recipe["total_seconds"] = time.time() - t0
    storage.write_text_remote(f"{rel}/recipe.json", json.dumps(recipe, indent=2))
    storage.write_text_remote(f"{rel}/DONE", f"{recipe['status']}\n")


if __name__ == "__main__":
    main()
