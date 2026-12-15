"""Engine benchmark driver (Experiment 7, Part D). Config-driven, skips finished cells.

    python -m scripts.bench.run --config configs/exp07_bench.yaml --job e7_bench

Results: runs/<job>/results/bench.jsonl (one line per engine/model/mode/load/repeat) and
runs/<job>/requests/<cell>.jsonl (one line per request). A failed engine or model is
recorded in errors.jsonl and the run continues with the next one.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
import time
import traceback
from pathlib import Path

from scripts.bench.client import run_requests
from scripts.bench.common import (STOP, USD_PER_HOUR, append_jsonl, grade, make_bench250, pct, prompts_for,
                                  read_results)
from scripts.bench.gpu_monitor import GpuMonitor
from scripts.bench.servers import Server
from sllm.config import get_job, load_config, setup_logging
from sllm.data import dumps_jsonl, read_jsonl
from sllm.storage import Storage

PROD = {"temperature": 0.7, "max_tokens": 1024}
SWEEP = {"temperature": 0.7, "max_tokens": 256}


def versions() -> dict:
    out = {"python": platform.python_version()}
    try:
        import torch
        out["torch"] = torch.__version__
    except Exception:
        pass
    return out


def summarise(cell: dict, results: list[dict], golds: list[str | None], wall: float, monitor: GpuMonitor,
              grade_answers: bool) -> dict:
    ok = [r for r in results if r.get("ok")]
    n_answers = sum(int(r.get("n_samples", 1)) for r in ok)
    out_tok = sum(r.get("output_tokens") or 0 for r in ok)
    in_tok = sum(r.get("prompt_tokens") or 0 for r in ok)
    ttft = [r["ttft"] for r in ok if r.get("ttft") is not None]
    e2e = [r["e2e"] for r in ok if r.get("e2e") is not None]
    tpot = [(r["e2e"] - r["ttft"]) / (r["output_tokens"] - 1) for r in ok
            if r.get("ttft") is not None and (r.get("output_tokens") or 0) > 1]
    length_stops = sum(
        sum(f == "length" for f in r["finishes"]) if r.get("finishes") else int(r.get("finish") == "length")
        for r in ok
    )
    row = {**cell, "n_requests": len(results), "n_answers": n_answers, "failed_requests": len(results) - len(ok),
           "wall_seconds": wall, "output_tokens": out_tok,
           "output_tokens_per_s": out_tok / wall if wall else None,
           "total_tokens_per_s": (out_tok + in_tok) / wall if wall else None,
           "answers_per_s": n_answers / wall if wall else None,
           "mean_output_tokens": out_tok / n_answers if n_answers else None,
           "share_stopped_by_length": length_stops / n_answers if n_answers else None}
    for name, vals in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e)):
        for q in (50, 95, 99):
            row[f"{name}_p{q}"] = pct(vals, q)
    row.update(monitor.summary(wall, out_tok))
    if grade_answers:
        correct = 0
        for r, g in zip(results, golds):
            if not r.get("ok") or g is None:
                continue
            texts = r.get("texts") or [r["text"]]
            correct += sum(grade(t, g) for t in texts)
        row["accuracy"] = 100 * correct / n_answers if n_answers else None  # of completed answers
        row["acc_basis"] = "completed"
        row["correct_answers_per_s"] = correct / wall if wall else None
        row["usd_per_1k_correct_answers"] = (USD_PER_HOUR * wall / 3600) / (correct / 1000) if correct else None
    row["usd_per_1m_output_tokens"] = (USD_PER_HOUR * wall / 3600) / (out_tok / 1e6) if out_tok else None
    for k in ("quantization", "weight_bits", "spec_method", "spec_acceptance_rate", "spec_mean_accepted_tokens"):
        row[k] = None
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--job", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    job = get_job(cfg, args.job)
    setup_logging(cfg["local"], args.job)
    storage = Storage(cfg["local"], cfg["remote"])
    if storage.exists(f"runs/{args.job}/DONE"):
        print("already done")
        return
    root = storage.local_path(f"runs/{args.job}")
    results_path = root / "results" / "bench.jsonl"
    errors_path = root / "errors.jsonl"
    # Resume: pull earlier results so finished cells are skipped.
    for rel in ("results/bench.jsonl", "errors.jsonl"):
        try:
            storage.pull(f"runs/{args.job}/{rel}")
        except Exception:
            pass

    pilot = read_jsonl(storage.ensure_local(job["problems"]))
    try:
        bench = read_jsonl(storage.ensure_local("data/bench250.jsonl"))
    except Exception:
        bench = make_bench250(pilot, 250, 0)
        storage.local_path("data/bench250.jsonl").parent.mkdir(parents=True, exist_ok=True)
        storage.local_path("data/bench250.jsonl").write_text(dumps_jsonl(bench), encoding="utf-8")
        storage.push("data/bench250.jsonl")
    ids = {b["id"] for b in bench}
    warm = [p for p in pilot if p["id"] not in ids][:8]
    if job.get("limit_problems"):  # smoke runs
        bench = bench[: int(job["limit_problems"])]
    base_prompts = prompts_for(bench)
    base_golds = [b["answer"] for b in bench]
    warm_prompts = prompts_for(warm)

    if job.get("variants"):  # Experiment 8: variant benchmark, see scripts/bench/variants.py
        from scripts.bench.variants import run_variants
        try:
            run_variants(job, args.job, storage, root, bench, warm_prompts, prompts_for, errors_path, results_path)
        finally:
            for rel in ("results/bench.jsonl", "errors.jsonl"):
                if (root / rel).exists():
                    storage.push(f"runs/{args.job}/{rel}")
        storage.write_text_remote(f"runs/{args.job}/DONE", "ok\n")
        return

    def done(key: dict) -> bool:
        return any(all(r.get(k) == v for k, v in key.items()) for r in read_results(results_path))

    def save(cell: dict, row: dict, results: list[dict]) -> None:
        append_jsonl(results_path, row)
        name = "_".join(str(cell[k]) for k in ("engine", "model", "mode", "in_flight", "repeat"))
        path = root / "requests" / f"{name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps_jsonl([{k: v for k, v in r.items()} for r in results]), encoding="utf-8")
        for rel in ("results/bench.jsonl", f"requests/{name}.jsonl"):
            storage.push(f"runs/{args.job}/{rel}")

    for engine in job["engines"]:
        for mkey, mcfg in job["models"].items():
            if engine == "trtllm" and mkey == "9b" and job.get("trtllm_skip_9b", True):
                continue
            tag = f"{engine}/{mkey}"
            try:
                run_engine_model(engine, mkey, mcfg, job, root, base_prompts, base_golds, warm_prompts,
                                 done, save, results_path)
            except Exception as exc:
                traceback.print_exc()
                append_jsonl(errors_path, {"engine": engine, "model": mkey, "error": repr(exc)[:500],
                                           "when": time.strftime("%F %T")})
                storage.push(f"runs/{args.job}/errors.jsonl")
            finally:
                storage.push(f"runs/{args.job}/results/bench.jsonl") if results_path.exists() else None
    storage.write_text_remote(f"runs/{args.job}/DONE", "ok\n")


def run_engine_model(engine, mkey, mcfg, job, root, prompts, golds, warm, done, save, results_path) -> None:
    model = mcfg["name"]
    reps = int(job.get("repeats", 3))
    n_prod = int(mcfg["requests_per_problem"])
    prod_prompts = [p for p in prompts for _ in range(n_prod)]
    prod_golds = [g for g in golds for _ in range(n_prod)]
    cell0 = {"engine": engine, "model": mkey, "model_name": model, "gpu": "NVIDIA L4", **versions()}
    plan = [("production", int(mcfg["in_flight"]), r) for r in range(1 if f"{engine}:{mkey}" in job.get("single_repeat", []) or engine == "transformers" else reps)]
    for lf in mcfg["sweep"]:
        plan.append(("sweep", int(lf), 0))
    if engine == "vllm_offline":  # the offline path has no server, so only the production workload applies
        plan = [x for x in plan if x[0] == "production"]
    plan = [(m, f, r) for (m, f, r) in plan if not done({"engine": engine, "model": mkey, "mode": m, "in_flight": f, "repeat": r})]
    if not plan:
        return

    if engine == "transformers":
        from scripts.bench.hf_generate import generate_all
        bs = int(mcfg.get("hf_batch", 16))
        for mode, flight, rep in plan:
            params = PROD if mode == "production" else SWEEP
            ps = prod_prompts if mode == "production" else prompts[: (8 if flight == 1 else 64)]
            gs = prod_golds if mode == "production" else None
            batch = bs if mode == "production" else flight
            with GpuMonitor() as mon:
                res, wall, info = generate_all(model, ps, batch, {**params, "top_k": 3}, STOP,
                                               ignore_eos=(mode == "sweep"),
                                               deadline_s=job.get("hf_deadline_s", 1800))
            cell = {**cell0, "mode": mode, "in_flight": flight, "repeat": rep, "engine_version": "transformers",
                    "flags": {"batch": batch}, "load_seconds": info["load_seconds"], "partial": info["partial"],
                    "prefix_cache_hit_rate": None}
            row = summarise(cell, res, gs or [None] * len(res), wall, mon, mode == "production")
            row["peak_gpu_gb"] = info["peak_gpu_gb"]
            row["ttft_p50"] = row["ttft_p95"] = row["ttft_p99"] = None
            save(cell, row, res)
        return

    if engine == "vllm_offline":
        from vllm import LLM, SamplingParams
        t0 = time.time()
        llm = LLM(model=model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.92,
                  enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0},
                  language_model_only=True, **({"max_num_seqs": mcfg["max_num_seqs"], "max_num_batched_tokens": 4096}
                                              if mcfg.get("max_num_seqs") else {}))
        load = time.time() - t0
        for mode, flight, rep in plan:
            if mode != "production":
                continue
            sp = SamplingParams(temperature=0.7, top_k=3, max_tokens=1024, stop=STOP, include_stop_str_in_output=True)
            with GpuMonitor() as mon:
                t1 = time.perf_counter()
                outs = llm.generate(prod_prompts, sp)
                wall = time.perf_counter() - t1
            res = [{"ok": True, "text": o.outputs[0].text, "ttft": None, "e2e": None,
                    "finish": o.outputs[0].finish_reason, "output_tokens": len(o.outputs[0].token_ids),
                    "prompt_tokens": len(o.prompt_token_ids)} for o in outs]
            cell = {**cell0, "mode": mode, "in_flight": flight, "repeat": rep, "engine_version": "vllm offline",
                    "flags": {}, "load_seconds": load, "prefix_cache_hit_rate": None}
            save(cell, summarise(cell, res, prod_golds, wall, mon, True), res)
        del llm
        return

    if engine in ("sglang", "trtllm"):
        import subprocess
        rc = subprocess.run(["bash", "scripts/bench/setup_engines.sh", engine]).returncode
        if rc != 0:
            raise RuntimeError(f"setup for {engine} failed with exit {rc}")
    srv = Server(engine, model, root / "server_logs" / f"{engine}_{mkey}.log",
                 max_num_seqs=mcfg.get("max_num_seqs") if engine == "vllm" else None,
                 setup_timeout=int(job.get("trtllm_setup_s", 3600)) if engine == "trtllm" else 1800)
    srv.stop()
    try:
        load = srv.start()
        facts = srv.log_facts()
        # Warm-up: 8 requests on problems outside the 250, not counted.
        asyncio.run(run_requests(srv.base_url, model, warm, 8, PROD, srv.extra_body(False)))
        for mode, flight, rep in plan:
            params = PROD if mode == "production" else SWEEP
            if mode == "production":
                ps, gs = prod_prompts, prod_golds
            else:
                ps, gs = prompts[: (8 if flight == 1 else 64)], None
            before = srv.prefix_counters()
            with GpuMonitor() as mon:
                res, wall = asyncio.run(run_requests(srv.base_url, model, ps, flight, params,
                                                     srv.extra_body(mode == "sweep")))
            after = srv.prefix_counters()
            hit = None
            if before and after and after[1] > before[1]:
                hit = (after[0] - before[0]) / (after[1] - before[1])
            cell = {**cell0, "mode": mode, "in_flight": flight, "repeat": rep, "engine_version": engine,
                    "flags": srv.flags, "load_seconds": load, "prefix_cache_hit_rate": hit, **facts}
            save(cell, summarise(cell, res, gs or [None] * len(res), wall, mon, mode == "production"), res)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
