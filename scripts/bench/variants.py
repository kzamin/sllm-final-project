"""Variant benchmark (Experiment 8): engine + flags + quantization + speculative decoding as config entries.

A job with ``variants:`` is run here instead of the engine loop in run.py. One variant is one server start per
model; its cells (production, greedy, sweep) are skipped when already in results/bench.jsonl, so a restart after a
preemption continues where it stopped. A failing variant is recorded in errors.jsonl and the next one runs.

Variant keys (all optional except name and engine):
    engine            vllm | sglang_docker | trtllm
    models            ["2b", "9b"]
    kind              "cuda_smoke": run a one-off CUDA check in the engine's image instead of serving
    quantization      vLLM --quantization value (label recorded as is); weight_bits for the record
    extra_args        extra server flags; extra_args_by_model {"2b": [...], "9b": [...]} replaces it per model
    llm_api_options  TensorRT-LLM settings passed as an options file (dict)
    method_fallbacks  other names for speculative_config["method"], tried in order if the server will not start
    requests_per_problem  override of the model's value (int or by model); keep requests at least 4x in flight
    greedy_repeats    greedy cells (the control runs 2 to measure run-to-run agreement)
    max_num_batched_tokens  int, 0 = engine default (default: 4096 whenever max_num_seqs is set, as in Exp 7)
    speculative_config dict passed to vLLM --speculative-config as JSON
    max_num_seqs, in_flight, mem_fraction   int/float, or {"2b": x, "9b": y}
    repeats           production repeats (different request seeds)
    modes             subset of [production, greedy, sweep]
    sweep             in-flight values for the fixed-length sweep
    deadline_s        per-cell wall limit (unfinished requests are dropped and counted)
    group             variants of one group are attempts: after one serves, the rest are skipped
    restore_stop      append the stop string when an engine trims it
"""
from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time
import traceback
from importlib import metadata
from pathlib import Path

from scripts.bench.client import run_requests
from scripts.bench.common import STOP, append_jsonl, grade, read_results, steady_tokens_per_s
from scripts.bench.gpu_monitor import GpuMonitor
from scripts.bench.servers import (SGLANG_IMAGE, TRTLLM_IMAGE, Server, docker_flags, ensure_gpu_free,
                                   gpu_used_mib, spec_delta, unsupported_flags)
from sllm.data import dumps_jsonl

GREEDY = {"temperature": 0.0, "max_tokens": 1024}
IMAGES = {"sglang_docker": SGLANG_IMAGE, "trtllm": TRTLLM_IMAGE}


def pick(variant: dict, key: str, mkey: str, default=None):
    """A variant value that is either one value or a dict by model key."""
    v = variant.get(key, default)
    return v.get(mkey, default) if isinstance(v, dict) else v


def tail(path: Path, n: int = 60) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except Exception:
        return ""


def engine_version(engine: str) -> str:
    if engine == "vllm":
        try:
            return "vllm " + metadata.version("vllm")
        except Exception:
            return "vllm"
    out = subprocess.run(["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", IMAGES[engine]],
                         capture_output=True, text=True).stdout.strip()
    return f"{IMAGES[engine]} {out}".strip()


def setup_image(engine: str) -> None:
    have = subprocess.run(["docker", "image", "inspect", IMAGES[engine]], capture_output=True).returncode == 0
    if have:
        return
    rc = subprocess.run(["bash", "scripts/bench/setup_engines.sh", {"sglang_docker": "sglang_docker", "trtllm": "trtllm"}[engine]]).returncode
    if rc != 0:
        raise RuntimeError(f"image setup for {engine} failed with exit {rc}")


def cuda_smoke(root: Path, storage, job_name: str) -> dict:
    """Does a fresh process in the TensorRT-LLM image get CUDA memory on an empty GPU? (Exp 7 said no.)"""
    used = ensure_gpu_free()
    code = ("import torch; x = torch.zeros(1, device='cuda'); s = torch.cuda.Stream(); "
            "print('free_total_bytes', torch.cuda.mem_get_info(), torch.__version__)")
    r = subprocess.run(["docker", "run", "--rm", "--gpus", "all", "--ipc=host", "--ulimit", "memlock=-1",
                        "--ulimit", "stack=67108864", TRTLLM_IMAGE, "python3", "-c", code],
                       capture_output=True, text=True, timeout=900)
    out = {"gpu_used_mib_before": used, "returncode": r.returncode, "stdout": r.stdout[-1500:],
           "stderr": r.stderr[-1500:], "when": time.strftime("%F %T")}
    root.mkdir(parents=True, exist_ok=True)
    path = root / "cuda_smoke.json"
    path.write_text(json.dumps(out, indent=2))
    storage.push(f"runs/{job_name}/cuda_smoke.json")
    return out


def run_variants(job: dict, job_name: str, storage, root: Path, bench: list[dict], warm: list[str],
                 pilot_prompts_fn, errors_path: Path, results_path: Path) -> None:
    from scripts.bench.run import PROD, SWEEP, summarise

    t_start = time.time()
    budget = float(job.get("budget_s", 1e9))
    prompts = pilot_prompts_fn(bench)
    golds = [b["answer"] for b in bench]
    group_ok: set[tuple[str, str]] = set()
    help_cache: dict[str, str] = {}

    def done(key: dict) -> bool:
        return any(all(r.get(k) == v for k, v in key.items()) for r in read_results(results_path))

    def err(variant: dict, mkey: str | None, msg: str, **extra) -> None:
        append_jsonl(errors_path, {"variant": variant["name"], "engine": variant.get("engine"), "model": mkey,
                                   "error": msg[:1500], "when": time.strftime("%F %T"), **extra})
        storage.push(f"runs/{job_name}/errors.jsonl")

    def push_logs(variant: dict, mkey: str, srv: Server | None) -> None:
        base = f"{variant['name']}_{mkey}"
        if srv is not None:
            (root / "server_logs").mkdir(parents=True, exist_ok=True)
            text = srv.metrics_text()
            if text:
                (root / "server_logs" / f"{base}_metrics.txt").write_text(text)
            info = srv.server_info()
            if info is not None:
                (root / "server_logs" / f"{base}_server_info.json").write_text(json.dumps(info, indent=2, default=str))
        for f in (root / "server_logs").glob(f"{base}*"):
            storage.push(f"runs/{job_name}/server_logs/{f.name}")

    for variant in job["variants"]:
        engine = variant["engine"]
        if variant.get("kind") == "cuda_smoke":
            try:
                setup_image(engine)
                cuda_smoke(root, storage, job_name)
            except Exception as exc:
                err(variant, None, repr(exc))
            continue
        for mkey in variant.get("models", list(job["models"])):
            mcfg = job["models"][mkey]
            model = mcfg["name"]
            key0 = {"variant": variant["name"], "model": mkey}
            if time.time() - t_start > budget:
                err(variant, mkey, f"skipped: job budget {budget:.0f}s used")
                continue
            if variant.get("group") and (variant["group"], mkey) in group_ok:
                continue
            n_prod = int(pick(variant, "requests_per_problem", mkey, mcfg["requests_per_problem"]))
            prod_prompts = [p for p in prompts for _ in range(n_prod)]
            prod_golds = [g for g in golds for _ in range(n_prod)]
            flight = int(pick(variant, "in_flight", mkey, mcfg["in_flight"]))
            reps = int(variant.get("repeats", 1))
            modes = variant.get("modes", ["production", "greedy"])
            plan = []
            if "production" in modes:
                plan += [("production", flight, r) for r in range(reps)]
            if "greedy" in modes:
                plan += [("greedy", flight, r) for r in range(int(variant.get("greedy_repeats", 1)))]
            if "sweep" in modes:
                plan += [("sweep", int(f), 0) for f in variant.get("sweep", mcfg.get("sweep", [1, 4, 16]))]
            plan = [(m, f, r) for (m, f, r) in plan if not done({**key0, "engine": engine, "mode": m, "in_flight": f, "repeat": r})]
            if not plan:
                if variant.get("group") and done({**key0, "engine": engine, "mode": "production"}):
                    group_ok.add((variant["group"], mkey))
                continue

            extra_args = pick(variant, "extra_args_by_model", mkey, None)
            if extra_args is None:
                extra_args = variant.get("extra_args", [])
            srv = None
            try:
                if engine in IMAGES:
                    setup_image(engine)
                if engine == "sglang_docker":
                    if "sglang" not in help_cache:
                        help_cache["sglang"] = docker_flags(SGLANG_IMAGE, ["python3", "-m", "sglang.launch_server"])
                    bad = unsupported_flags(help_cache["sglang"], list(extra_args))
                    if bad:
                        err(variant, mkey, f"skipped: this SGLang image does not list flags {bad}", skipped=True)
                        continue
                used_before = ensure_gpu_free()
                spec = dict(variant["speculative_config"]) if variant.get("speculative_config") else None
                methods = [spec["method"], *variant.get("method_fallbacks", [])] if spec else [None]
                last_exc = None
                for method in methods:
                    if spec:
                        spec["method"] = method
                    srv = Server(engine, model, root / "server_logs" / f"{variant['name']}_{mkey}.log",
                                 max_num_seqs=pick(variant, "max_num_seqs", mkey, mcfg.get("max_num_seqs")) if engine == "vllm" else None,
                                 mem_fraction=float(pick(variant, "mem_fraction", mkey, 0.92)),
                                 setup_timeout=int(variant.get("setup_timeout_s", 1800)),
                                 extra_args=list(extra_args), speculative_config=spec,
                                 quantization=variant.get("quantization"),
                                 max_num_batched_tokens=variant.get("max_num_batched_tokens"),
                                 llm_api_options=variant.get("llm_api_options"))
                    srv.stop()
                    try:
                        load = srv.start()
                        last_exc = None
                        break
                    except Exception as exc:  # next method name, if any
                        last_exc = exc
                        err(variant, mkey, f"start failed with method={method}: {exc!r}", log_tail=tail(srv.log_path))
                        srv.stop()
                if last_exc is not None:
                    raise last_exc
                facts = srv.log_facts()
                restore = STOP[0] if variant.get("restore_stop") else None
                asyncio.run(run_requests(srv.base_url, model, warm, 8, PROD, srv.extra_body(False)))
                for mode, fl, rep in plan:
                    params = {"production": PROD, "greedy": GREEDY, "sweep": SWEEP}[mode]
                    if mode == "sweep":  # requests at least 4x in flight, so the middle of the cell is steady
                        n_req = max(8, 4 * fl)
                        ps, gs = [prompts[i % len(prompts)] for i in range(n_req)], None
                    elif mode == "greedy":
                        ps, gs = prompts, golds
                    else:
                        ps, gs = prod_prompts, prod_golds
                    spec0, pre0 = srv.spec_counters(), srv.prefix_counters()
                    with GpuMonitor() as mon:
                        res, wall = asyncio.run(run_requests(
                            srv.base_url, model, ps, fl, params, srv.extra_body(mode == "sweep"),
                            seed_offset=100000 * rep, restore_stop=restore,
                            deadline_s=variant.get("deadline_s", job.get("deadline_s"))))
                    spec1, pre1 = srv.spec_counters(), srv.prefix_counters()
                    hit = None
                    if pre0 and pre1 and pre1[1] > pre0[1]:
                        hit = (pre1[0] - pre0[0]) / (pre1[1] - pre0[1])
                    cell = {**key0, "engine": engine, "model_name": model, "gpu": "NVIDIA L4", "mode": mode,
                            "in_flight": fl, "repeat": rep, "engine_version": engine_version(engine),
                            "flags": srv.flags, "load_seconds": load, "prefix_cache_hit_rate": hit,
                            "gpu_used_mib_before": used_before, **facts}
                    row = summarise(cell, res, gs or [None] * len(res), wall, mon, mode != "sweep")
                    row.update(spec_delta(spec0, spec1))
                    row["steady_output_tokens_per_s"] = steady_tokens_per_s(res, wall)
                    if any(r.get("text_raw") is not None for r in res) and gs is not None:  # restored stop strings
                        raw = sum(grade(r.get("text_raw", r["text"]), g) for r, g in zip(res, gs) if r.get("ok") and g is not None)
                        okn = sum(1 for r in res if r.get("ok"))
                        row["accuracy_raw"] = 100 * raw / okn if okn else None
                    row["quantization"] = variant.get("quantization")
                    row["weight_bits"] = variant.get("weight_bits")
                    row["spec_method"] = (srv.speculative_config or {}).get("method")
                    row["stop_str_restored"] = sum(bool(r.get("stop_str_restored")) for r in res)
                    row["partial"] = row["failed_requests"] > 0
                    append_jsonl(results_path, row)
                    name = f"{variant['name']}_{mkey}_{mode}_{fl}_{rep}"
                    path = root / "requests" / f"{name}.jsonl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(dumps_jsonl(res), encoding="utf-8")
                    for rel in ("results/bench.jsonl", f"requests/{name}.jsonl"):
                        storage.push(f"runs/{job_name}/{rel}")
                    if mode == "production" and row["failed_requests"] < row["n_requests"]:
                        if variant.get("group"):
                            group_ok.add((variant["group"], mkey))
                push_logs(variant, mkey, srv)
            except Exception as exc:
                traceback.print_exc()
                log = root / "server_logs" / f"{variant['name']}_{mkey}.log"
                err(variant, mkey, repr(exc), log_tail=tail(log))
                try:
                    push_logs(variant, mkey, None)
                except Exception:
                    pass
            finally:
                if srv is not None:
                    srv.stop()
