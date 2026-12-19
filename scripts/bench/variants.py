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
    format            label of the number format in result rows (default: the variant name)
    dtype             vLLM --dtype (default bfloat16); "float16" for the FP16 variant (Experiment 10)
    model_path        {"2b": "runs/<job>/model", ...}: serve this checkpoint from the bucket instead of the Hugging
                      Face name (INT4, Experiment 10). Its sha256 is recorded in every row.
    max_num_seqs_try  descending list of --max-num-seqs values (int list or by model): the first that starts the server
                      is used. "levels" above the value that started are not run (they do not fit).
    levels            in-flight levels for the "prod_sweep" mode (default 16..512). prod_sweep sweeps the production
                      workload (max(256, 4 x level) requests, level_cap_s per level), stops climbing and picks the best
                      level by rule (see sweep_next / select_level); production and greedy then run at that level on
                      the same server.
    restore_stop      append the stop string when an engine trims it
"""
from __future__ import annotations

import asyncio
import hashlib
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
SWEEP_LEVELS = [16, 32, 64, 128, 256, 512]
MIN_GAIN = 0.05  # Experiment 10 rules: a level helps if it adds 5%; within 5% of the best counts as tied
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
    if engine == "transformers":
        try:
            return "transformers " + metadata.version("transformers")
        except Exception:
            return "transformers"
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


def sweep_next(levels: list[int], rows: list[dict], min_gain: float = MIN_GAIN) -> tuple[int | None, str]:
    """The next level to run in a production sweep, or None with the reason the climb ended.

    Stops once two consecutive levels each gain less than ``min_gain`` over the level before, or at a level with
    failed requests or a dead server. ``rows`` are the finished prod_sweep rows of one (model, format).
    """
    by = {r["in_flight"]: r for r in rows}
    prev, small = None, 0
    for lv in levels:
        r = by.get(lv)
        if r is None:
            return lv, ""
        if r.get("sweep_failed") or r.get("hard_failed_requests"):
            return None, f"failed at {lv}"
        v = r.get("steady_output_tokens_per_s") or 0.0
        if prev is not None:
            gain = v / prev - 1 if prev > 0 else 1.0
            small = small + 1 if gain < min_gain else 0
            if small >= 2:
                return None, f"two consecutive levels gained under {min_gain:.0%} (at {lv})"
        prev = v
    return None, "all levels run"


def select_level(rows: list[dict], tol: float = MIN_GAIN) -> int | None:
    """Lowest level whose steady tokens/s is within ``tol`` of the highest seen, among levels with no failures."""
    ok = [r for r in rows if not r.get("sweep_failed") and not r.get("hard_failed_requests")
          and r.get("steady_output_tokens_per_s")]
    if not ok:
        return None
    top = max(r["steady_output_tokens_per_s"] for r in ok)
    return min(r["in_flight"] for r in ok if r["steady_output_tokens_per_s"] >= (1 - tol) * top)


def ensure_model_dir(storage, rel: str) -> Path:
    """Local copy of a checkpoint folder in the bucket; a half-finished pull is redone (marker file)."""
    path = storage.local_path(rel)
    marker = path / ".pull_complete"
    if not marker.exists():
        storage.pull(rel)
        marker.write_text("ok\n")
    return path


def hash_checkpoint(path: Path) -> str:
    """sha256 over the file names and contents of a checkpoint folder (weights, config, recipe)."""
    h = hashlib.sha256()
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file() and not p.name.startswith(".")):
        h.update(str(f.relative_to(path)).encode())
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 24), b""):
                h.update(block)
    return h.hexdigest()


def hard_failures(results: list[dict]) -> tuple[int, int]:
    """(failed requests that are not cap cut-offs, requests dropped at the wall-clock cap)."""
    bad = [r for r in results if not r.get("ok")]
    dropped = sum(r.get("error") == "deadline" for r in bad)
    return len(bad) - dropped, dropped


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
            prob_lim = pick(variant, "problem_limit", mkey, None)
            use_prompts = prompts[: int(prob_lim)] if prob_lim is not None else prompts
            use_golds = golds[: int(prob_lim)] if prob_lim is not None else golds
            n_prod = int(pick(variant, "requests_per_problem", mkey, mcfg["requests_per_problem"]))
            n_samp = int(pick(variant, "samples_per_request", mkey, 1))
            enable_pc = bool(pick(variant, "enable_prefix_caching", mkey, True))
            prod_prompts = [p for p in use_prompts for _ in range(n_prod)]
            prod_golds = [g for g in use_golds for _ in range(n_prod)]
            raw_flight = pick(variant, "in_flight_levels", mkey, None)
            if raw_flight is None:
                raw_flight = pick(variant, "in_flight", mkey, mcfg["in_flight"])
            prod_flights = [int(x) for x in raw_flight] if isinstance(raw_flight, (list, tuple)) else [int(raw_flight)]
            flight = prod_flights[0]
            reps = int(variant.get("repeats", 1))
            modes = variant.get("modes", ["production", "greedy"])
            levels = [int(x) for x in pick(variant, "levels", mkey, SWEEP_LEVELS)]
            prod_sweep = "prod_sweep" in modes
            used_mns: list[int | None] = [None]  # max-num-seqs the server actually started with

            def sweep_rows() -> list[dict]:
                return [r for r in read_results(results_path)
                        if r.get("variant") == variant["name"] and r.get("model") == mkey
                        and r.get("engine") == engine and r.get("mode") == "prod_sweep"]

            def make_plan() -> list[tuple[str, int, int]]:
                """Cells still to run. With prod_sweep, production and greedy wait for the chosen level."""
                fls = prod_flights
                plan = []
                if prod_sweep:
                    if used_mns[0] is None:  # after a restart, the value an earlier server start settled on
                        prev = [r.get("max_num_seqs") for r in sweep_rows() if r.get("max_num_seqs")]
                        used_mns[0] = prev[-1] if prev else None
                    lv = [x for x in levels if used_mns[0] is None or x <= used_mns[0]]
                    nxt, _why = sweep_next(lv, sweep_rows())
                    if nxt is not None:
                        plan.append(("prod_sweep", nxt, 0))
                        return plan
                    chosen = select_level(sweep_rows())
                    if chosen is None:
                        return []
                    fls = [chosen]
                if "production" in modes:
                    plan += [("production", fl, r) for fl in fls for r in range(reps)]
                if "greedy" in modes:
                    plan += [("greedy", fls[0], r) for r in range(int(variant.get("greedy_repeats", 1)))]
                if "sweep" in modes:
                    plan += [("sweep", int(f), 0) for f in variant.get("sweep", mcfg.get("sweep", [1, 4, 16]))]
                return [(m, f, r) for (m, f, r) in plan
                        if not done({**key0, "engine": engine, "mode": m, "in_flight": f, "repeat": r})]

            plan = make_plan()
            if not plan:
                if variant.get("group") and done({**key0, "engine": engine, "mode": "production"}):
                    group_ok.add((variant["group"], mkey))
                continue

            if engine == "transformers":
                # In-process HF Transformers baseline; always run inside its own job process so GPU memory is
                # cleanly reclaimed by the OS before any other engine starts (Exp 8 lesson).
                from scripts.bench.hf_generate import generate_all

                for mode, bs, rep in plan:
                    if time.time() - t_start > budget:
                        err(variant, mkey, f"skipped bs={bs}: job budget {budget:.0f}s used")
                        break
                    deadline = variant.get("deadline_s", job.get("deadline_s"))
                    try:
                        used_before = ensure_gpu_free()
                        with GpuMonitor() as mon:
                            res, wall, info = generate_all(
                                model, prod_prompts, bs, {**PROD, "top_k": 3}, STOP,
                                ignore_eos=(mode == "sweep"), deadline_s=deadline,
                            )
                        cell = {**key0, "engine": engine, "model_name": model, "gpu": "NVIDIA L4", "mode": mode,
                                "in_flight": bs, "repeat": rep, "engine_version": engine_version(engine),
                                "flags": {"batch": bs, "dtype": variant.get("dtype", "bfloat16")},
                                "load_seconds": info["load_seconds"], "prefix_cache_hit_rate": None,
                                "enable_prefix_caching": False, "samples_per_request": 1,
                                "gpu_used_mib_before": used_before, "gpu_used_mib_after_load": None,
                                "dtype": variant.get("dtype", "bfloat16"), "model_path": None,
                                "max_num_seqs": bs, "max_num_batched_tokens": None, "max_num_seqs_tried": [bs],
                                "checkpoint_sha256": None, "draft_model": None}
                        row = summarise(cell, res, prod_golds, wall, mon, mode != "sweep")
                        row["peak_gpu_gb"] = info.get("peak_gpu_gb") or row.get("peak_gpu_gb")
                        row["steady_output_tokens_per_s"] = steady_tokens_per_s(res, wall)
                        row["hard_failed_requests"], row["deadline_dropped"] = hard_failures(res)
                        row["preemptions"] = 0.0
                        row["format"] = variant.get("format", variant["name"])
                        row["partial"] = bool(info.get("partial") or row["failed_requests"] > 0)
                        append_jsonl(results_path, row)
                        name = f"{variant['name']}_{mkey}_{mode}_{bs}_{rep}"
                        path = root / "requests" / f"{name}.jsonl"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(dumps_jsonl(res), encoding="utf-8")
                        for rel in ("results/bench.jsonl", f"requests/{name}.jsonl"):
                            storage.push(f"runs/{job_name}/{rel}")
                    except Exception as exc:
                        traceback.print_exc()
                        err(variant, mkey, f"transformers bs={bs} failed: {exc!r}")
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
                # Experiment 10: a quantized checkpoint from the bucket replaces the Hugging Face name
                bucket_path = pick(variant, "model_path", mkey, None)
                served, ckpt_hash = model, None
                if bucket_path:
                    served = str(ensure_model_dir(storage, bucket_path))
                    ckpt_hash = hash_checkpoint(Path(served))
                used_before = ensure_gpu_free()
                spec = dict(variant["speculative_config"]) if variant.get("speculative_config") else None
                draft_model_orig = spec.get("model") if spec else None
                if spec and isinstance(draft_model_orig, str) and draft_model_orig.startswith("runs/"):
                    spec["model"] = str(ensure_model_dir(storage, draft_model_orig))
                methods = [spec.get("method"), *variant.get("method_fallbacks", [])] if spec else [None]
                last_exc = None
                tries = pick(variant, "max_num_seqs_try", mkey, None)
                cands = [int(x) for x in tries] if tries else [pick(variant, "max_num_seqs", mkey, mcfg.get("max_num_seqs"))]
                max_seq_len = int(pick(variant, "max_seq_len", mkey, 4096))
                standalone_draft = bool(pick(variant, "standalone_draft", mkey, False))
                for method in methods:
                    if spec is not None:
                        spec_try = dict(spec)
                        if method is None:
                            spec_try.pop("method", None)
                        else:
                            spec_try["method"] = method
                    else:
                        spec_try = None
                    for mns in cands:
                        profile_dir = None
                        if variant.get("profile"):
                            profile_dir = root / "profiles" / f"{variant['name']}_{mkey}"
                        srv = Server(engine, served, root / "server_logs" / f"{variant['name']}_{mkey}.log",
                                     max_num_seqs=mns if engine == "vllm" else None,
                                     mem_fraction=float(pick(variant, "mem_fraction", mkey, 0.92)),
                                     setup_timeout=int(variant.get("setup_timeout_s", 1800)),
                                     extra_args=list(extra_args), speculative_config=spec_try,
                                     quantization=variant.get("quantization"),
                                     max_num_batched_tokens=pick(variant, "max_num_batched_tokens", mkey, None),
                                     llm_api_options=variant.get("llm_api_options"),
                                     dtype=variant.get("dtype", "bfloat16"),
                                     enable_prefix_caching=enable_pc,
                                     max_seq_len=max_seq_len,
                                     standalone_draft=standalone_draft,
                                     profile_dir=profile_dir,
                                     extra_env=variant.get("extra_env"))
                        srv.stop()
                        try:
                            load = srv.start()
                            last_exc = None
                            used_mns[0] = mns
                            break
                        except Exception as exc:  # next max-num-seqs or method name, if any
                            last_exc = exc
                            err(variant, mkey, f"start failed with method={method} max_num_seqs={mns}: {exc!r}", log_tail=tail(srv.log_path))
                            srv.stop()
                            if len(cands) > 1:  # keep the log of each failed attempt
                                try:
                                    srv.log_path.replace(srv.log_path.with_name(f"{srv.log_path.stem}_mns{mns}_failed.log"))
                                except Exception:
                                    pass
                    if last_exc is None:
                        break
                if last_exc is not None:
                    raise last_exc
                facts = srv.log_facts()
                after_load_mib = gpu_used_mib()
                restore = STOP[0] if variant.get("restore_stop") else None
                asyncio.run(run_requests(srv.base_url, served, warm, 8, PROD, srv.extra_body(False)))

                def run_cell(mode: str, fl: int, rep: int) -> dict:
                    params = {"production": PROD, "greedy": GREEDY, "sweep": SWEEP, "prod_sweep": PROD}[mode]
                    deadline = variant.get("deadline_s", job.get("deadline_s"))
                    if mode == "sweep":  # requests at least 4x in flight, so the middle of the cell is steady
                        n_req = max(8, 4 * fl)
                        ps, gs = [prompts[i % len(prompts)] for i in range(n_req)], None
                    elif mode == "prod_sweep":  # production workload, max(256, 4 x level) requests, capped wall time
                        n_req = max(256, 4 * fl)
                        ps, gs = [prompts[i % len(prompts)] for i in range(n_req)], [golds[i % len(golds)] for i in range(n_req)]
                        deadline = variant.get("level_cap_s", 480)
                    elif mode == "greedy":
                        ps, gs = prompts, golds
                    else:
                        ps, gs = prod_prompts, prod_golds
                    spec0, pre0, hit0 = srv.spec_counters(), srv.prefix_counters(), srv.counter("num_preemptions")
                    cell_n_samp = n_samp if mode == "production" else 1
                    with GpuMonitor() as mon:
                        res, wall = asyncio.run(run_requests(
                            srv.base_url, served, ps, fl, params, srv.extra_body(mode == "sweep"),
                            seed_offset=100000 * rep, restore_stop=restore, deadline_s=deadline,
                            n_samples=cell_n_samp, seeded=bool(variant.get("seeded", True))))
                    spec1, pre1, hit1 = srv.spec_counters(), srv.prefix_counters(), srv.counter("num_preemptions")
                    hit = None
                    if pre0 and pre1 and pre1[1] > pre0[1]:
                        hit = (pre1[0] - pre0[0]) / (pre1[1] - pre0[1])
                    cell = {**key0, "engine": engine, "model_name": model, "gpu": "NVIDIA L4", "mode": mode,
                            "in_flight": fl, "repeat": rep, "engine_version": engine_version(engine),
                            "flags": srv.flags, "load_seconds": load, "prefix_cache_hit_rate": hit,
                            "enable_prefix_caching": enable_pc, "samples_per_request": cell_n_samp,
                            "gpu_used_mib_before": used_before, "gpu_used_mib_after_load": after_load_mib,
                            "dtype": variant.get("dtype", "bfloat16"), "model_path": bucket_path,
                            "max_num_seqs": used_mns[0], "max_num_batched_tokens": pick(variant, "max_num_batched_tokens", mkey, None),
                            "max_num_seqs_tried": cands, "max_seq_len": max_seq_len,
                            "checkpoint_sha256": ckpt_hash, "draft_model": draft_model_orig,
                            "standalone_draft": standalone_draft, **facts}
                    row = summarise(cell, res, gs or [None] * len(res), wall, mon, mode != "sweep")
                    row.update(spec_delta(spec0, spec1))
                    row["steady_output_tokens_per_s"] = steady_tokens_per_s(res, wall)
                    row["seeded"] = bool(variant.get("seeded", True))
                    row["hard_failed_requests"], row["deadline_dropped"] = hard_failures(res)
                    row["preemptions"] = (hit1 - hit0) if hit0 is not None and hit1 is not None else None
                    if mode == "prod_sweep":
                        row["sweep_failed"] = bool(row["hard_failed_requests"]) and not srv.alive()
                    if any(r.get("text_raw") is not None for r in res) and gs is not None:  # restored stop strings
                        raw = sum(grade(r.get("text_raw", r["text"]), g) for r, g in zip(res, gs) if r.get("ok") and g is not None)
                        okn = sum(1 for r in res if r.get("ok"))
                        row["accuracy_raw"] = 100 * raw / okn if okn else None
                    row["quantization"] = variant.get("quantization")
                    row["format"] = variant.get("format", variant["name"])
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
                    return row

                while plan:
                    for mode, fl, rep in plan:
                        row = run_cell(mode, fl, rep)
                        if mode == "production" and row["failed_requests"] < row["n_requests"]:
                            if variant.get("group"):
                                group_ok.add((variant["group"], mkey))
                    if not prod_sweep:
                        break
                    plan = make_plan()  # after the last sweep level: production and greedy at the chosen level
                if engine == "sglang_docker" or variant.get("profile"):
                    try:
                        from scripts.bench.profile_trace import cuda_graph_notes, run_profile_burst, run_steady_profile
                        log_text = srv.log_path.read_text(errors="replace") if srv.log_path.exists() else ""
                        summary = {"cuda_graph": cuda_graph_notes(log_text)}
                        if variant.get("profile") and srv.alive():
                            levels = [int(x) for x in variant.get("profile_at") or [max(prod_flights)]]
                            if variant.get("profile_mode") == "steady":
                                summary.update(run_steady_profile(srv, use_prompts or prompts, levels, profile_dir,
                                                                  warm_s=float(variant.get("profile_warm_s", 20)),
                                                                  temperature=variant.get("profile_temperature"),
                                                                  seeded=bool(variant.get("profile_seeded", variant.get("seeded", True)))))
                                if variant.get("profile_prefill", True) and srv.alive():
                                    from scripts.bench.profile_trace import run_prefill_profile
                                    summary["bursts"].append(run_prefill_profile(srv, use_prompts or prompts, profile_dir,
                                                                                              seeded=bool(variant.get("profile_seeded", variant.get("seeded", True)))))
                                for burst in summary.get("bursts", []):  # keep the raw traces next to the summary
                                    for rel_trace in burst.get("trace_files", []):
                                        fp = profile_dir / rel_trace
                                        if fp.is_file() and fp.stat().st_size < 400_000_000:
                                            try:
                                                storage.push(f"runs/{job_name}/profiles/{profile_dir.name}/{rel_trace}")
                                            except Exception:
                                                traceback.print_exc()
                            else:
                                summary.update(run_profile_burst(srv, use_prompts or prompts, levels, profile_dir))
                            summary["cuda_graph"] = cuda_graph_notes(
                                srv.log_path.read_text(errors="replace") if srv.log_path.exists() else log_text
                            )
                        outp = root / "profiles" / f"{variant['name']}_{mkey}.json"
                        outp.parent.mkdir(parents=True, exist_ok=True)
                        outp.write_text(json.dumps(summary, indent=2))
                        storage.push(f"runs/{job_name}/profiles/{outp.name}")
                    except Exception as exc:
                        traceback.print_exc()
                        err(variant, mkey, f"profile failed: {exc!r}")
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
