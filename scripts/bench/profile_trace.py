"""Short torch-profiler bursts and CUDA-graph notes for the vLLM vs SGLang comparison.

Throughput cells stay unprofiled. After they finish, one short decode burst per in-flight
level is wrapped in the engine's /start_profile and /stop_profile endpoints. Traces stay
on the VM; the summary (top GPU kernels and the server's CUDA-graph log lines) is what
gets uploaded.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import re
import time
from pathlib import Path

KERNEL_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}


def _events(path: Path) -> list[dict]:
    raw = path.read_bytes()
    if path.name.endswith(".gz") or raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    data = json.loads(raw)
    if isinstance(data, dict):
        return list(data.get("traceEvents") or [])
    if isinstance(data, list):
        return data
    return []


def summarize_trace(path: Path, top_n: int = 12) -> dict:
    """Top GPU kernels by total time in a chrome trace. Durations are microseconds."""
    size = path.stat().st_size
    if size > 400_000_000:
        return {"file": path.name, "bytes": size, "skipped": "too_large"}
    if path.suffix not in {".json", ".gz"} and not path.name.endswith(".json.gz"):
        return {"file": path.name, "bytes": size, "skipped": "not_a_chrome_trace"}
    try:
        events = _events(path)
    except Exception as exc:
        return {"file": path.name, "bytes": size, "skipped": f"unreadable: {exc!r}"[:200]}
    totals: dict[str, list] = {}
    kernel_us = 0.0
    n_kernel = 0
    for event in events:
        if not isinstance(event, dict) or event.get("ph") != "X":
            continue
        dur = event.get("dur")
        if not isinstance(dur, (int, float)):
            continue
        cat = str(event.get("cat") or "").lower()
        if cat not in KERNEL_CATS and "kernel" not in cat:
            continue
        name = str(event.get("name") or "?")
        rec = totals.setdefault(name, [0, 0.0])
        rec[0] += 1
        rec[1] += float(dur)
        kernel_us += float(dur)
        n_kernel += 1
    ranked = sorted(totals.items(), key=lambda item: item[1][1], reverse=True)[:top_n]
    top = [
        {
            "name": name,
            "calls": calls,
            "us": round(us, 1),
            "share": round(us / kernel_us, 4) if kernel_us else None,
        }
        for name, (calls, us) in ranked
    ]
    return {
        "file": path.name,
        "bytes": size,
        "n_events": len(events),
        "n_kernels": n_kernel,
        "kernel_time_us": round(kernel_us, 1),
        "top_kernels": top,
    }


def cuda_graph_notes(text: str) -> dict:
    """Lines that mention CUDA graphs, and the largest batch size they name."""
    lines = []
    for line in text.splitlines():
        low = line.lower()
        if "cuda graph" in low or "cudagraph" in low:
            lines.append(line.strip()[:300])
    batches: list[int] = []
    for line in lines:
        for group in re.findall(r"\[[0-9,\s]+\]", line):
            batches.extend(int(x) for x in re.findall(r"\d+", group))
        match = re.search(r"max[_\s-]*bs[^0-9]{0,12}(\d+)", line, re.I)
        if match:
            batches.append(int(match.group(1)))
    return {
        "lines": lines[:40],
        "batches": sorted(set(batches)),
        "max_batch": max(batches) if batches else None,
    }


def _trace_files(directory: Path) -> dict[str, int]:
    if not directory.exists():
        return {}
    return {str(p): p.stat().st_size for p in directory.rglob("*") if p.is_file()}


def _wait_traces(directory: Path, before: dict[str, int], wait_s: int = 120) -> list[Path]:
    deadline = time.time() + wait_s
    found: list[Path] = []
    while time.time() < deadline:
        current = _trace_files(directory)
        found = [Path(p) for p, size in current.items() if size > before.get(p, -1) and size > 0]
        if found:
            time.sleep(3)
            return [Path(p) for p, size in _trace_files(directory).items() if size > before.get(p, -1) and size > 0]
        time.sleep(2)
    return found


def _start_profile(server, steps: int) -> dict:
    if server.engine in ("sglang", "sglang_docker"):
        attempts = [
            {"output_dir": "/profiles", "num_steps": steps, "activities": ["CPU", "GPU"]},
            {"num_steps": steps},
        ]
    else:
        attempts = [{}, None]
    tried = []
    for payload in attempts:
        status, body = server.post_json("/start_profile", payload, timeout=120)
        tried.append({"status": status, "body": body[:240]})
        if 200 <= status < 300:
            return {"ok": True, "tried": tried}
    return {"ok": False, "tried": tried}


def run_profile_burst(server, prompts: list[str], levels: list[int], trace_dir: Path) -> dict:
    """One short ignore-EOS decode at each level, inside the engine profiler."""
    from scripts.bench.client import run_requests

    trace_dir.mkdir(parents=True, exist_ok=True)
    bursts = []
    for level in levels:
        before = _trace_files(trace_dir)
        started = _start_profile(server, steps=6)
        n = max(level, 1)
        ps = [prompts[i % len(prompts)] for i in range(n)] if prompts else ["1+1="] * n
        t0 = time.perf_counter()
        results, wall = asyncio.run(run_requests(
            server.base_url, server.model, ps, level,
            {"temperature": 0.0, "max_tokens": 32},
            server.extra_body(True), deadline_s=45,
        ))
        status, body = server.post_json("/stop_profile", {}, timeout=180)
        out_tok = sum(r.get("output_tokens") or 0 for r in results if r.get("ok"))
        traces = _wait_traces(trace_dir, before) if started["ok"] else []
        bursts.append({
            "in_flight": level,
            "start": started,
            "stop_status": status,
            "stop_body": body[:240],
            "wall_seconds": round(wall, 3),
            "output_tokens": out_tok,
            "output_tokens_per_s": round(out_tok / wall, 1) if wall else None,
            "ok_requests": sum(1 for r in results if r.get("ok")),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "traces": [summarize_trace(p) for p in traces],
        })
    return {"engine": server.engine, "bursts": bursts}


# ---------------------------------------------------------------------------------------------
# Experiment 16: steady-state decode / prefill profile and GPU-busy analysis.
# ---------------------------------------------------------------------------------------------

PROD_PARAMS = {"temperature": 0.7}  # same sampling as the production cells (top_k 3 comes from extra_body)

CATEGORIES = [
    # Order matters: first match wins. Names are lower-cased CUDA kernel names.
    ("linear_attn_gdn", ("gated_delta", "gdn", "chunk_", "recurrent", "causal_conv", "conv1d", "mamba", "ssm", "l2norm")),
    ("attention", ("flash", "fmha", "flashinfer", "attention", "attn", "paged", "page_attn", "decode_attention", "unified_attn")),
    ("sampling", ("sampl", "topk", "top_k", "argmax", "softmax", "multinomial", "sort", "cub::", "radix", "penalt")),
    ("gemm", ("gemm", "cutlass", "cublas", "nvjet", "xmma", "ampere_", "sm80_", "sm89_", "splitk", "matmul", "mm_kernel", "gemv")),
    ("norm_act_rope", ("rms", "layernorm", "layer_norm", "silu", "gelu", "swiglu", "act_and_mul", "rotary", "rope")),
    ("memcpy_memset", ("memcpy", "memset")),
    ("elementwise_other", ("elementwise", "vectorized", "index", "gather", "scatter", "copy", "fill", "cat", "reduce", "add", "mul")),
]


def kernel_category(name: str) -> str:
    low = name.lower()
    for cat, keys in CATEGORIES:
        if any(k in low for k in keys):
            return cat
    return "other"


def _union_busy(intervals: list[tuple[float, float]]) -> tuple[float, list[float]]:
    """Total covered time and the gaps between merged intervals (microseconds)."""
    if not intervals:
        return 0.0, []
    intervals = sorted(intervals)
    busy = 0.0
    gaps: list[float] = []
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
    busy += cur_e - cur_s
    return busy, gaps


def _segments(kernels: list[tuple], split_us: float = 100_000.0) -> list[list[tuple]]:
    """Split kernel events (name, ts, dur, is_memcpy) wherever the GPU is silent for more than ``split_us``.

    A trace can hold a stall, a cold start or profiler flush next to the steady steps; the largest
    late segment is the one analysed.
    """
    kernels = sorted(kernels, key=lambda k: k[1])
    segs: list[list[tuple]] = []
    cur: list[tuple] = []
    end = None
    for k in kernels:
        if cur and k[1] - end > split_us:
            segs.append(cur)
            cur = []
            end = None
        cur.append(k)
        end = k[1] + k[2] if end is None else max(end, k[1] + k[2])
    if cur:
        segs.append(cur)
    return segs


def analyze_trace(path: Path, top_n: int = 15, min_kernels: int = 300) -> dict:
    """GPU busy fraction, idle-gap sizes, kernel categories and CPU launch cost for one torch chrome trace.

    The metrics are for one segment: the last stretch (split at 100 ms of GPU silence) with at least
    ``min_kernels`` kernels, or the largest if none qualifies. All segments are listed in ``segments``.
    """
    size = path.stat().st_size
    if size > 600_000_000:
        return {"file": path.name, "bytes": size, "skipped": "too_large"}
    try:
        events = _events(path)
    except Exception as exc:
        return {"file": path.name, "bytes": size, "skipped": f"unreadable: {exc!r}"[:200]}
    kern: list[tuple] = []
    runtime: list[tuple] = []
    annots: list[tuple] = []
    for ev in events:
        if not isinstance(ev, dict) or ev.get("ph") != "X":
            continue
        dur, ts = ev.get("dur"), ev.get("ts")
        if not isinstance(dur, (int, float)) or not isinstance(ts, (int, float)):
            continue
        cat = str(ev.get("cat") or "").lower()
        name = str(ev.get("name") or "?")
        if cat == "kernel" or cat in ("gpu_memcpy", "gpu_memset"):
            kern.append((name, float(ts), float(dur), cat != "kernel"))
        elif cat in ("cuda_runtime", "cuda_driver"):
            runtime.append((name, float(ts), float(dur)))
        elif cat in ("user_annotation", "gpu_user_annotation"):
            annots.append((name, float(ts), float(dur)))
    if not kern:
        return {"file": path.name, "bytes": size, "n_events": len(events), "skipped": "no_gpu_events"}
    segs = _segments(kern)
    first_ts = min(k[1] for k in kern)
    seg_info = [{"start_ms": round((min(k[1] for k in s) - first_ts) / 1000, 1),
                 "n_kernels": len(s),
                 "span_ms": round((max(k[1] + k[2] for k in s) - min(k[1] for k in s)) / 1000, 2)} for s in segs]
    big = [i for i, s in enumerate(segs) if len(s) >= min_kernels]
    pick = big[-1] if big else max(range(len(segs)), key=lambda i: len(segs[i]))
    seg = segs[pick]
    lo = min(k[1] for k in seg)
    hi = max(k[1] + k[2] for k in seg)
    window = hi - lo
    busy, gaps = _union_busy([(k[1], k[1] + k[2]) for k in seg])
    gaps.sort()
    kernel_us = sum(k[2] for k in seg)
    kernels: dict[str, list] = {}
    cats: dict[str, list] = {}
    small = 0
    for name, _, dur, is_copy in seg:
        rec = kernels.setdefault(name, [0, 0.0])
        rec[0] += 1
        rec[1] += dur
        c = cats.setdefault("memcpy_memset" if is_copy else kernel_category(name), [0, 0.0])
        c[0] += 1
        c[1] += dur
        if dur < 10:
            small += 1
    rt: dict[str, list] = {}
    for name, ts, dur in runtime:
        if lo - 2000 <= ts <= hi:
            rec = rt.setdefault(name, [0, 0.0])
            rec[0] += 1
            rec[1] += dur
    an: dict[str, list] = {}
    for name, ts, dur in annots:
        if lo - 2000 <= ts <= hi:
            rec = an.setdefault(re.sub(r"\d+", "N", name)[:80], [0, 0.0])
            rec[0] += 1
            rec[1] += dur

    def pct(q: float) -> float:
        return round(gaps[min(len(gaps) - 1, int(q * len(gaps)))], 1) if gaps else 0.0

    buckets = {"lt20us": 0.0, "20_100us": 0.0, "100us_1ms": 0.0, "gt1ms": 0.0}
    for g in gaps:
        key = "lt20us" if g < 20 else "20_100us" if g < 100 else "100us_1ms" if g < 1000 else "gt1ms"
        buckets[key] += g
    graph_launches = sum(v[0] for k, v in rt.items() if "graphlaunch" in k.lower())
    n_kernel = len(seg)
    ranked = sorted(kernels.items(), key=lambda kv: kv[1][1], reverse=True)[:top_n]
    return {
        "file": path.name,
        "bytes": size,
        "n_events": len(events),
        "segments": seg_info,
        "segment_used": pick,
        "window_ms": round(window / 1000, 2),
        "gpu_busy_ms": round(busy / 1000, 2),
        "gpu_busy_frac": round(busy / window, 4) if window else None,
        "gpu_idle_by_gap_ms": {k: round(v / 1000, 2) for k, v in buckets.items()},
        "gap_us": {"n": len(gaps), "p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99), "max": round(gaps[-1], 1) if gaps else 0.0},
        "n_kernels": n_kernel,
        "kernel_time_ms": round(kernel_us / 1000, 2),
        "kernels_lt10us_frac": round(small / n_kernel, 4) if n_kernel else None,
        "graph_launches": graph_launches,
        "kernels_per_graph_launch": round(n_kernel / graph_launches, 1) if graph_launches else None,
        "categories": {
            k: {"calls": v[0], "ms": round(v[1] / 1000, 2), "share": round(v[1] / kernel_us, 4) if kernel_us else None}
            for k, v in sorted(cats.items(), key=lambda kv: kv[1][1], reverse=True)
        },
        "top_kernels": [
            {"name": n[:140], "calls": c, "ms": round(us / 1000, 3), "share": round(us / kernel_us, 4) if kernel_us else None}
            for n, (c, us) in ranked
        ],
        "cuda_runtime_top": [
            {"name": n[:60], "calls": c, "ms": round(us / 1000, 2)}
            for n, (c, us) in sorted(rt.items(), key=lambda kv: kv[1][1], reverse=True)[:8]
        ],
        "annotations_top": [
            {"name": n, "calls": c, "ms": round(us / 1000, 2)}
            for n, (c, us) in sorted(an.items(), key=lambda kv: kv[1][1], reverse=True)[:8]
        ],
    }


def _start_profile_steady(server, steps: int) -> dict:
    if server.engine in ("sglang", "sglang_docker"):
        # No profile_by_stage: at steady state nothing is prefilling, and a prefill-stage trace would never complete.
        payloads = [
            {"output_dir": "/profiles", "num_steps": steps, "activities": ["CPU", "GPU"],
             "with_stack": False, "record_shapes": False, "profile_prefix": "steady"},
            {"output_dir": "/profiles", "num_steps": steps, "activities": ["CPU", "GPU"]},
        ]
    else:
        payloads = [None]
    tried = []
    for payload in payloads:
        status, body = server.post_json("/start_profile", payload, timeout=120)
        tried.append({"status": status, "body": body[:240]})
        if 200 <= status < 300:
            return {"ok": True, "tried": tried}
    return {"ok": False, "tried": tried}


def _log_decode_lines(server, n: int = 6) -> list[str]:
    try:
        text = server.log_path.read_text(errors="replace")
    except Exception:
        return []
    keep = [ln.strip()[:260] for ln in text.splitlines() if "Decode batch" in ln or "Avg generation throughput" in ln]
    return keep[-n:]


def _running_now(server) -> tuple[int | None, bool]:
    """(running requests, nothing prefilling) from the newest engine log line."""
    lines = _log_decode_lines(server, 1)
    if not lines:
        return None, False
    line = lines[-1]
    if "Running:" in line:  # vLLM stat line
        m = re.search(r"Running: (\d+) reqs", line)
        p = re.search(r"prompt throughput: ([0-9.]+)", line)
        return (int(m.group(1)) if m else None), bool(p and float(p.group(1)) == 0.0)
    m = re.search(r"#running-req: (\d+)", line)  # SGLang decode line (prefill lines are not matched above)
    return (int(m.group(1)) if m else None), True


def _wait_decoding(server, level: int, min_s: float, max_s: float = 150.0) -> dict:
    """Wait until the engine log shows ``level`` requests decoding and no prefill, then settle a few seconds."""
    t0 = time.time()
    time.sleep(min_s)
    reached = False
    while time.time() - t0 < max_s:
        running, no_prefill = _running_now(server)
        if running is not None and running >= max(1, int(0.9 * level)) and no_prefill:
            reached = True
            break
        time.sleep(2)
    if reached:
        time.sleep(5)
    return {"reached": reached, "waited_s": round(time.time() - t0, 1)}


def _stop_and_collect(server, started: dict, before: dict, trace_dir: Path, window_s: float) -> tuple:
    stop_status, stop_body = None, ""
    if started["ok"]:
        if server.engine == "vllm":
            time.sleep(window_s)
            stop_status, stop_body = server.post_json("/stop_profile", None, timeout=300)
        else:
            _wait_traces(trace_dir, before, wait_s=180)
            stop_status, stop_body = server.post_json("/stop_profile", {}, timeout=60)  # 4xx if it already stopped
    traces = _wait_traces(trace_dir, before, wait_s=240) if started["ok"] else []
    return stop_status, stop_body, traces


def run_steady_profile(server, prompts: list[str], levels: list[int], trace_dir: Path,
                       warm_s: float = 20.0, max_tokens: int = 1500, temperature: float | None = None,
                       seeded: bool = True) -> dict:
    """Hold ``level`` long ignore-EOS requests in decode, then profile a few steps of pure decode.

    Requests are not refilled, so once the prompts are prefilled every engine step is a decode step at about
    ``level`` sequences (checked in the engine log before profiling). Sampling is the production setting
    (temperature 0.7, top-k 3). SGLang stops itself after ``num_steps``; vLLM is stopped after a fixed wall time.
    """
    import threading

    from scripts.bench.client import run_requests

    trace_dir.mkdir(parents=True, exist_ok=True)
    out = []
    for level in levels:
        before = _trace_files(trace_dir)
        window_s = 1.0 if level <= 64 else 2.0
        steps = 30 if level <= 64 else 10
        ps = [prompts[i % len(prompts)] for i in range(max(level, 1))]
        box: dict = {}

        def load() -> None:
            box["res"] = asyncio.run(run_requests(
                server.base_url, server.model, ps, level,
                {**PROD_PARAMS, **({"temperature": temperature} if temperature is not None else {}),
                 "max_tokens": max_tokens}, server.extra_body(True),
                deadline_s=warm_s + 150 + window_s + 60, seeded=seeded,
            ))

        t0 = time.perf_counter()
        th = threading.Thread(target=load, daemon=True)
        th.start()
        waited = _wait_decoding(server, level, warm_s)
        pre_lines = _log_decode_lines(server)
        started = _start_profile_steady(server, steps)
        stop_status, stop_body, traces = _stop_and_collect(server, started, before, trace_dir, window_s)
        post_lines = _log_decode_lines(server)
        results = box.get("res", ([], 0.0))[0] if not th.is_alive() else []
        out.append({
            "mode": "steady_decode",
            "temperature": temperature if temperature is not None else PROD_PARAMS["temperature"],
            "seeded": seeded,
            "in_flight": level,
            "steady_reached": waited,
            "window_s": window_s if server.engine == "vllm" else None,
            "num_steps": steps if server.engine != "vllm" else None,
            "start": started,
            "stop_status": stop_status,
            "stop_body": stop_body[:240],
            "decode_log_before_profile": pre_lines,
            "decode_log_after_profile": post_lines,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "trace_files": [str(p.relative_to(trace_dir)) if trace_dir in p.parents else p.name for p in traces],
            "analysis": [analyze_trace(p) for p in traces if p.name.endswith((".json", ".json.gz"))],
        })
        # Stop the long requests so the next level starts clean (they are cancelled by deadline otherwise).
        th.join(timeout=1)
        _drain(server)
    return {"engine": server.engine, "mode": "steady_decode", "bursts": out}


def _drain(server, wait_s: float = 120.0) -> None:
    """Wait for the engine to go idle after cancelled requests (running count back to 0 or log silent)."""
    t0 = time.time()
    time.sleep(3)
    while time.time() - t0 < wait_s:
        running, _ = _running_now(server)
        if not running:
            return
        time.sleep(3)


def run_prefill_profile(server, prompts: list[str], trace_dir: Path, n: int = 16, repeats: int = 3,
                        seeded: bool = True) -> dict:
    """Prefill-only cost: ``n`` prompts, one output token each, 16 at a time.

    The timing passes run without the profiler and report prompt tokens per second. Then one more pass
    runs inside the profiler. Production requests are about 1.6k prompt tokens for a few hundred output
    tokens, so prefill is a large share of the work and decode-only parity would not explain the gap.
    """
    from scripts.bench.client import run_requests

    trace_dir.mkdir(parents=True, exist_ok=True)
    ps = [prompts[i % len(prompts)] + f"\n\n(request {i})" for i in range(n)]
    params = {**PROD_PARAMS, "max_tokens": 1}
    runs = []
    for _ in range(repeats):
        results, wall = asyncio.run(run_requests(server.base_url, server.model, ps, 16, params,
                                                 server.extra_body(True), deadline_s=300, seeded=seeded))
        toks = sum(r.get("prompt_tokens") or 0 for r in results if r.get("ok"))
        runs.append({"wall_s": round(wall, 3), "ok": sum(1 for r in results if r.get("ok")),
                     "prompt_tokens": toks, "prompt_tokens_per_s": round(toks / wall, 1) if wall else None})
    before = _trace_files(trace_dir)
    started = _start_profile_steady(server, 8)
    asyncio.run(run_requests(server.base_url, server.model, ps[:16], 16, params, server.extra_body(True), deadline_s=300,
                             seeded=seeded))
    stop_status, stop_body, traces = _stop_and_collect(server, started, before, trace_dir, 0.5)
    return {"mode": "prefill_only", "n_prompts": n, "timing_passes": runs, "start": started,
            "stop_status": stop_status, "stop_body": stop_body[:240],
            "trace_files": [str(p.relative_to(trace_dir)) if trace_dir in p.parents else p.name for p in traces],
            "analysis": [analyze_trace(p) for p in traces if p.name.endswith((".json", ".json.gz"))]}
