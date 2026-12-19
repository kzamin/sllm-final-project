"""One-engine steady-decode profile smoke test, run by hand on the GPU VM.

    python -m scripts.bench.smoke_profile vllm 32
    python -m scripts.bench.smoke_profile sglang_docker 32 256

Starts the 2B server with the experiment 16 flags, profiles pure decode at each level, prints the summary.
Uses a synthetic prompt (about 1,500 tokens); it is a plumbing check, not a result.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts.bench.profile_trace import run_prefill_profile, run_steady_profile
from scripts.bench.servers import Server, ensure_gpu_free

MODEL = "Qwen/Qwen3.5-2B-Base"


def main() -> int:
    engine, levels = sys.argv[1], [int(x) for x in sys.argv[2:]] or [32]
    root = Path.home() / "work" / "smoke_profile" / engine
    ensure_gpu_free()
    extra = ["--mamba-ssm-dtype", "bfloat16", "--disable-radix-cache", "--max-running-requests", "256"] \
        if engine != "vllm" else []
    srv = Server(engine, MODEL, root / "server.log", max_num_seqs=512 if engine == "vllm" else None,
                 max_num_batched_tokens=0 if engine == "vllm" else None, enable_prefix_caching=False,
                 extra_args=extra, profile_dir=root / "profiles")
    srv.stop()
    try:
        print("load", srv.start(), flush=True)
        text = " ".join(f"Problem {i}: Find the sum of the first {i + 3} odd numbers and explain the steps." for i in range(90))
        prompts = [text + f" Case {i}." for i in range(8)]
        import asyncio

        from scripts.bench.client import run_requests
        asyncio.run(run_requests(srv.base_url, srv.model, prompts * 4, 16, {"temperature": 0.7, "max_tokens": 64},
                                 srv.extra_body(True), deadline_s=300))  # warm up kernels and autotune before profiling
        res = run_steady_profile(srv, prompts, levels, root / "profiles", warm_s=15)
        res["bursts"].append(run_prefill_profile(srv, prompts, root / "profiles"))
        (root / "summary.json").write_text(json.dumps(res, indent=1))
        for b in res["bursts"]:
            print(json.dumps({k: v for k, v in b.items() if k not in ("analysis", "decode_log_after_profile")}, indent=1)[:1800])
            for a in b["analysis"]:
                print({k: a.get(k) for k in ("file", "window_ms", "gpu_busy_frac", "n_kernels", "graph_launches", "segments", "skipped")})
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
