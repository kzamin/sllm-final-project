import asyncio

from aiohttp import web

from scripts.bench.client import run_requests
from scripts.bench.common import make_bench250, pct


def test_bench250_is_proportional_and_deterministic():
    rows = [{"id": f"{i:04d}", "level": f"Level {1 + i % 5}", "problem": "p", "answer": "1"} for i in range(1000)]
    a = make_bench250(rows, 250, 0)
    assert len(a) == 250 and a == make_bench250(rows, 250, 0)
    assert {sum(r["level"] == f"Level {k}" for r in a) for k in range(1, 6)} == {50}


def test_percentile():
    assert pct([1, 2, 3, 4, 5], 50) == 3 and pct([], 50) is None


def test_client_streams_and_counts_tokens():
    async def handler(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for t in ("a", "b"):
            await resp.write(('data: {"choices":[{"text":"%s"}]}\n\n' % t).encode())
        await resp.write(b'data: {"choices":[{"text":"","finish_reason":"stop"}],"usage":{"completion_tokens":2,"prompt_tokens":3}}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def go():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 18765)
        await site.start()
        try:
            return await run_requests("http://127.0.0.1:18765", "m", ["x", "y", "z"], 2, {"max_tokens": 4}, {})
        finally:
            await runner.cleanup()

    results, wall = asyncio.run(go())
    assert all(r["ok"] and r["text"] == "ab" and r["output_tokens"] == 2 and r["ttft"] is not None for r in results)


# ---- Experiment 8: variants, deadlines, steady-state rate, speculative counters --------------------------------

import json  # noqa: E402
from pathlib import Path  # noqa: E402

from scripts.bench import variants as V  # noqa: E402
from scripts.bench.common import steady_tokens_per_s  # noqa: E402
from scripts.bench.servers import Server, spec_delta, unsupported_flags  # noqa: E402


def test_steady_state_ignores_ramp_and_tail():
    # 10 s cell, one request spanning it all with 100 tokens: the middle 80% holds 80 of them
    res = [{"ok": True, "start": 0.0, "end": 10.0, "output_tokens": 100}]
    assert abs(steady_tokens_per_s(res, 10.0) - 10.0) < 1e-9
    # a request entirely in the tail adds nothing
    res.append({"ok": True, "start": 9.5, "end": 10.0, "output_tokens": 1000})
    assert abs(steady_tokens_per_s(res, 10.0) - 10.0) < 1e-9


def test_spec_delta_and_flag_check():
    d = spec_delta({"drafts": 10, "draft_tokens": 20, "accepted": 5}, {"drafts": 110, "draft_tokens": 220, "accepted": 105})
    assert d["spec_acceptance_rate"] == 0.5 and d["spec_mean_accepted_tokens"] == 2.0
    assert spec_delta(None, None)["spec_acceptance_rate"] is None
    assert unsupported_flags("--a --b-c  --d", ["--a", "x", "--e", "--b-c"]) == ["--e"]


def test_server_commands_per_variant():
    log = Path("/tmp/x.log")
    base = Server("vllm", "m", log, max_num_seqs=32)
    c = base.command()
    assert c[c.index("--max-num-seqs") + 1] == "32" and c[c.index("--max-num-batched-tokens") + 1] == "4096"
    assert "--quantization" not in c and "--speculative-config" not in c
    c = Server("vllm", "m", log, max_num_seqs=512, max_num_batched_tokens=0).command()
    assert "--max-num-batched-tokens" not in c  # bs512 changes one thing only
    c = Server("vllm", "m", log, quantization="fp8", extra_args=["--kv-cache-dtype", "fp8"],
               speculative_config={"method": "mtp", "num_speculative_tokens": 1}).command()
    assert c[c.index("--quantization") + 1] == "fp8" and "--kv-cache-dtype" in c
    assert json.loads(c[c.index("--speculative-config") + 1]) == {"method": "mtp", "num_speculative_tokens": 1}
    c = Server("sglang_docker", "m", log, extra_args=["--disable-radix-cache"]).command()
    assert c[:3] == ["docker", "run", "--rm"] and "sglang.launch_server" in c and "--disable-radix-cache" in c
    assert "--attention-backend" not in c  # engine defaults unless a variant asks
    c = Server("trtllm", "m", log, mem_fraction=0.8, llm_api_options={"disable_overlap_scheduler": True}).command()
    assert "--extra_llm_api_options" in c and "memlock=-1" in c and "pytorch" in c


def test_client_deadline_seed_offset_and_stop_restore():
    seen = []

    async def handler(request):
        body = await request.json()
        seen.append(body["seed"])
        slow = body["prompt"] == "slow"
        if slow:
            await asyncio.sleep(5)
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"text":"The final answer is $1$"}]}\n\n')
        await resp.write(b'data: {"choices":[{"text":"","finish_reason":"stop","stop_reason":"I hope it is correct."}],'
                         b'"usage":{"completion_tokens":7,"prompt_tokens":3}}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def go():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 18766).start()
        try:
            return await run_requests("http://127.0.0.1:18766", "m", ["fast", "slow"], 2, {"max_tokens": 4}, {},
                                      seed_offset=100000, deadline_s=1.0, restore_stop="I hope it is correct.")
        finally:
            await runner.cleanup()

    results, wall = asyncio.run(go())
    assert sorted(seen) == [100000, 100001] and wall < 3
    assert results[0]["ok"] and results[0]["text"].endswith("I hope it is correct.") and results[0]["stop_str_restored"]
    assert results[0]["text_raw"] == "The final answer is $1$" and 0 <= results[0]["start"] <= results[0]["end"]
    assert results[1] == {"ok": False, "error": "deadline"}


class _Storage:
    def __init__(self):
        self.pushed = []

    def push(self, rel):
        self.pushed.append(rel)

    def write_text_remote(self, rel, text):
        self.pushed.append(rel)


def test_run_variants_end_to_end_with_fake_server(tmp_path, monkeypatch):
    """Variants are not skipped because another variant finished, a failing variant is recorded, and a rerun skips cells."""
    async def handler(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"text":"The final answer is $2$. I hope it is correct."}]}\n\n')
        await resp.write(b'data: {"choices":[{"text":"","finish_reason":"stop"}],"usage":{"completion_tokens":12,"prompt_tokens":5}}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        return resp

    starts = []

    class FakeServer(Server):
        def start(self):
            starts.append((self.engine, self.speculative_config and self.speculative_config["method"]))
            if self.speculative_config and self.speculative_config["method"] == "bad":
                raise RuntimeError("unknown method")
            self.load_seconds = 0.1
            return 0.1

        def stop(self):
            pass

        def log_facts(self):
            return {"weights_gb": 1.0, "kv_cache_gb": 2.0}

        def spec_counters(self):
            if not self.speculative_config:
                return None
            n = len(starts) * 1000 + getattr(self, "_calls", 0)
            self._calls = getattr(self, "_calls", 0) + 1
            return {"drafts": 10.0 * self._calls, "draft_tokens": 10.0 * self._calls, "accepted": 5.0 * self._calls}

        def prefix_counters(self):
            return None

    port = 18767

    async def serve():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        return runner

    loop = asyncio.new_event_loop()
    runner = loop.run_until_complete(serve())
    import threading
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()

    monkeypatch.setattr(V, "Server", lambda *a, **k: _with_port(FakeServer(*a, **k), port))
    monkeypatch.setattr(V, "ensure_gpu_free", lambda *a, **k: 0)
    monkeypatch.setattr(V, "setup_image", lambda e: None)
    monkeypatch.setattr(V, "engine_version", lambda e: "fake")
    bench = [{"id": f"p{i}", "problem": f"q{i}", "answer": "2", "level": "Level 1"} for i in range(8)]
    job = {"models": {"2b": {"name": "m", "requests_per_problem": 2, "in_flight": 4}},
           "variants": [
               {"name": "a", "engine": "vllm", "models": ["2b"], "repeats": 2, "greedy_repeats": 2, "modes": ["production", "greedy", "sweep"], "sweep": [1, 4]},
               {"name": "b", "engine": "vllm", "models": ["2b"], "quantization": "fp8", "weight_bits": 8, "modes": ["production"]},
               {"name": "c", "engine": "vllm", "models": ["2b"], "modes": ["production"],
                "speculative_config": {"method": "bad", "num_speculative_tokens": 1}, "method_fallbacks": ["good"]},
               {"name": "d", "engine": "vllm", "models": ["2b"], "modes": ["production"],
                "speculative_config": {"method": "bad", "num_speculative_tokens": 1}}]}
    root = tmp_path / "run"
    results_path, errors_path = root / "results" / "bench.jsonl", root / "errors.jsonl"
    from scripts.bench.common import prompts_for

    def go():
        V.run_variants(job, "e8_test", _Storage(), root, bench, ["w"] * 2, prompts_for, errors_path, results_path)

    go()
    rows = [json.loads(l) for l in results_path.read_text().splitlines()]
    cells = {(r["variant"], r["mode"], r["in_flight"], r["repeat"]) for r in rows}
    assert ("a", "production", 4, 0) in cells and ("a", "production", 4, 1) in cells
    assert ("a", "greedy", 4, 1) in cells and ("a", "sweep", 1, 0) in cells and ("a", "sweep", 4, 0) in cells
    assert ("b", "production", 4, 0) in cells, "second variant must not be skipped by the first"
    assert {r["quantization"] for r in rows if r["variant"] == "b"} == {"fp8"}
    c = [r for r in rows if r["variant"] == "c"]
    assert c and c[0]["spec_method"] == "good" and c[0]["spec_acceptance_rate"] == 0.5 and c[0]["spec_mean_accepted_tokens"] == 1.5
    assert not [r for r in rows if r["variant"] == "d"]  # no fallback: recorded as an error
    errs = [json.loads(l) for l in errors_path.read_text().splitlines()]
    assert any(e["variant"] == "d" and "unknown method" in e["error"] for e in errs)
    prod = [r for r in rows if r["variant"] == "a" and r["mode"] == "production"][0]
    assert prod["n_requests"] == 16 and prod["accuracy"] == 100.0 and prod["steady_output_tokens_per_s"] is not None
    assert len(list((root / "requests").glob("a_2b_*"))) == 2 + 2 + 2  # production x2, greedy x2, sweep x2
    n_before = len(rows)
    go()  # rerun: finished cells are skipped
    assert len(results_path.read_text().splitlines()) == n_before
    loop.call_soon_threadsafe(loop.stop)


def _with_port(srv, port):
    srv.port, srv.base_url = port, f"http://127.0.0.1:{port}"
    return srv
