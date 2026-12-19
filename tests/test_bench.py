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
    monkeypatch.setattr(V, "gpu_used_mib", lambda: 1234)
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


# ---- Experiment 10: dtype, quantized checkpoints, production sweep with level selection -------------------------

def test_dtype_and_model_path_in_server_command():
    log = Path("/tmp/x.log")
    c = Server("vllm", "m", log).command()
    assert c[c.index("--dtype") + 1] == "bfloat16"
    c = Server("vllm", "/ckpt/int4", log, dtype="float16", max_num_seqs=512, max_num_batched_tokens=0).command()
    assert c[2] == "/ckpt/int4" and c[c.index("--dtype") + 1] == "float16" and "--quantization" not in c


def _sw(level, v, **kw):
    return {"in_flight": level, "steady_output_tokens_per_s": v, **kw}


def test_sweep_next_stops_after_two_small_gains_or_a_failure():
    L = [16, 32, 64, 128, 256, 512]
    assert V.sweep_next(L, []) == (16, "")
    assert V.sweep_next(L, [_sw(16, 100), _sw(32, 150)]) == (64, "")
    # one small gain is not enough
    assert V.sweep_next(L, [_sw(16, 100), _sw(32, 150), _sw(64, 152), _sw(128, 200)])[0] == 256
    # two consecutive gains under 5%: stop, levels above are not run
    nxt, why = V.sweep_next(L, [_sw(16, 100), _sw(32, 150), _sw(64, 152), _sw(128, 153)])
    assert nxt is None and "two consecutive" in why
    # a level with failed requests ends the climb
    nxt, why = V.sweep_next(L, [_sw(16, 100), _sw(32, 150, hard_failed_requests=3)])
    assert nxt is None and "failed at 32" in why
    assert V.sweep_next([16, 32], [_sw(16, 100), _sw(32, 200)]) == (None, "all levels run")


def test_select_level_is_lowest_within_five_percent_of_best_without_failures():
    rows = [_sw(16, 100), _sw(32, 150), _sw(64, 152), _sw(128, 153)]
    assert V.select_level(rows) == 32  # 150 >= 0.95 * 153
    rows = [_sw(16, 100), _sw(32, 150), _sw(64, 200, hard_failed_requests=1)]
    assert V.select_level(rows) == 32  # the failed level is not eligible, even though it is fastest
    assert V.select_level([_sw(16, 100, sweep_failed=True)]) is None
    assert V.select_level([_sw(16, 100), _sw(32, 96)]) == 16


def test_hard_failures_separates_cap_cutoffs_from_errors():
    res = [{"ok": True}, {"ok": False, "error": "deadline"}, {"ok": False, "error": "HTTP 500"}, {"ok": False, "error": "deadline"}]
    assert V.hard_failures(res) == (1, 2)


def test_ensure_model_dir_and_checkpoint_hash(tmp_path):
    class St:
        def __init__(self):
            self.pulls = 0

        def local_path(self, rel):
            return tmp_path / rel

        def pull(self, rel):
            self.pulls += 1
            d = tmp_path / rel
            d.mkdir(parents=True, exist_ok=True)
            (d / "w.safetensors").write_bytes(b"abc")
            (d / "config.json").write_text("{}")

    st = St()
    d = V.ensure_model_dir(st, "runs/q/model")
    V.ensure_model_dir(st, "runs/q/model")
    assert st.pulls == 1 and (d / ".pull_complete").exists()
    h = V.hash_checkpoint(d)
    assert len(h) == 64 and h == V.hash_checkpoint(d)
    (d / "w.safetensors").write_bytes(b"abd")
    assert V.hash_checkpoint(d) != h


def test_run_variants_prod_sweep_selects_level_and_runs_production_there(tmp_path, monkeypatch):
    """prod_sweep climbs, stops by rule, then production and greedy run at the chosen level on the same server."""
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
            starts.append((self.model, self.dtype))
            return 0.1

        def stop(self):
            pass

        def log_facts(self):
            return {"weights_gb": 1.0, "kv_cache_gb": 2.0}

        def spec_counters(self):
            return None

        def prefix_counters(self):
            return None

        def counter(self, name):
            return 0.0

        def alive(self):
            return True

    port = 18768

    async def serve():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()

    loop = asyncio.new_event_loop()
    loop.run_until_complete(serve())
    import threading
    threading.Thread(target=loop.run_forever, daemon=True).start()

    speeds = iter([100.0, 150.0, 152.0, 153.0])  # 16, 32, 64, 128: stops after 128; best level 32
    monkeypatch.setattr(V, "steady_tokens_per_s", lambda res, wall: next(speeds, 90.0))
    monkeypatch.setattr(V, "Server", lambda *a, **k: _with_port(FakeServer(*a, **k), port))
    monkeypatch.setattr(V, "ensure_gpu_free", lambda *a, **k: 0)
    monkeypatch.setattr(V, "gpu_used_mib", lambda: 4321)
    monkeypatch.setattr(V, "setup_image", lambda e: None)
    monkeypatch.setattr(V, "engine_version", lambda e: "fake")

    class St(_Storage):
        def local_path(self, rel):
            return tmp_path / "store" / rel

        def pull(self, rel):
            d = tmp_path / "store" / rel
            d.mkdir(parents=True, exist_ok=True)
            (d / "w.safetensors").write_bytes(b"4bit")

    bench = [{"id": f"p{i}", "problem": f"q{i}", "answer": "2", "level": "Level 1"} for i in range(8)]
    job = {"models": {"2b": {"name": "m", "requests_per_problem": 2, "in_flight": 4}},
           "variants": [
               {"name": "fp16", "engine": "vllm", "models": ["2b"], "dtype": "float16", "repeats": 2, "greedy_repeats": 2,
                "modes": ["prod_sweep", "production", "greedy"]},
               {"name": "int4", "engine": "vllm", "models": ["2b"], "model_path": {"2b": "runs/q/model"},
                "modes": ["prod_sweep", "production"], "levels": [16]}]}
    root = tmp_path / "run"
    results_path, errors_path = root / "results" / "bench.jsonl", root / "errors.jsonl"
    from scripts.bench.common import prompts_for

    def go():
        V.run_variants(job, "e10_test", St(), root, bench, ["w"] * 2, prompts_for, errors_path, results_path)

    go()
    rows = [json.loads(l) for l in results_path.read_text().splitlines()]
    fp = [r for r in rows if r["variant"] == "fp16"]
    assert [r["in_flight"] for r in fp if r["mode"] == "prod_sweep"] == [16, 32, 64, 128]
    prod = [r for r in fp if r["mode"] == "production"]
    assert sorted((r["in_flight"], r["repeat"]) for r in prod) == [(32, 0), (32, 1)]
    assert sorted((r["in_flight"], r["repeat"]) for r in fp if r["mode"] == "greedy") == [(32, 0), (32, 1)]
    assert prod[0]["n_requests"] == 16 and prod[0]["dtype"] == "float16" and prod[0]["gpu_used_mib_after_load"] == 4321
    sw = [r for r in fp if r["mode"] == "prod_sweep"]
    assert [r["n_requests"] for r in sw] == [256, 256, 256, 512]  # max(256, 4 x level)
    assert sw[0]["accuracy"] == 100.0 and sw[0]["hard_failed_requests"] == 0 and sw[0]["preemptions"] == 0.0
    assert [s for s in starts if s[1] == "float16"] == [("m", "float16")]  # one server for sweep + production + greedy
    q = [r for r in rows if r["variant"] == "int4"]
    assert q and q[0]["model_path"] == "runs/q/model" and len(q[0]["checkpoint_sha256"]) == 64
    assert any(s[0].endswith("runs/q/model") for s in starts)
    n_before = len(rows)
    go()  # rerun: nothing is repeated and no server starts
    assert len(results_path.read_text().splitlines()) == n_before and len(starts) == 2
    loop.call_soon_threadsafe(loop.stop)


def test_max_num_seqs_ladder_caps_the_level_grid(tmp_path, monkeypatch):
    """A server that will not start at 512 sequences is retried lower; levels above the value that worked are not run."""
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
            starts.append((self.max_num_seqs, self.max_num_batched_tokens))
            if self.max_num_seqs > 100:
                raise RuntimeError("max_num_seqs exceeds available Mamba cache blocks")
            return 0.1

        def stop(self):
            pass

        def log_facts(self):
            return {}

        def spec_counters(self):
            return None

        def prefix_counters(self):
            return None

        def counter(self, name):
            return 0.0

        def alive(self):
            return True

    port = 18769

    async def serve():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()

    loop = asyncio.new_event_loop()
    loop.run_until_complete(serve())
    import threading
    threading.Thread(target=loop.run_forever, daemon=True).start()
    speeds = iter([100.0, 150.0, 200.0, 300.0, 400.0, 500.0])
    monkeypatch.setattr(V, "steady_tokens_per_s", lambda res, wall: next(speeds, 400.0))
    monkeypatch.setattr(V, "Server", lambda *a, **k: _with_port(FakeServer(*a, **k), port))
    monkeypatch.setattr(V, "ensure_gpu_free", lambda *a, **k: 0)
    monkeypatch.setattr(V, "gpu_used_mib", lambda: 1)
    monkeypatch.setattr(V, "setup_image", lambda e: None)
    monkeypatch.setattr(V, "engine_version", lambda e: "fake")
    bench = [{"id": f"p{i}", "problem": f"q{i}", "answer": "2", "level": "Level 1"} for i in range(4)]
    job = {"models": {"9b": {"name": "m", "requests_per_problem": 2, "in_flight": 4}},
           "variants": [{"name": "bf16", "engine": "vllm", "repeats": 1, "greedy_repeats": 1,
                         "max_num_seqs_try": {"9b": [512, 256, 64, 32]}, "max_num_batched_tokens": {"9b": 2048},
                         "modes": ["prod_sweep", "production", "greedy"]}]}
    root = tmp_path / "run"
    results_path, errors_path = root / "results" / "bench.jsonl", root / "errors.jsonl"
    from scripts.bench.common import prompts_for

    def go():
        V.run_variants(job, "e10_test", _Storage(), root, bench, ["w"] * 2, prompts_for, errors_path, results_path)

    go()
    rows = [json.loads(l) for l in results_path.read_text().splitlines()]
    assert starts == [(512, 2048), (256, 2048), (64, 2048)]
    assert [r["in_flight"] for r in rows if r["mode"] == "prod_sweep"] == [16, 32, 64]  # 128+ do not fit under 64
    assert {r["max_num_seqs"] for r in rows} == {64} and rows[0]["max_num_seqs_tried"] == [512, 256, 64, 32]
    assert rows[0]["max_num_batched_tokens"] == 2048
    assert [r["in_flight"] for r in rows if r["mode"] == "production"] == [64]  # best level, within the cap
    errs = [json.loads(l)["error"] for l in errors_path.read_text().splitlines()]
    assert sum("max_num_seqs=512" in e for e in errs) == 1 and sum("max_num_seqs=256" in e for e in errs) == 1
    n = len(starts)
    go()  # restart: finished cells skipped, no server start
    assert len(starts) == n
    loop.call_soon_threadsafe(loop.stop)


def test_strip_visual_removes_vision_tensors_and_keeps_the_rest(tmp_path):
    import struct

    def write(path, tensors):
        header, blob, pos = {}, b"", 0
        for name, data in tensors.items():
            header[name] = {"dtype": "U8", "shape": [len(data)], "data_offsets": [pos, pos + len(data)]}
            blob += data
            pos += len(data)
        h = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode()
        h += b" " * (-len(h) % 8)
        path.write_bytes(struct.pack("<Q", len(h)) + h + blob)

    def read(path):
        raw = path.read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        h = json.loads(raw[8:8 + n])
        h.pop("__metadata__")
        return {k: raw[8 + n + v["data_offsets"][0]: 8 + n + v["data_offsets"][1]] for k, v in h.items()}

    from scripts.strip_visual import strip_visual
    t = {"model.visual.blocks.0.w": b"VVVV", "model.language_model.layers.0.w": b"abcdef", "visual.merger.w": b"MM",
         "lm_head.weight": b"xyz"}
    write(tmp_path / "a.safetensors", t)
    write(tmp_path / "b.safetensors", {"model.language_model.layers.1.w": b"12"})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "a.safetensors" for k in t}}))
    out = strip_visual(tmp_path)
    assert out["removed_tensors"] == 2 and out["shards"] == {"a.safetensors": 2}
    assert read(tmp_path / "a.safetensors") == {"model.language_model.layers.0.w": b"abcdef", "lm_head.weight": b"xyz"}
    assert read(tmp_path / "b.safetensors") == {"model.language_model.layers.1.w": b"12"}  # untouched shard
    assert set(json.loads((tmp_path / "model.safetensors.index.json").read_text())["weight_map"]) == {"model.language_model.layers.0.w", "lm_head.weight"}


def test_server_stop_without_docker(monkeypatch):
    import subprocess as sp
    real = sp.run

    def fake_run(cmd, *a, **k):
        if cmd[0] == "docker":
            raise FileNotFoundError("docker")
        if cmd[0] == "nvidia-smi":
            class R:
                stdout = ""
            return R()
        return real(cmd, *a, **k)

    from scripts.bench import servers as SV
    monkeypatch.setattr(SV.subprocess, "run", fake_run)
    monkeypatch.setattr(SV.time, "sleep", lambda s: None)
    SV.Server("vllm", "m", Path("/tmp/x.log")).stop()  # must not raise


# ---- Experiment 12 Part B: prefix caching toggle, n > 1 parallel sampling, /metrics hit rate -------------------

def test_prefix_caching_toggle_and_log_fact(tmp_path):
    log = tmp_path / "srv.log"
    c_on = Server("vllm", "m", log, enable_prefix_caching=True).command()
    c_off = Server("vllm", "m", log, enable_prefix_caching=False).command()
    assert "--enable-prefix-caching" in c_on and "--no-enable-prefix-caching" not in c_on
    assert "--no-enable-prefix-caching" in c_off and "--enable-prefix-caching" not in c_off
    log.write_text("INFO: Prefix caching is not supported for hybrid Mamba layers; automatically disabled.\n")
    facts = Server("vllm", "m", log, enable_prefix_caching=True).log_facts()
    assert facts["prefix_cache_disabled_in_log"] is True


def test_client_parallel_n_samples_and_prefix_hit_rate(tmp_path, monkeypatch):
    seen_bodies = []

    async def handler(request):
        body = await request.json()
        seen_bodies.append(body)
        n = int(body.get("n", 1))
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        for idx in range(n):
            ans = "2" if idx % 2 == 0 else "3"
            payload = {"choices": [{"index": idx, "text": f"The final answer is ${ans}$. I hope it is correct."}]}
            await resp.write(f"data: {json.dumps(payload)}\n\n".encode())
            done_chunk = {"choices": [{"index": idx, "text": "", "finish_reason": "stop"}]}
            await resp.write(f"data: {json.dumps(done_chunk)}\n\n".encode())
        usage = {"choices": [], "usage": {"completion_tokens": 10 * n, "prompt_tokens": 20}}
        await resp.write(f"data: {json.dumps(usage)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    class FakeServer(Server):
        def start(self):
            self._pc_calls = 0
            return 0.1

        def stop(self):
            pass

        def log_facts(self):
            return {"weights_gb": 3.6, "kv_cache_gb": 15.0, "prefix_cache_disabled_in_log": False}

        def spec_counters(self):
            return None

        def prefix_counters(self):
            self._pc_calls += 1
            if not self.enable_prefix_caching:
                return (0.0, 100.0 * self._pc_calls)
            return (75.0 * self._pc_calls, 100.0 * self._pc_calls)

        def counter(self, name):
            return 0.0

    port = 18770

    async def serve():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()

    loop = asyncio.new_event_loop()
    loop.run_until_complete(serve())
    import threading
    threading.Thread(target=loop.run_forever, daemon=True).start()

    monkeypatch.setattr(V, "Server", lambda *a, **k: _with_port(FakeServer(*a, **k), port))
    monkeypatch.setattr(V, "ensure_gpu_free", lambda *a, **k: 0)
    monkeypatch.setattr(V, "gpu_used_mib", lambda: 2000)
    monkeypatch.setattr(V, "setup_image", lambda e: None)
    monkeypatch.setattr(V, "engine_version", lambda e: "fake")

    bench = [{"id": f"p{i}", "problem": f"q{i}", "answer": "2", "level": "Level 1"} for i in range(6)]
    job = {
        "models": {"2b": {"name": "m", "requests_per_problem": 1, "in_flight": 4}},
        "variants": [
            {"name": "pc_on_n4", "engine": "vllm", "models": ["2b"], "enable_prefix_caching": True,
             "problem_limit": 4, "requests_per_problem": 1, "samples_per_request": 4, "modes": ["production"]},
            {"name": "pc_off_n1", "engine": "vllm", "models": ["2b"], "enable_prefix_caching": False,
             "problem_limit": 4, "requests_per_problem": 2, "samples_per_request": 1, "modes": ["production"]},
        ],
    }
    root = tmp_path / "run"
    results_path, errors_path = root / "results" / "bench.jsonl", root / "errors.jsonl"
    from scripts.bench.common import prompts_for

    V.run_variants(job, "e12_test", _Storage(), root, bench, ["w"] * 2, prompts_for, errors_path, results_path)
    rows = {r["variant"]: r for r in (json.loads(l) for l in results_path.read_text().splitlines())}
    r_on = rows["pc_on_n4"]
    assert r_on["n_requests"] == 4 and r_on["n_answers"] == 16 and r_on["samples_per_request"] == 4
    assert r_on["accuracy"] == 50.0  # half of the 4 parallel completions answered "2"
    assert abs(r_on["prefix_cache_hit_rate"] - 0.75) < 1e-6 and r_on["enable_prefix_caching"] is True
    assert r_on["preemptions"] == 0.0 and r_on["hard_failed_requests"] == 0
    r_off = rows["pc_off_n1"]
    assert r_off["n_requests"] == 8 and r_off["n_answers"] == 8 and r_off["enable_prefix_caching"] is False
    assert r_off["prefix_cache_hit_rate"] == 0.0
    assert any(b.get("n") == 4 for b in seen_bodies)
    loop.call_soon_threadsafe(loop.stop)


def test_exp12_serve_config_validates():
    from sllm.config import job_plan, load_config

    cfg = load_config("configs/exp12_serve.yaml")
    bench_jobs = [name for stage, name in job_plan(cfg) if stage == "bench"]
    assert bench_jobs == ["e12_serve_prefix", "e12_serve_batchn", "e12_serve_batched_tok"]


def test_exp12_unified_serving_config_and_new_harness_features(tmp_path, monkeypatch):
    from sllm.config import job_plan, load_config

    cfg = load_config("configs/exp12.yaml")
    bench_jobs = [name for stage, name in job_plan(cfg) if stage == "bench"]
    assert bench_jobs == [
        "e12_spec_draft_2b",
        "e12_spec_draft_9b",
        "e12_serve_prefix",
        "e12_serve_batchn",
        "e12_hf_2b",
        "e12_hf_9b",
        "e12_sglang_diag",
        "e12_trtllm_9b",
        "e12_spec_draft_patch",
    ]

    # Verify max_seq_len override on trtllm & vllm server commands
    c_trt = Server("trtllm", "m", tmp_path / "t.log", mem_fraction=0.25, max_seq_len=2048).command()
    assert c_trt[c_trt.index("--max_seq_len") + 1] == "2048"
    c_vllm = Server("vllm", "m", tmp_path / "v.log", max_seq_len=2048).command()
    assert c_vllm[c_vllm.index("--max-model-len") + 1] == "2048"

    # Verify runs/... draft_model resolution + in_flight_levels on one server
    async def handler(request):
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"text":"The final answer is $2$. I hope it is correct."}]}\n\n')
        await resp.write(b'data: {"choices":[{"text":"","finish_reason":"stop"}],"usage":{"completion_tokens":8,"prompt_tokens":4}}\n\n')
        await resp.write(b"data: [DONE]\n\n")
        return resp

    seen_specs = []

    class FakeServer(Server):
        def start(self):
            seen_specs.append(self.speculative_config)
            return 0.1

        def stop(self):
            pass

        def log_facts(self):
            return {"weights_gb": 4.0, "kv_cache_gb": 12.0, "prefix_cache_disabled_in_log": False}

        def spec_counters(self):
            self._sc = getattr(self, "_sc", 0) + 1
            return {"drafts": 10.0 * self._sc, "draft_tokens": 30.0 * self._sc, "accepted": 21.0 * self._sc}

        def prefix_counters(self):
            return None

        def counter(self, name):
            return 0.0

    port = 18771

    async def serve():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()

    loop = asyncio.new_event_loop()
    loop.run_until_complete(serve())
    import threading
    threading.Thread(target=loop.run_forever, daemon=True).start()

    monkeypatch.setattr(V, "Server", lambda *a, **k: _with_port(FakeServer(*a, **k), port))
    monkeypatch.setattr(V, "ensure_gpu_free", lambda *a, **k: 0)
    monkeypatch.setattr(V, "gpu_used_mib", lambda: 5000)
    monkeypatch.setattr(V, "setup_image", lambda e: None)
    monkeypatch.setattr(V, "engine_version", lambda e: "fake")

    class St(_Storage):
        def local_path(self, rel):
            return tmp_path / "store" / rel

        def pull(self, rel):
            d = tmp_path / "store" / rel
            d.mkdir(parents=True, exist_ok=True)
            (d / "config.json").write_text("{}")

    bench = [{"id": f"p{i}", "problem": f"q{i}", "answer": "2", "level": "Level 1"} for i in range(4)]
    job = {
        "models": {"2b": {"name": "m", "requests_per_problem": 1, "in_flight": 4}},
        "variants": [
            {"name": "draft_sft", "engine": "vllm", "models": ["2b"], "in_flight_levels": [4, 16],
             "modes": ["production"], "repeats": 1,
             "speculative_config": {"method": "draft_model", "model": "runs/e6_train_wc_1000_s0/final",
                                    "num_speculative_tokens": 3}},
        ],
    }
    root = tmp_path / "run_draft"
    rp, ep = root / "results" / "bench.jsonl", root / "errors.jsonl"
    from scripts.bench.common import prompts_for

    V.run_variants(job, "e12_draft_test", St(), root, bench, ["w"] * 2, prompts_for, ep, rp)
    rows = [json.loads(l) for l in rp.read_text().splitlines()]
    assert [r["in_flight"] for r in rows] == [4, 16]
    assert len(seen_specs) == 1  # single server served both in-flight levels
    assert seen_specs[0]["model"].endswith("runs/e6_train_wc_1000_s0/final")
    assert rows[0]["draft_model"] == "runs/e6_train_wc_1000_s0/final"
    assert abs(rows[0]["spec_acceptance_rate"] - 0.7) < 1e-6

    # Verify transformers engine inside variants.py catches OOM at high batch while preserving small batch
    from scripts.bench import hf_generate as HF

    def fake_generate_all(model_name, prompts, batch_size, params, stop, ignore_eos, deadline_s=None):
        if batch_size >= 16:
            raise RuntimeError("CUDA out of memory")
        res = [{"ok": True, "text": "The final answer is $2$. I hope it is correct.", "ttft": None,
                "e2e": 1.0, "finish": "stop", "start": 0.0, "end": 1.0, "output_tokens": 10, "prompt_tokens": 5}
               for _ in prompts]
        return res, 1.0, {"load_seconds": 0.2, "peak_gpu_gb": 18.5, "partial": False}

    monkeypatch.setattr(HF, "generate_all", fake_generate_all)
    hf_job = {
        "models": {"9b": {"name": "m9", "requests_per_problem": 1, "in_flight": 4}},
        "variants": [{"name": "hf_9b", "engine": "transformers", "models": ["9b"],
                      "in_flight_levels": [4, 16], "modes": ["production"]}],
    }
    root2 = tmp_path / "run_hf"
    rp2, ep2 = root2 / "results" / "bench.jsonl", root2 / "errors.jsonl"
    V.run_variants(hf_job, "e12_hf_test", St(), root2, bench, ["w"] * 2, prompts_for, ep2, rp2)
    hf_rows = [json.loads(l) for l in rp2.read_text().splitlines()]
    hf_errs = [json.loads(l) for l in ep2.read_text().splitlines()]
    assert [r["in_flight"] for r in hf_rows] == [4] and hf_rows[0]["peak_gpu_gb"] == 18.5
    assert any("CUDA out of memory" in e["error"] for e in hf_errs)
    loop.call_soon_threadsafe(loop.stop)


def test_vllm_draft_shim_bypasses_qwen35_mtp_and_stays_picklable(monkeypatch, tmp_path):
    import functools
    import pickle
    from types import SimpleNamespace

    from scripts.bench import vllm_draft_shim as shim

    calls = []

    class FakeSpecConfig:
        @staticmethod
        def hf_config_override(hf_config, transformers_mtp_overrides=None):
            calls.append((hf_config.model_type, transformers_mtp_overrides))
            if hf_config.model_type in ("qwen3_5", "qwen3_5_text"):
                hf_config.model_type = "qwen3_5_mtp"
                hf_config.architectures = ["Qwen3_5MTP"]
            return hf_config

    monkeypatch.setattr(shim, "_ORIG_HF_CONFIG_OVERRIDE", None)
    monkeypatch.setattr(shim, "_LOGGED_TYPES", set())
    assert shim.install_patch(FakeSpecConfig) is True
    assert shim.install_patch(FakeSpecConfig) is True  # idempotent

    # Disabled by default: original MTP rewrite runs unchanged
    monkeypatch.delenv("SLLM_STANDALONE_DRAFT", raising=False)
    cfg0 = SimpleNamespace(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"])
    out0 = FakeSpecConfig.hf_config_override(cfg0)
    assert out0.model_type == "qwen3_5_mtp" and len(calls) == 1

    # Enabled: Qwen3.5 standalone draft keeps its model_type and architectures
    monkeypatch.setenv("SLLM_STANDALONE_DRAFT", "1")
    cfg1 = SimpleNamespace(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"])
    out1 = FakeSpecConfig.hf_config_override(cfg1)
    assert out1.model_type == "qwen3_5" and out1.architectures == ["Qwen3_5ForConditionalGeneration"]
    cfg2 = SimpleNamespace(model_type="qwen3_5_text", architectures=["Qwen3_5ForCausalLM"])
    out2 = FakeSpecConfig.hf_config_override(cfg2)
    assert out2.model_type == "qwen3_5_text" and out2.architectures == ["Qwen3_5ForCausalLM"]

    # Non-Qwen3.5 configs and explicit transformers_mtp_overrides still delegate to original
    cfg3 = SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"])
    FakeSpecConfig.hf_config_override(cfg3)
    assert calls[-1] == ("llama", None)
    cfg4 = SimpleNamespace(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"])
    FakeSpecConfig.hf_config_override(cfg4, {"architectures": ["TransformersForMTP"]})
    assert calls[-1][0] == "qwen3_5_mtp" or calls[-1][1] == {"architectures": ["TransformersForMTP"]}

    # Must stay picklable for vLLM's spawned EngineCore process
    fn = functools.partial(FakeSpecConfig.hf_config_override, transformers_mtp_overrides=None)
    reloaded = pickle.loads(pickle.dumps(fn))
    cfg5 = SimpleNamespace(model_type="qwen3_5", architectures=["Qwen3_5ForConditionalGeneration"])
    assert reloaded(cfg5).model_type == "qwen3_5"

    # Server subprocess env: untouched for normal variants, patched ONLY when standalone_draft=True
    monkeypatch.delenv("SLLM_STANDALONE_DRAFT", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env_normal = Server("vllm", "m", tmp_path / "a.log", standalone_draft=False).subprocess_env()
    assert "SLLM_STANDALONE_DRAFT" not in env_normal and "PYTHONPATH" not in env_normal
    env_shim = Server("vllm", "m", tmp_path / "b.log", standalone_draft=True).subprocess_env()
    assert env_shim["SLLM_STANDALONE_DRAFT"] == "1"
    assert env_shim["PYTHONPATH"].split(":")[0].endswith("scripts/bench/draft_shim")
    assert Path(env_shim["PYTHONPATH"].split(":")[0], "sitecustomize.py").is_file()


def test_profile_mount_and_trace_summary(tmp_path):
    from scripts.bench.profile_trace import cuda_graph_notes, summarize_trace

    prof = tmp_path / "profiles"
    cmd = Server("sglang_docker", "m", tmp_path / "s.log", profile_dir=prof,
                 extra_env={"SGLANG_DISABLE_CUDA_GRAPH": "1"}).command()
    assert f"{prof.resolve()}:/profiles" in cmd
    assert "SGLANG_TORCH_PROFILER_DIR=/profiles" in cmd
    assert "SGLANG_DISABLE_CUDA_GRAPH=1" in cmd
    assert "--admin-api-key" in cmd
    vcmd = Server("vllm", "m", tmp_path / "v.log", profile_dir=prof).command()
    cfg = json.loads(vcmd[vcmd.index("--profiler-config") + 1])
    assert cfg["profiler"] == "torch" and cfg["torch_profiler_dir"] == str(prof.resolve())
    assert "--profiler-config" not in Server("vllm", "m", tmp_path / "v2.log").command()
    plain = Server("sglang_docker", "m", tmp_path / "p.log").command()
    assert "/profiles" not in plain

    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": [
        {"ph": "X", "cat": "kernel", "name": "gdn_kernel", "dur": 300},
        {"ph": "X", "cat": "kernel", "name": "gdn_kernel", "dur": 100},
        {"ph": "X", "cat": "kernel", "name": "attn", "dur": 50},
        {"ph": "X", "cat": "cpu_op", "name": "aten::add", "dur": 9999},
    ]}))
    summary = summarize_trace(trace)
    assert summary["n_kernels"] == 3
    assert summary["top_kernels"][0]["name"] == "gdn_kernel"
    assert summary["top_kernels"][0]["share"] == 0.8889
    notes = cuda_graph_notes("Capture cuda graph bs [1, 2, 4, 48]\nready\n")
    assert notes["max_batch"] == 48 and notes["batches"] == [1, 2, 4, 48]


def test_analyze_trace_busy_fraction_and_categories(tmp_path):
    from scripts.bench.profile_trace import analyze_trace, kernel_category

    ev = lambda cat, name, ts, dur: {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur}  # noqa: E731
    trace = tmp_path / "t.json"
    trace.write_text(json.dumps({"traceEvents": [
        ev("kernel", "chunk_gated_delta_rule_fwd", 0, 400),
        ev("kernel", "cutlass_80_gemm_bf16", 400, 400),     # back to back: no gap
        ev("kernel", "flash_fwd_splitkv", 1000, 100),       # 200 us gap before it
        ev("gpu_memcpy", "Memcpy DtoH", 1100, 10),
        ev("cuda_runtime", "cudaGraphLaunch", 0, 30),
        ev("cuda_runtime", "cudaGraphLaunch", 500, 30),
        ev("cpu_op", "aten::add", 0, 9999),
    ]}))
    r = analyze_trace(trace)
    assert r["window_ms"] == 1.11 and r["gpu_busy_ms"] == 0.91
    assert r["gpu_busy_frac"] == round(910 / 1110, 4)
    assert r["gap_us"]["max"] == 200.0 and r["gpu_idle_by_gap_ms"]["100us_1ms"] == 0.2
    assert r["graph_launches"] == 2 and r["kernels_per_graph_launch"] == 2.0
    assert r["categories"]["linear_attn_gdn"]["calls"] == 1 and r["categories"]["gemm"]["calls"] == 1
    assert r["categories"]["attention"]["calls"] == 1
    assert kernel_category("void at::native::vectorized_elementwise_kernel") == "elementwise_other"
