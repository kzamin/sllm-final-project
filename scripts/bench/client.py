"""Async streaming client for OpenAI-compatible /v1/completions servers."""
from __future__ import annotations

import asyncio
import json
import time

import aiohttp


async def _one(session, url: str, body: dict, sem: asyncio.Semaphore) -> dict:
    async with sem:
        t0 = time.perf_counter()
        ttft = None
        n_samples = int(body.get("n", 1) or 1)
        texts: dict[int, list[str]] = {i: [] for i in range(n_samples)}
        finishes: dict[int, str | None] = {i: None for i in range(n_samples)}
        stop_reasons: dict[int, str | None] = {i: None for i in range(n_samples)}
        usage = None
        try:
            async with session.post(url, json=body) as resp:
                if resp.status != 200:
                    return {"ok": False, "error": f"HTTP {resp.status}: {(await resp.text())[:200]}"}
                async for raw in resp.content:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    for ch in chunk.get("choices", []):
                        idx = int(ch.get("index", 0))
                        texts.setdefault(idx, [])
                        if ch.get("text"):
                            if ttft is None:
                                ttft = time.perf_counter() - t0
                            texts[idx].append(ch["text"])
                        if ch.get("finish_reason"):
                            finishes[idx] = ch["finish_reason"]
                        if ch.get("stop_reason") is not None:  # vLLM-style: which stop string ended it
                            stop_reasons[idx] = ch["stop_reason"]
        except Exception as exc:  # recorded, counted as a failed request
            return {"ok": False, "error": repr(exc)[:200]}
        e2e = time.perf_counter() - t0
        out_tokens = (usage or {}).get("completion_tokens")
        joined = ["".join(texts.get(i, [])) for i in range(n_samples)]
        fin_list = [finishes.get(i) for i in range(n_samples)]
        stop_list = [stop_reasons.get(i) for i in range(n_samples)]
        out = {"ok": True, "text": joined[0], "ttft": ttft, "e2e": e2e, "finish": fin_list[0],
               "stop_reason": stop_list[0], "start": t0, "end": t0 + e2e,
               "output_tokens": out_tokens, "prompt_tokens": (usage or {}).get("prompt_tokens"),
               "n_samples": n_samples}
        if n_samples > 1:
            out["texts"] = joined
            out["finishes"] = fin_list
            out["stop_reasons"] = stop_list
        return out


async def run_requests(base_url: str, model: str, prompts: list[str], in_flight: int, params: dict,
                       extra: dict, seed_offset: int = 0, deadline_s: float | None = None,
                       restore_stop: str | None = None, n_samples: int = 1,
                       seeded: bool = True) -> tuple[list[dict], float]:
    """Send all prompts with at most ``in_flight`` outstanding. Returns results and wall seconds.

    seed_offset: added to each request's seed, so repeats of a cell are different samples.
    deadline_s: requests not finished by then are cancelled and returned as failed ("deadline"); wall is the
        deadline, so throughput counts only completed requests.
    restore_stop: some engines trim the stop string from the text; append it when the request stopped on a stop
        and the text lacks it (grading needs ". I hope" after the answer). Raw text is kept as text_raw.
    n_samples: number of parallel completions requested per prompt (OpenAI ``n`` field; default 1).
    seeded: send a per-request ``seed``. SGLang 1.0 forces its slow torch sampler (full-vocabulary sort) for any
        request with a seed, whatever ``--sampling-backend`` says (experiment 16); False leaves sampling unseeded.
    """
    body_base = {"model": model, "stream": True, "stream_options": {"include_usage": True}, **params, **extra}
    if int(n_samples) > 1:
        body_base["n"] = int(n_samples)
    sem = asyncio.Semaphore(in_flight)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=1800)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
        t0 = time.perf_counter()
        tasks = [asyncio.ensure_future(_one(session, f"{base_url}/v1/completions",
                                            {**body_base, "prompt": p, **({"seed": seed_offset + i} if seeded else {})}, sem))
                 for i, p in enumerate(prompts)]
        if deadline_s is None:
            results = list(await asyncio.gather(*tasks))
            wall = time.perf_counter() - t0
        else:
            _, pending = await asyncio.wait(tasks, timeout=deadline_s)
            wall = time.perf_counter() - t0
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            results = [t.result() if t.done() and not t.cancelled() else {"ok": False, "error": "deadline"}
                       for t in tasks]
    for r in results:  # times relative to the start of the cell
        if r.get("ok"):
            r["start"], r["end"] = r["start"] - t0, r["end"] - t0
    if restore_stop:
        for r in results:
            if not (r.get("ok") and r.get("finish") == "stop" and restore_stop not in r["text"]):
                continue
            # Append only when the request ended on the stop string, not on end-of-text. An engine that does not
            # report stop_reason leaves that unknown; the driver then also scores the raw text.
            if r.get("stop_reason") is None or r["stop_reason"] == restore_stop:
                r["text_raw"] = r["text"]
                r["text"] += restore_stop
                r["stop_str_restored"] = True
    return results, wall
