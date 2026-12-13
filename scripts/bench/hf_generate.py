"""Transformers generate baseline: left-padded static batches sorted by prompt length."""
from __future__ import annotations

import time


def generate_all(model_name: str, prompts: list[str], batch_size: int, params: dict, stop: list[str],
                 ignore_eos: bool, deadline_s: float | None = None) -> tuple[list[dict], float, dict]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).cuda().eval()
    load_seconds = time.perf_counter() - t_load

    class StopOnText(StoppingCriteria):
        def __init__(self, start: int):
            self.start = start

        def __call__(self, input_ids, scores, **kw):
            texts = tok.batch_decode(input_ids[:, self.start:], skip_special_tokens=True)
            return torch.tensor([any(s in t for s in stop) for t in texts], device=input_ids.device)

    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    results: list[dict | None] = [None] * len(prompts)
    t0 = time.perf_counter()
    partial = False
    for b in range(0, len(order), batch_size):
        if deadline_s is not None and time.perf_counter() - t0 > deadline_s:
            partial = True
            break
        idx = order[b:b + batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to("cuda")
        start = enc["input_ids"].shape[1]
        gen_kwargs = dict(max_new_tokens=params["max_tokens"], do_sample=params.get("temperature", 0) > 0,
                          temperature=max(params.get("temperature", 1e-5), 1e-5), top_k=params.get("top_k", 50),
                          pad_token_id=tok.pad_token_id)
        if ignore_eos:
            gen_kwargs["min_new_tokens"] = params["max_tokens"]
        else:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList([StopOnText(start)])
        tb = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        te = time.perf_counter() - tb
        for row, i in zip(out, idx):
            new = row[start:]
            n_tok = int((new != tok.pad_token_id).sum())
            text = tok.decode(new, skip_special_tokens=True)
            for s in stop:  # keep the stop string in the text, as the production prompt expects
                j = text.find(s)
                if j >= 0:
                    text = text[: j + len(s)] if s == stop[0] else text[:j]
                    break
            results[i] = {"ok": True, "text": text, "ttft": None, "e2e": te, "finish": "stop",
                          "output_tokens": n_tok, "prompt_tokens": int(start)}
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model
    torch.cuda.empty_cache()
    results = [r or {"ok": False, "error": "not run before the deadline"} for r in results]
    return results, wall, {"load_seconds": load_seconds, "peak_gpu_gb": peak, "partial": partial}
