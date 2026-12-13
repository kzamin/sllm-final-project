"""False positive rate of training solutions, judged by a local model (Experiment 7, Part C).

Three modes, each a job with ``stage: fpr`` (Experiment 8 adds students_sample and students_score, which feed the
same judge mode with the trained students' correct test answers):
  sample  draw 100 solutions per MATH level per arm from the exact SFT rows, plus
          known-bad controls, mix them blind and write a human-check sheet
  judge   run the judge model over the mixed items, several passes
  score   FPR per arm with bootstrap intervals, catch rate on the controls

The method and judge prompt are specified on the experiment 7 page; keep them identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
from collections import defaultdict
from typing import Any

from sllm.build_sft import keep_row
from sllm.config import get_job, load_config, setup_logging
from sllm.data import dumps_jsonl, read_jsonl
from sllm.storage import Storage

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are checking the reasoning in a solution to a math problem.

Decide whether the reasoning is correct. Judge the steps, not only the final
answer: a solution can reach a right answer by wrong reasoning.

Mark the reasoning INCORRECT if any of these is true:
- a step contains a mathematical or logical error, even if later steps cancel it
- the final answer does not follow from the steps
- a key step is guessed or asserted without support
- the problem is misread

Do not mark it incorrect for being brief, skipping routine algebra, awkward
wording, formatting, or using an unusual but valid method.

Problem:
{problem}

Solution:
{solution}

Reply with one JSON object and nothing else:
{{"first_error": "<the first wrong step, or null>", "verdict": "CORRECT" or "INCORRECT"}}"""

LEVELS = ["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"]


# ----------------------------------------------------------------------------- sample


def _pool_rows(cfg: dict, storage: Storage, sft_job: str) -> tuple[list[dict], list[dict]]:
    """Kept and wrong-answer rows of an SFT set, in build_sft order and with its rules."""
    job = get_job(cfg, sft_job)
    if job.get("stage") != "build_sft":
        raise ValueError(f"{sft_job} is not a build_sft job")
    max_idx, limit = job.get("max_sample_idx"), job.get("problem_limit")
    kept: list[dict] = []
    wrong: list[dict] = []
    for pool in job["pools"]:
        problems = read_jsonl(storage.ensure_local(get_job(cfg, pool)["problems"]))
        if limit is not None:
            problems = problems[: int(limit)]
        by_id = {row["id"]: row["problem"] for row in problems}
        names = sorted(n for n in storage.list(f"runs/{pool}") if n.startswith("shard_") and n.endswith(".jsonl"))
        for name in names:
            for row in read_jsonl(storage.ensure_local(f"runs/{pool}/{name}")):
                if max_idx is not None and row["sample_idx"] >= max_idx:
                    continue
                if row["id"] not in by_id:
                    continue
                item = {"problem_id": row["id"], "problem": by_id[row["id"]], "pool": pool,
                        "sample_idx": row["sample_idx"], "solution": (row.get("text") or "").strip()}
                if keep_row(row):
                    kept.append(item)
                elif row.get("correct") is False and row.get("finish_reason") == "stop" and row.get("pred") is not None:
                    wrong.append(item)
    return kept, wrong


def stratified(rows: list[dict], per_level: int, rng: random.Random) -> list[dict]:
    """Up to ``per_level`` rows per level; all of a level's rows when it has fewer."""
    by_level: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_level[row["level"]].append(row)
    chosen: list[dict] = []
    for level in LEVELS:
        pool = by_level.get(level, [])
        pool = sorted(pool, key=lambda r: (r["pool"], r["problem_id"], r["sample_idx"]))
        rng.shuffle(pool)
        chosen += pool[:per_level]
    return chosen


def make_sample(cfg: dict, storage: Storage, job_name: str) -> None:
    job = get_job(cfg, job_name)
    if storage.exists(f"runs/{job_name}/DONE"):
        print("already done")
        return
    rng = random.Random(job.get("seed", 0))
    levels = {r["id"]: r["level"] for r in read_jsonl(storage.ensure_local(job["levels_from"]))}
    items: list[dict] = []
    stats: dict[str, Any] = {"arms": {}}
    controls: list[dict] = []
    for arm, sft_job in job["arms"].items():
        kept, wrong = _pool_rows(cfg, storage, sft_job)
        expected = job.get("expected_rows", {}).get(arm)
        if expected is not None and len(kept) != expected:
            raise RuntimeError(f"{arm}: {len(kept)} kept rows, expected {expected}; stop and ask")
        for r in kept + wrong:
            r["level"] = levels.get(r["problem_id"], "unknown")
        sample = stratified([r for r in kept], job.get("per_level", 100), rng)
        level_mix = defaultdict(int)
        for r in kept:
            level_mix[r["level"]] += 1
        stats["arms"][arm] = {"kept_rows": len(kept), "sampled": len(sample),
                              "level_mix_all_rows": dict(level_mix),
                              "sampled_per_level": {lv: sum(r["level"] == lv for r in sample) for lv in LEVELS}}
        for r in sample:
            items.append({**r, "set": arm})
        controls += [{**r, "set": "control", "control_of": arm}
                     for r in rng.sample(wrong, min(job.get("controls_per_arm", 50), len(wrong)))]
    items += controls
    rng.shuffle(items)
    for i, item in enumerate(items):
        item["uid"] = "u" + hashlib.sha1(f"{job.get('seed', 0)}-{i}".encode()).hexdigest()[:8]
    # Human sheet: 10 per level per arm, from the sampled arm rows, blind.
    human: list[dict] = []
    for arm in job["arms"]:
        pool = [it for it in items if it["set"] == arm]
        human += stratified(pool, job.get("human_per_level", 10), rng)
    rng.shuffle(human)
    stats["n_items"] = len(items)
    stats["n_controls"] = len(controls)
    stats["n_human"] = len(human)
    storage.write_text_remote(f"runs/{job_name}/items.jsonl", dumps_jsonl(items))
    storage.write_text_remote(f"runs/{job_name}/human_ids.json", json.dumps([h["uid"] for h in human]))
    storage.write_text_remote(f"runs/{job_name}/stats.json", json.dumps(stats, indent=2) + "\n")
    storage.write_text_remote(f"runs/{job_name}/DONE", "ok\n")
    logger.info("%s items=%d controls=%d human=%d", job_name, len(items), len(controls), len(human))


# ----------------------------------------------------------------------------- judge

_JSON = re.compile(r"\{[^{}]*\"verdict\"[^{}]*\}", re.S)


def parse_verdict(text: str) -> tuple[str | None, str | None]:
    """Last JSON object with a verdict in the judge output; (None, None) when unreadable."""
    found = _JSON.findall(text or "")
    for blob in reversed(found):
        try:
            obj = json.loads(blob)
        except json.JSONDecodeError:
            continue
        verdict = str(obj.get("verdict", "")).strip().upper()
        if verdict in ("CORRECT", "INCORRECT"):
            err = obj.get("first_error")
            return verdict, (None if err in (None, "null") else str(err))
    return None, None


def _load_judge(model: str, job: dict):
    from vllm import LLM

    return LLM(model=model, dtype="auto", max_model_len=job.get("max_model_len", 8192),
               gpu_memory_utilization=job.get("gpu_memory_utilization", 0.92),
               enable_prefix_caching=True, seed=0)


def _chat(llm, prompts: list[str], params, model: str, effort: str):
    kwargs: dict[str, Any] = {}
    if "gpt-oss" in model:
        kwargs["chat_template_kwargs"] = {"reasoning_effort": effort}
    messages = [[{"role": "user", "content": p}] for p in prompts]
    return llm.chat(messages, params, **kwargs)


def run_judge(cfg: dict, storage: Storage, job_name: str) -> None:
    from vllm import SamplingParams

    job = get_job(cfg, job_name)
    if storage.exists(f"runs/{job_name}/DONE"):
        print("already done")
        return
    items = read_jsonl(storage.ensure_local(f"runs/{job['sample']}/items.jsonl"))
    model = job["model"]
    used = model
    try:
        llm = _load_judge(model, job)
    except Exception as exc:  # recorded; the plan allows one named fallback
        fallback = job.get("fallback_model")
        if not fallback:
            raise
        logger.warning("judge %s failed to load (%s); using %s", model, exc, fallback)
        used = fallback
        llm = _load_judge(used, job)
    prompts = [JUDGE_PROMPT.format(problem=i["problem"], solution=i["solution"]) for i in items]
    rows: list[dict] = []
    unreadable = 0
    for p in range(int(job.get("passes", 3))):
        params = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=job.get("max_tokens", 4096), seed=p)
        todo = list(range(len(items)))
        for attempt in (0, 1):  # unreadable verdicts are retried once, then dropped and counted
            outs = _chat(llm, [prompts[i] for i in todo], params, used, job.get("reasoning_effort", "medium"))
            retry = []
            for i, out in zip(todo, outs):
                text = out.outputs[0].text
                verdict, err = parse_verdict(text)
                if verdict is None and attempt == 0:
                    retry.append(i)
                    continue
                if verdict is None:
                    unreadable += 1
                it = items[i]
                rows.append({"uid": it["uid"], "set": it["set"], "problem_id": it["problem_id"],
                             "level": it["level"], "pool": it["pool"], "sample_idx": it["sample_idx"],
                             "pass": p, "verdict": verdict, "first_error": err, "raw": text[-1500:]})
            todo = retry
            if not todo:
                break
        logger.info("pass %d done, unreadable so far %d", p, unreadable)
    storage.write_text_remote(f"runs/{job_name}/verdicts.jsonl", dumps_jsonl(rows))
    storage.write_text_remote(f"runs/{job_name}/manifest.json", json.dumps(
        {"judge_model": used, "requested_model": model, "passes": job.get("passes", 3),
         "items": len(items), "unreadable": unreadable, "reasoning_effort": job.get("reasoning_effort", "medium")},
        indent=2) + "\n")
    storage.write_text_remote(f"runs/{job_name}/DONE", "ok\n")


# ----------------------------------------------------------------------------- score


def fpr_by_set(rows: list[dict], weights: dict[str, float] | None = None) -> dict[str, float | None]:
    """Mean over passes of the share of readable verdicts that are INCORRECT, per set (%).

    ``weights`` maps level to weight; None weights the sampled rows as drawn
    (equal per level, since sampling is stratified).
    """
    out: dict[str, float | None] = {}
    for s in sorted({r["set"] for r in rows}):
        per_pass = []
        for p in sorted({r["pass"] for r in rows}):
            sel = [r for r in rows if r["set"] == s and r["pass"] == p and r["verdict"]]
            if not sel:
                continue
            if weights is None:
                per_pass.append(100 * sum(r["verdict"] == "INCORRECT" for r in sel) / len(sel))
            else:
                num = den = 0.0
                for lv, w in weights.items():
                    lv_rows = [r for r in sel if r["level"] == lv]
                    if lv_rows:
                        num += w * sum(r["verdict"] == "INCORRECT" for r in lv_rows) / len(lv_rows)
                        den += w
                if den:
                    per_pass.append(100 * num / den)
        out[s] = sum(per_pass) / len(per_pass) if per_pass else None
    return out


def bootstrap(rows: list[dict], sets: tuple[str, ...], weights=None, resamples: int = 2000, seed: int = 0):
    """95% intervals for FPR per set and for wc - se, resampling problems."""
    rng = random.Random(seed)
    by_problem: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["set"] in sets:
            by_problem[r["problem_id"]].append(r)
    ids = sorted(by_problem)
    draws: dict[str, list[float]] = {s: [] for s in sets}
    diffs: list[float] = []
    for _ in range(resamples):
        sample = [r for i in (rng.choice(ids) for _ in ids) for r in by_problem[i]]
        f = fpr_by_set(sample, weights)
        if any(f.get(s) is None for s in sets):
            continue
        for s in sets:
            draws[s].append(f[s])
        if len(sets) == 2:
            diffs.append(f[sets[0]] - f[sets[1]])

    def ci(xs: list[float]) -> list[float] | None:
        if not xs:
            return None
        xs = sorted(xs)
        return [xs[int(0.025 * len(xs))], xs[min(len(xs) - 1, int(0.975 * len(xs)))]]

    return {s: ci(draws[s]) for s in sets}, ci(diffs)


def score(cfg: dict, storage: Storage, job_name: str) -> dict:
    job = get_job(cfg, job_name)
    rows = read_jsonl(storage.ensure_local(f"runs/{job['judge']}/verdicts.jsonl"))
    items = {i["uid"]: i for i in read_jsonl(storage.ensure_local(f"runs/{job['sample']}/items.jsonl"))}
    stats = json.loads(storage.ensure_local(f"runs/{job['sample']}/stats.json").read_text(encoding="utf-8"))
    manifest = json.loads(storage.ensure_local(f"runs/{job['judge']}/manifest.json").read_text(encoding="utf-8"))
    arms = ("wc", "se")
    result: dict[str, Any] = {"judge": manifest, "sampling": stats}
    equal = fpr_by_set(rows)
    cis, diff_ci = bootstrap(rows, arms)
    result["fpr_equal_levels"] = {"fpr": {a: equal.get(a) for a in arms}, "ci": cis,
                                  "wc_minus_se": (equal["wc"] - equal["se"]) if equal.get("wc") is not None and equal.get("se") is not None else None,
                                  "wc_minus_se_ci": diff_ci}
    weighted = {}
    for a in arms:
        mix = stats["arms"][a]["level_mix_all_rows"]
        total = sum(mix.values())
        weighted[a] = fpr_by_set([r for r in rows if r["set"] == a], {lv: mix.get(lv, 0) / total for lv in LEVELS})[a]
    result["fpr_training_mix"] = weighted
    result["by_level"] = {a: {lv: fpr_by_set([r for r in rows if r["set"] == a and r["level"] == lv]).get(a)
                              for lv in LEVELS} for a in arms}
    ctrl = [r for r in rows if r["set"] == "control" and r["verdict"]]
    result["control_catch_rate"] = 100 * sum(r["verdict"] == "INCORRECT" for r in ctrl) / len(ctrl) if ctrl else None
    total_rows = len(rows)
    result["unreadable_share"] = 100 * sum(r["verdict"] is None for r in rows) / total_rows if total_rows else None
    # Examples: sampled solutions judged incorrect in a majority of passes.
    flagged: dict[str, list[dict]] = defaultdict(list)
    votes: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["set"] in arms and r["verdict"]:
            votes[r["uid"]].append(r)
    for uid, vs in votes.items():
        if sum(v["verdict"] == "INCORRECT" for v in vs) * 2 > len(vs):
            flagged[vs[0]["set"]].append({"uid": uid, "problem": items[uid]["problem"],
                                          "solution": items[uid]["solution"], "level": items[uid]["level"],
                                          "first_error": next((v["first_error"] for v in vs if v["first_error"]), None)})
    result["examples"] = {a: sorted(flagged[a], key=lambda e: e["uid"])[:3] for a in arms}
    result["flags"] = []
    if result["control_catch_rate"] is not None and result["control_catch_rate"] < 70:
        result["flags"].append("control catch rate under 70%: the FPR is not treated as meaningful")
    if result["unreadable_share"] is not None and result["unreadable_share"] > 5:
        result["flags"].append("more than 5% of judge outputs unreadable")
    storage.write_text_remote(f"runs/{job_name}/results.json", json.dumps(result, indent=2) + "\n")
    storage.write_text_remote(f"runs/{job_name}/DONE", "ok\n")
    logger.info("fpr: %s control_catch=%s", result["fpr_equal_levels"]["fpr"], result["control_catch_rate"])
    return result


# ----------------------------------------------------------------------------- students (Experiment 8, Part E)


def make_student_sample(cfg: dict, storage: Storage, job_name: str) -> None:
    """All correct answers of the trained students on MATH-500 (paper Fig. 7). No known-bad controls: Experiment 7's
    catch rate of the same judge and prompt stands. Items have the fields the judge mode needs."""
    job = get_job(cfg, job_name)
    if storage.exists(f"runs/{job_name}/DONE"):
        print("already done")
        return
    problems = {r["id"]: r for r in read_jsonl(storage.ensure_local(job["problems"]))}
    items: list[dict] = []
    stats: dict[str, Any] = {"arms": {}}
    for arm, eval_job in job["arms"].items():
        names = sorted(n for n in storage.list(f"runs/{eval_job}") if n.startswith("shard_") and n.endswith(".jsonl"))
        total = 0
        for name in names:
            for row in read_jsonl(storage.ensure_local(f"runs/{eval_job}/{name}")):
                total += 1
                prob = problems.get(row["id"])
                if prob is None or row.get("correct") is not True:
                    continue
                lv = prob["level"]
                items.append({"uid": f"s_{arm}_{row['id']}_{row['sample_idx']}", "set": arm, "problem_id": row["id"],
                              "problem": prob["problem"], "solution": (row.get("text") or "").strip(),
                              "level": lv if isinstance(lv, str) else f"Level {lv}", "pool": eval_job,
                              "sample_idx": row["sample_idx"]})
        stats["arms"][arm] = {"eval_job": eval_job, "answers": total,
                              "correct": sum(1 for i in items if i["set"] == arm)}
    if job.get("expected_answers"):
        for arm, st in stats["arms"].items():
            if st["answers"] != job["expected_answers"]:
                raise RuntimeError(f"{arm}: {st['answers']} answers, expected {job['expected_answers']}; stop and ask")
    stats["n_items"] = len(items)
    storage.write_text_remote(f"runs/{job_name}/items.jsonl", dumps_jsonl(items))
    storage.write_text_remote(f"runs/{job_name}/stats.json", json.dumps(stats, indent=2) + "\n")
    storage.write_text_remote(f"runs/{job_name}/DONE", "ok\n")
    logger.info("%s items=%d", job_name, len(items))


def score_students(cfg: dict, storage: Storage, job_name: str) -> dict:
    job = get_job(cfg, job_name)
    rows = read_jsonl(storage.ensure_local(f"runs/{job['judge']}/verdicts.jsonl"))
    items = {i["uid"]: i for i in read_jsonl(storage.ensure_local(f"runs/{job['sample']}/items.jsonl"))}
    stats = json.loads(storage.ensure_local(f"runs/{job['sample']}/stats.json").read_text(encoding="utf-8"))
    manifest = json.loads(storage.ensure_local(f"runs/{job['judge']}/manifest.json").read_text(encoding="utf-8"))
    arms = ("wc", "se")
    fpr = fpr_by_set(rows)  # every correct answer counts once: the natural mix of levels
    cis, diff_ci = bootstrap(rows, arms, resamples=job.get("resamples", 2000))
    result: dict[str, Any] = {
        "judge": manifest, "sampling": stats,
        "fpr": {a: fpr.get(a) for a in arms}, "ci": cis,
        "wc_minus_se": (fpr["wc"] - fpr["se"]) if fpr.get("wc") is not None and fpr.get("se") is not None else None,
        "wc_minus_se_ci": diff_ci,
        "n_correct": {a: stats["arms"][a]["correct"] for a in arms},
        "by_level": {a: {lv: fpr_by_set([r for r in rows if r["set"] == a and r["level"] == lv]).get(a)
                         for lv in LEVELS} for a in arms},
        "unreadable_share": 100 * sum(r["verdict"] is None for r in rows) / len(rows) if rows else None}
    votes: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r["verdict"]:
            votes[r["uid"]].append(r)
    flagged: dict[str, list[dict]] = defaultdict(list)
    for uid, vs in votes.items():
        if sum(v["verdict"] == "INCORRECT" for v in vs) * 2 > len(vs):
            flagged[vs[0]["set"]].append({"uid": uid, "problem": items[uid]["problem"], "solution": items[uid]["solution"],
                                          "first_error": next((v["first_error"] for v in vs if v["first_error"]), None)})
    result["examples"] = {a: sorted(flagged[a], key=lambda e: e["uid"])[:3] for a in arms}
    storage.write_text_remote(f"runs/{job_name}/results.json", json.dumps(result, indent=2) + "\n")
    storage.write_text_remote(f"runs/{job_name}/DONE", "ok\n")
    logger.info("student fpr: %s", result["fpr"])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="False positive rate of training solutions")
    parser.add_argument("--config", required=True)
    parser.add_argument("--job", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg["local"], args.job)
    storage = Storage(cfg["local"], cfg["remote"])
    mode = get_job(cfg, args.job)["mode"]
    {"sample": make_sample, "judge": run_judge, "score": score, "students_sample": make_student_sample,
     "students_score": score_students}[mode](cfg, storage, args.job)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
