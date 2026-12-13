"""Experiment 9: four-seed tables, checkpoint selection on val500, sample-matched WC, GPU-hour-matched SE, pooled student FPR.

    SLLM_LOCAL=<writable dir> python -m scripts.exp09_results --config configs/exp09.yaml --out user/experiments/exp_9

Seeds 0-2 are Experiments 6 and 7 (final checkpoint); seed 3 and the subset runs are new. Rules are those fixed in
user/experiments/exp_9/exp_09_plan.md before any result. Safe to run while jobs are going: unfinished jobs are skipped.
Writes results.json and prints small tables (four-shot first, then one-shot).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.exp06_results import load_eval, paired
from scripts.exp07_results import eval_job as exp7_eval_job
from scripts.exp07_results import two_level_bootstrap, verdict
from sllm.config import load_config
from sllm.fpr import bootstrap, fpr_by_set
from sllm.storage import Storage
from sllm.sample import read_jsonl

PROMPTS = (("fs", "four-shot"), ("os", "one-shot"))
STEPS = ("200", "400", "600", "800", "final")


class Evals:
    """Per-problem correctness of finished eval jobs, cached."""

    def __init__(self, storage: Storage):
        self.storage, self.cache = storage, {}

    def get(self, job: str) -> dict | None:
        if job in self.cache:
            return self.cache[job]
        out = None
        if self.storage.exists(f"runs/{job}/DONE"):
            rows = load_eval(self.storage, job)
            by_id = {r["id"]: int(bool(r["correct"])) for r in rows}
            if len(rows) == len(by_id):
                out = {"by_id": by_id, "acc": 100 * sum(by_id.values()) / len(by_id), "n": len(rows),
                       "no_boxed": 100 * sum(r["pred"] is None for r in rows) / len(rows)}
        self.cache[job] = out
        return out


def seed_job(arm: str, seed: int, prompt: str) -> str:
    return exp7_eval_job(arm, seed, prompt) if seed < 3 else f"e9_eval_{arm}_s3_final_{prompt}"


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    storage = Storage(cfg["local"], cfg["remote"])
    ev = Evals(storage)
    res: dict = {"main": {}, "selection": {}, "c2": {}, "c3": {}, "fpr": {}, "flags": []}

    # 1. Four-seed main table (final checkpoints), untuned from Experiments 6/7
    for prompt, title in PROMPTS:
        runs = {a: [(s, ev.get(seed_job(a, s, prompt))) for s in range(4)] for a in ("wc", "se")}
        runs = {a: [(s, e) for s, e in v if e] for a, v in runs.items()}
        base = ev.get("e7_eval_untuned_os" if prompt == "os" else "e6_eval_untuned_fs")
        block = {"untuned": base["acc"] if base else None}
        for a, v in runs.items():
            accs = [e["acc"] for _, e in v]
            block[a] = {"seeds": [s for s, _ in v], "per_run": accs, "mean": sum(accs) / len(accs) if accs else None,
                        "no_boxed": sum(e["no_boxed"] for _, e in v) / len(v) if v else None}
        if runs["wc"] and runs["se"]:
            point, lo, hi = two_level_bootstrap([list(e["by_id"][i] for i in sorted(e["by_id"])) for _, e in runs["wc"]],
                                                [list(e["by_id"][i] for i in sorted(e["by_id"])) for _, e in runs["se"]])
            block["wc_minus_se"] = {"diff": point, "ci": [lo, hi], **verdict(block["wc"]["per_run"], block["se"]["per_run"], lo, hi),
                                    "complete": len(runs["wc"]) == 4 and len(runs["se"]) == 4}
        res["main"][prompt] = block

    # 2. Checkpoint selection on val500 (paper's rule; ours: 4 snapshots + final), seed 3
    val_untuned = ev.get("e9_val_untuned_fs")
    sel_arms = {}
    for a in ("wc", "se"):
        val = {st: ev.get(f"e9_val_{a}_s3_{st}_fs") for st in STEPS}
        test = {st: ev.get(f"e9_eval_{a}_s3_{st}_fs") for st in STEPS}
        have = [st for st in STEPS if val[st]]
        entry = {"val": {st: val[st]["acc"] for st in have}, "test4": {st: test[st]["acc"] for st in STEPS if test[st]}}
        if have:
            best = max(val[st]["acc"] for st in have)
            sel = [st for st in have if val[st]["acc"] == best][-1]  # ties go to the later step
            entry["selected"] = sel
            if val["final"] and sel != "final":
                pr = paired(val[sel]["by_id"], val["final"]["by_id"])
                entry["selected_vs_final_val"] = {"gain": val[sel]["acc"] - val["final"]["acc"], **pr}
            entry["complete"] = len(have) == len(STEPS)
        sel_arms[a] = (entry, val, test)
        res["selection"][a] = entry
    res["selection"]["val_untuned"] = val_untuned["acc"] if val_untuned else None
    se = res["selection"]["se"]
    if se.get("selected"):
        g = se.get("selected_vs_final_val")
        step_ok = se["selected"] in ("200", "400", "600")
        res["selection"]["se_final_checkpoint_artefact"] = bool(
            step_ok and g and g["gain"] >= 2.0 and g["p"] < 0.05)
    ws, ss = sel_arms["wc"], sel_arms["se"]
    if ws[0].get("selected") and ss[0].get("selected") and ws[2][ws[0]["selected"]] and ss[2][ss[0]["selected"]]:
        a, b = ws[2][ws[0]["selected"]], ss[2][ss[0]["selected"]]
        res["selection"]["sensitivity_wc_minus_se_test4"] = {
            "wc_step": ws[0]["selected"], "se_step": ss[0]["selected"], "diff": a["acc"] - b["acc"],
            **paired(a["by_id"], b["by_id"])}

    # 3. C2 (WC at 7 samples) and C3 (SE at 4 samples) against the seeded arms
    def compare(job_arm: str, tag: str, key: str, other: str, rule: str) -> None:
        for prompt, _ in PROMPTS:
            e = ev.get(f"e9_eval_{job_arm}_{tag}_final_{prompt}")
            if not e:
                continue
            others = {a: [ev.get(seed_job(a, s, prompt)) for s in range(4)] for a in ("wc", "se")}
            others = {a: [x["acc"] for x in v if x] for a, v in others.items()}
            out = {"acc": e["acc"], "no_boxed": e["no_boxed"], "wc_runs": others["wc"], "se_runs": others["se"]}
            if rule == "c2" and others["wc"] and others["se"]:
                out["verdict"] = ("paper pattern reproduced" if e["acc"] < min(others["se"]) and e["acc"] < min(others["wc"])
                                  else "reversed" if e["acc"] > max(others["se"]) else "not established")
            if rule == "c3" and others["se"]:
                out["verdict"] = ("GPU-hour matching widens the WC lead" if e["acc"] < min(others["se"])
                                  else "no measurable change")
            res[key].setdefault(prompt, out)

    compare("wc", "k7", "c2", "se", "c2")
    compare("se", "k4", "c3", "wc", "c3")
    for key, arm, tag in (("c2", "wc", "k7"), ("c3", "se", "k4")):
        m = f"e9_train_{arm}_1000_{tag}_s0"
        if storage.exists(f"runs/{m}/manifest.json") or storage.exists(f"runs/{m}/DONE"):
            try:
                storage.pull(f"runs/{m}/manifest.json")
                mf = json.loads(storage.local_path(f"runs/{m}/manifest.json").read_text())
                res[key]["train"] = {k: mf.get(k) for k in ("rows", "steps", "final_loss", "resumed_from_step")}
            except Exception:
                pass

    # 4. Student FPR pooled over seeds 0 (Experiment 8), 1 and 2
    rows, per_seed = [], {}
    for seed, judge, score in ((0, "e8_fpr_students_judge", "e8_fpr_students_score"),
                               (1, "e9_fpr_students_s1_judge", "e9_fpr_students_s1_score"),
                               (2, "e9_fpr_students_s2_judge", "e9_fpr_students_s2_score")):
        if storage.exists(f"runs/{score}/DONE"):
            rows += read_jsonl(storage.ensure_local(f"runs/{judge}/verdicts.jsonl"))
            per_seed[seed] = json.loads(storage.ensure_local(f"runs/{score}/results.json").read_text())["fpr"]
    if rows:
        f = fpr_by_set(rows)
        cis, dci = bootstrap(rows, ("wc", "se"), resamples=2000)
        res["fpr"] = {"seeds": sorted(per_seed), "per_seed": per_seed, "pooled": f, "ci": cis,
                      "wc_minus_se": f["wc"] - f["se"], "wc_minus_se_ci": dci,
                      "resolved": bool(dci and (dci[0] > 0 or dci[1] < 0))}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")

    # print small tables
    for prompt, title in PROMPTS:
        b = res["main"][prompt]
        print(f"\n{title}: untuned {fmt(b['untuned'])}")
        for a in ("wc", "se"):
            if b.get(a) and b[a]["per_run"]:
                print(f"  {a.upper()} seeds {b[a]['seeds']}: mean {fmt(b[a]['mean'])}  runs {[round(x, 1) for x in b[a]['per_run']]}  no_boxed {fmt(b[a]['no_boxed'])}%")
        d = b.get("wc_minus_se")
        if d:
            print(f"  WC-SE {d['diff']:+.1f}  CI [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]  every run beats every run: "
                  f"{d['every_run_beats_every_run']}  -> {d['verdict']}{'' if d['complete'] else ' (incomplete)'}")
    print("\nSelection on val500 (four-shot), seed 3; untuned val", fmt(res["selection"]["val_untuned"]))
    for a in ("wc", "se"):
        e = res["selection"][a]
        print(f"  {a.upper()} val {e.get('val')}  test4 {e.get('test4')}  selected {e.get('selected')}  vs final {e.get('selected_vs_final_val')}")
    print("  SE final-checkpoint artefact:", res["selection"].get("se_final_checkpoint_artefact"))
    print("  sensitivity WC-SE at selected:", res["selection"].get("sensitivity_wc_minus_se_test4"))
    for key, name in (("c2", "WC@7"), ("c3", "SE@4")):
        for prompt, title in PROMPTS:
            c = res[key].get(prompt)
            if c:
                print(f"{name} {title}: {fmt(c['acc'])} (no_boxed {fmt(c['no_boxed'])}%)  WC runs {[round(x, 1) for x in c['wc_runs']]}  "
                      f"SE runs {[round(x, 1) for x in c['se_runs']]}  -> {c.get('verdict')}")
    if res["fpr"]:
        p = res["fpr"]
        print(f"\nStudent FPR pooled over seeds {p['seeds']}: WC {fmt(p['pooled']['wc'])} {p['ci']['wc']}  SE {fmt(p['pooled']['se'])} {p['ci']['se']}  "
              f"WC-SE {p['wc_minus_se']:+.1f} {p['wc_minus_se_ci']}  resolved: {p['resolved']}")


if __name__ == "__main__":
    main()
