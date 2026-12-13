import random

from sllm.fpr import bootstrap, fpr_by_set, parse_verdict, stratified


def test_parse_verdict_takes_last_valid_json_and_ignores_noise():
    text = 'thinking {"a": 1} ... assistantfinal{"first_error": null, "verdict": "CORRECT"}'
    assert parse_verdict(text) == ("CORRECT", None)
    text = '{"first_error": "step 2 divides by zero", "verdict": "incorrect"}'
    assert parse_verdict(text) == ("INCORRECT", "step 2 divides by zero")
    assert parse_verdict("no json here") == (None, None)
    assert parse_verdict('{"verdict": "MAYBE"}') == (None, None)


def _row(s, uid, p, v, level="Level 1", pid=None):
    return {"set": s, "uid": uid, "pass": p, "verdict": v, "level": level, "problem_id": pid or uid}


def test_fpr_is_share_incorrect_averaged_over_passes_and_skips_unreadable():
    rows = [_row("wc", "a", 0, "INCORRECT"), _row("wc", "b", 0, "CORRECT"),
            _row("wc", "a", 1, "CORRECT"), _row("wc", "b", 1, None)]
    assert fpr_by_set(rows)["wc"] == (50.0 + 0.0) / 2


def test_level_weights_change_the_mix():
    rows = [_row("wc", "a", 0, "INCORRECT", "Level 1"), _row("wc", "b", 0, "CORRECT", "Level 5")]
    assert fpr_by_set(rows)["wc"] == 50.0
    assert fpr_by_set(rows, {"Level 1": 1, "Level 5": 3})["wc"] == 25.0


def test_stratified_takes_all_of_a_small_level():
    rows = [{"level": "Level 1", "pool": "p", "problem_id": str(i), "sample_idx": 0} for i in range(5)]
    rows += [{"level": "Level 2", "pool": "p", "problem_id": f"x{i}", "sample_idx": 0} for i in range(300)]
    out = stratified(rows, 100, random.Random(0))
    assert sum(r["level"] == "Level 1" for r in out) == 5
    assert sum(r["level"] == "Level 2" for r in out) == 100


def test_bootstrap_interval_orders_a_clear_gap():
    rows = [_row("wc", f"w{i}", 0, "INCORRECT" if i % 2 else "CORRECT") for i in range(100)]
    rows += [_row("se", f"s{i}", 0, "INCORRECT" if i % 10 == 0 else "CORRECT") for i in range(100)]
    cis, diff = bootstrap(rows, ("wc", "se"), resamples=200)
    assert diff[0] > 0


def test_student_sample_keeps_only_correct_answers_and_scores(tmp_path):
    import json
    from sllm.fpr import make_student_sample, score_students
    from sllm.storage import Storage

    st = Storage(tmp_path / "local", str(tmp_path / "remote"))
    probs = [{"id": f"p{i}", "problem": f"q{i}", "answer": "1", "level": 1 + i % 5} for i in range(40)]
    st.write_text_remote("data/m.jsonl", "".join(json.dumps(p) + "\n" for p in probs))
    for arm in ("wc", "se"):
        rows = [{"id": p["id"], "sample_idx": 0, "text": f" sol {arm}", "correct": i % 2 == 0} for i, p in enumerate(probs)]
        st.write_text_remote(f"runs/ev_{arm}/shard_0000.jsonl", "".join(json.dumps(r) + "\n" for r in rows))
    cfg = {"local": str(tmp_path / "local"), "remote": str(tmp_path / "remote"), "shard_size": 50,
           "jobs": {"s": {"stage": "fpr", "mode": "students_sample", "problems": "data/m.jsonl",
                          "arms": {"wc": "ev_wc", "se": "ev_se"}, "expected_answers": 40}}}
    make_student_sample(cfg, st, "s")
    items = [json.loads(l) for l in st.ensure_local("runs/s/items.jsonl").read_text().splitlines()]
    assert len(items) == 40 and {i["set"] for i in items} == {"wc", "se"} and items[0]["level"].startswith("Level ")
    verdicts = [{"uid": i["uid"], "set": i["set"], "problem_id": i["problem_id"], "level": i["level"], "pool": "x",
                 "sample_idx": 0, "pass": 0, "verdict": "INCORRECT" if i["set"] == "wc" and i["problem_id"] < "p3" else "CORRECT",
                 "first_error": None, "raw": ""} for i in items]
    st.write_text_remote("runs/j/verdicts.jsonl", "".join(json.dumps(v) + "\n" for v in verdicts))
    st.write_text_remote("runs/j/manifest.json", json.dumps({"judge_model": "m"}))
    cfg["jobs"]["sc"] = {"stage": "fpr", "mode": "students_score", "sample": "s", "judge": "j", "resamples": 50}
    res = score_students(cfg, st, "sc")
    assert res["n_correct"] == {"wc": 20, "se": 20} and res["fpr"]["wc"] > res["fpr"]["se"] == 0.0
