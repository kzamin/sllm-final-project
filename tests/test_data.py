from __future__ import annotations

import pytest

from sllm.storage import Storage
from sllm.data import (
    build_fewshot_prompt,
    build_zeroshot_prompt,
    choose_splits,
    contamination_match,
    contamination_split,
    build_prompt,
    check_unchanged,
    dumps_jsonl,
    eligible_order,
    extend_pilot,
    fewshot_samples,
    format_exemplar,
    gold_answer,
    problem_id,
    problem_seed,
)


def test_exemplars_are_minerva_text():
    samples = fewshot_samples()
    assert len(samples) == 4
    assert r"\frac" in samples[0]["problem"]
    assert samples[0]["solution"].endswith("I hope it is correct.")
    for sample in samples:
        rendered = format_exemplar(sample)
        assert rendered == f"Problem:\n{sample['problem']}\n\nSolution:\n{sample['solution']}"
        assert "Final Answer: The final answer is" in rendered


def test_fewshot_prompt_ends_with_the_query():
    prompt = build_fewshot_prompt("What is 1+1?")
    assert prompt.endswith("\n\nProblem:\nWhat is 1+1?\n\nSolution:")
    assert prompt.count("Final Answer: The final answer is") == 4
    assert r"\boxed{[2,5)}" in prompt


def test_two_shot_prompt_uses_the_first_two_exemplars():
    samples = fewshot_samples()
    prompt = build_prompt("What is 1+1?", "fewshot_math2")
    assert prompt == "\n\n".join(format_exemplar(s) for s in samples[:2]) + (
        "\n\nProblem:\nWhat is 1+1?\n\nSolution:"
    )
    assert prompt.count("Final Answer: The final answer is") == 2
    assert samples[2]["problem"] not in prompt
    # The four-shot prompt is unchanged and ends the same way.
    four = build_prompt("What is 1+1?", "fewshot_math")
    assert four.count("Final Answer: The final answer is") == 4
    assert four.startswith(format_exemplar(samples[0]))


def test_larger_pilot_starts_with_the_old_one():
    rows = [{"id": f"{i:04d}", "problem": f"problem {i}", "answer": "1"} for i in range(60)]
    val, pilot = choose_splits(rows, set(), n=10, seed=0)
    order = eligible_order(rows, set(), seed=0)
    larger = extend_pilot(order, pilot, start=10, size=20)
    assert larger[:10] == pilot
    assert len(larger) == 20
    assert {r["id"] for r in larger}.isdisjoint({r["id"] for r in val})
    with pytest.raises(RuntimeError, match="does not start with"):
        extend_pilot(order, list(reversed(pilot)), start=10, size=20)
    with pytest.raises(RuntimeError, match="eligible"):
        extend_pilot(order, pilot, start=10, size=100)


def test_stored_problem_file_cannot_change(tmp_path):
    storage = Storage(tmp_path / "local", str(tmp_path / "remote"))
    rows = [{"id": "a"}, {"id": "b"}]
    check_unchanged(storage, "data/pilot500.jsonl", rows)  # nothing stored yet
    storage.write_text_remote("data/pilot500.jsonl", dumps_jsonl(rows))
    check_unchanged(storage, "data/pilot500.jsonl", rows)
    with pytest.raises(RuntimeError, match="would change"):
        check_unchanged(storage, "data/pilot500.jsonl", rows[::-1])


def test_zeroshot_template():
    assert build_zeroshot_prompt("x", "Problem:\n{problem}\n\nSolution:") == "Problem:\nx\n\nSolution:"


def test_problem_id_and_seed_are_stable():
    assert problem_id("  same  ") == problem_id("same")
    assert len(problem_id("same")) == 12
    assert problem_seed(1, "abc") == problem_seed(1, "abc")
    assert problem_seed(1, "abc") != problem_seed(2, "abc")
    assert 1 <= problem_seed(0, "abc") < 2**31


def test_gold_from_boxed():
    solution = fewshot_samples()[0]["solution"]
    assert gold_answer(solution) == "[2,5)"
    nested = r"answer \boxed{\frac{1}{\frac{2}{3}}}"
    assert gold_answer(nested) == r"\frac{1}{\frac{2}{3}}"


def test_splits_are_disjoint_and_deterministic():
    rows = [{"id": f"{i:04d}", "problem": f"problem {i}", "answer": "1"} for i in range(30)]
    excluded = {"problem 3", "problem 4"}
    val, pilot = choose_splits(rows, excluded, n=5, seed=0)
    again_val, again_pilot = choose_splits(rows, excluded, n=5, seed=0)
    assert [row["id"] for row in val] == [row["id"] for row in again_val]
    assert [row["id"] for row in pilot] == [row["id"] for row in again_pilot]
    assert {row["id"] for row in val}.isdisjoint({row["id"] for row in pilot})
    assert all(row["problem"] not in excluded for row in val + pilot)
    other, _ = choose_splits(rows, excluded, n=5, seed=1)
    assert [row["id"] for row in other] != [row["id"] for row in val]


def test_contamination_match():
    problem = "abcdefghij" * 10
    prefix, remainder = contamination_split(problem)
    assert prefix + remainder == problem
    assert len(prefix) == 60
    assert contamination_match(problem, remainder)
    assert contamination_match(problem, "  " + remainder[:40] + "   " + remainder[40:])
    assert not contamination_match(problem, "zz" + remainder)
    spaced = "alpha  beta gamma delta " * 8
    _, tail = contamination_split(spaced)
    collapsed = " ".join(tail.split())
    assert contamination_match(spaced, collapsed[:50])
    assert not contamination_match(spaced, "nope " + collapsed[:50])


def test_one_shot_prompt_uses_only_the_first_exemplar():
    samples = fewshot_samples()
    prompt = build_prompt("What is 1+1?", "fewshot_math1")
    assert prompt == format_exemplar(samples[0]) + "\n\nProblem:\nWhat is 1+1?\n\nSolution:"
    assert prompt.count("Final Answer: The final answer is") == 1
    assert samples[1]["problem"] not in prompt
    # The two-shot prompt starts with the one-shot exemplar block.
    assert build_prompt("What is 1+1?", "fewshot_math2").startswith(format_exemplar(samples[0]))


def test_choose_test_subset_stratified_disjoint_and_deterministic():
    from sllm.data import choose_test_subset

    subjects = ("algebra", "geometry")
    levels = ("Level 1", "Level 2")
    test_rows = []
    for i in range(100):
        prob = f"test problem {i}"
        test_rows.append(
            {
                "id": problem_id(prob),
                "problem": prob,
                "answer": str(i),
                "type": subjects[i % 2],
                "level": levels[(i // 2) % 2],
            }
        )
    # Include 10 MATH-500 rows (1 matched by whitespace-normalized text) and 2 overlapping train rows.
    math500 = [dict(r) for r in test_rows[:10]]
    math500[0]["problem"] = "test   problem 0"
    math500[0]["id"] = problem_id(math500[0]["problem"])
    excluded_rows = [test_rows[10], test_rows[11]]

    chosen, meta = choose_test_subset(
        test_rows, math500, excluded_rows=excluded_rows, excluded_problems=set(), size=40, seed=0
    )
    again, _ = choose_test_subset(
        test_rows, math500, excluded_rows=excluded_rows, excluded_problems=set(), size=40, seed=0
    )
    assert [r["id"] for r in chosen] == [r["id"] for r in again]
    assert len(chosen) == 40
    assert meta["matched_math500_removed"] == 10
    assert len(meta["overlap_excluded_ids"]) == 2
    assert {r["id"] for r in chosen}.isdisjoint({r["id"] for r in test_rows[:12]})
    # Proportional strata: ~10 per (subject, level) cell
    assert sum(meta["stratum_counts"].values()) == 40
    assert all(8 <= c <= 12 for c in meta["stratum_counts"].values())

    # Fails if a MATH-500 problem is missing from test_rows
    missing_m500 = math500 + [{"id": "deadbeef1234", "problem": "nonexistent", "answer": "0"}]
    with pytest.raises(RuntimeError, match="expected 11 MATH-500 matches"):
        choose_test_subset(test_rows, missing_m500, excluded_rows=[], excluded_problems=set(), size=40, seed=0)
