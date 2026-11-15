from __future__ import annotations

from sllm.data import (
    build_fewshot_prompt,
    build_zeroshot_prompt,
    choose_splits,
    contamination_match,
    contamination_split,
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
