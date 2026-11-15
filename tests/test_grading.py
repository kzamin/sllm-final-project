from __future__ import annotations

from sllm.grading import extract_last_boxed, extract_pred, is_correct, normalize_answer


def test_final_answer_line_beats_boxed_and_strips_dollars():
    text = (
        r"We get \boxed{99}."
        "\nFinal Answer: The final answer is $24$. I hope it is correct."
    )
    assert extract_pred(text) == "24"
    assert is_correct(extract_pred(text), "24")


def test_frac_and_dfrac():
    assert is_correct(r"\dfrac{1}{2}", r"\frac{1}{2}")
    assert normalize_answer(r"\dfrac{1}{2}") == normalize_answer(r"\frac{1}{2}")


def test_decimal_matches_fraction():
    assert is_correct("0.5", r"\frac{1}{2}")
    assert is_correct("0.5", r"\frac12")


def test_intervals_ignore_spaces():
    assert extract_pred("The final answer is $[2,5)$. I hope it is correct.") == "[2,5)"
    assert is_correct("[2, 5)", "[2,5)")
    assert is_correct(r"\left[2,5\right)", "[2,5)")


def test_text_answers():
    assert is_correct("even", "even")
    assert not is_correct("even", "odd")


def test_nested_braces():
    text = r"Therefore \boxed{\frac{1}{\frac{2}{3}}}."
    assert extract_last_boxed(text) == r"\frac{1}{\frac{2}{3}}"
    assert extract_pred(text) == r"\frac{1}{\frac{2}{3}}"
    assert is_correct(extract_pred(text), r"\frac{1}{\frac{2}{3}}")


def test_last_boxed_wins():
    text = r"\boxed{1} then \boxed{\dfrac{3}{4}}"
    assert extract_pred(text) == r"\dfrac{3}{4}"
    assert is_correct(extract_pred(text), r"\frac{3}{4}")


def test_missing_answer():
    assert extract_pred("I am not sure.") is None
    assert extract_pred("") is None
    assert not is_correct(None, "1")
    assert not is_correct("1", None)


def test_negative_fraction_and_spacing_command():
    text = r"Final Answer: The final answer is $-\frac{2}{3}$. I hope it is correct."
    assert extract_pred(text) == r"-\frac{2}{3}"
    assert is_correct(extract_pred(text), r"-\frac{2}{3}")
    assert is_correct(r"1\!2", "12")


def test_boxed_only_when_no_final_line():
    assert extract_pred(r"The value is \boxed{16}.") == "16"
    assert is_correct("16", "16")


def test_empty_final_line_falls_through_to_box():
    text = r"\boxed{7}. Final Answer: The final answer is . I hope it is correct."
    assert extract_pred(text) == "7"
