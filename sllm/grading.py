"""Extract a final answer and decide whether it matches the gold answer."""

from __future__ import annotations

import re


def strip_dollars(text: str) -> str:
    return text.replace("$", "").strip()


def extract_last_boxed(text: str) -> str | None:
    """Return the inside of the last ``\\boxed{...}``, matching braces."""
    if not text:
        return None
    key = r"\boxed{"
    idx = text.rfind(key)
    if idx >= 0:
        i = idx + len(key)
        depth = 1
        chars: list[str] = []
        while i < len(text):
            ch = text[i]
            if ch == "\\" and i + 1 < len(text):
                chars.append(ch)
                chars.append(text[i + 1])
                i += 2
                continue
            if ch == "{":
                depth += 1
                chars.append(ch)
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return "".join(chars)
                chars.append(ch)
            else:
                chars.append(ch)
            i += 1
        return None
    spaced = r"\boxed "
    idx = text.rfind(spaced)
    if idx < 0:
        return None
    rest = text[idx + len(spaced) :]
    token = rest.split("$", 1)[0].split("\n", 1)[0].strip()
    return token or None


def extract_pred(text: str) -> str | None:
    """Pull the model's answer out of a completion.

    Order: the span after "The final answer is" up to ". I hope", then the
    last boxed expression, then nothing.
    """
    if not text:
        return None
    marker = "The final answer is"
    idx = text.rfind(marker)
    if idx >= 0:
        rest = text[idx + len(marker) :]
        end = rest.find(". I hope")
        if end >= 0:
            cleaned = strip_dollars(rest[:end])
            if cleaned:
                return cleaned
    boxed = extract_last_boxed(text)
    if boxed is not None:
        cleaned = strip_dollars(boxed)
        if cleaned:
            return cleaned
    return None


def normalize_answer(text: str) -> str:
    value = text.strip()
    value = value.replace(r"\left", "").replace(r"\right", "")
    value = value.replace(r"\!", "")
    value = value.replace(r"\dfrac", r"\frac")
    value = re.sub(r"\s+", "", value)
    return value


def _wrap_math(text: str) -> str:
    value = text.strip()
    if len(value) >= 2 and value.startswith("$") and value.endswith("$"):
        return value
    return f"${value}$"


def _symbolic_equal(pred: str, gold: str) -> bool:
    try:
        from math_verify import parse, verify
    except ImportError:
        return False
    try:
        return bool(verify(parse(_wrap_math(gold)), parse(_wrap_math(pred))))
    except Exception:
        return False


def is_correct(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    if _symbolic_equal(pred, gold):
        return True
    return normalize_answer(pred) == normalize_answer(gold)
