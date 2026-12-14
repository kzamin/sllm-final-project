"""MATH problems, ids, splits, and the Minerva 4-shot prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
from pathlib import Path

from sllm.config import load_config, setup_logging, zeroshot_template
from sllm.grading import extract_last_boxed, strip_dollars
from sllm.storage import Storage

logger = logging.getLogger(__name__)

SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)

_FEWSHOT_PATH = Path(__file__).with_name("minerva_fewshot.json")
_FINAL_MARKER = "\nFinal Answer: The final answer is "
_FINAL_SUFFIX = ". I hope it is correct."


def problem_id(problem_text: str) -> str:
    return hashlib.sha1(problem_text.strip().encode("utf-8")).hexdigest()[:12]


def problem_seed(job_seed: int, problem_id_value: str) -> int:
    """Seed for one problem, derived only from the job seed and the problem id."""
    digest = hashlib.sha256(f"{job_seed}:{problem_id_value}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1) + 1


def fewshot_samples() -> list[dict]:
    return json.loads(_FEWSHOT_PATH.read_text(encoding="utf-8"))


def exemplar_problems() -> set[str]:
    return {sample["problem"].strip() for sample in fewshot_samples()}


def format_exemplar(sample: dict) -> str:
    """Render one Minerva exemplar.

    The copied solution already ends with the Final Answer line. The pieces
    are split and reassembled so that line is not written twice.
    """
    solution = sample["solution"]
    if _FINAL_MARKER not in solution or not solution.endswith(_FINAL_SUFFIX):
        raise ValueError("Minerva exemplar is not in the expected form")
    body, rest = solution.split(_FINAL_MARKER, 1)
    answer = rest[: -len(_FINAL_SUFFIX)]
    rebuilt = (
        f"Problem:\n{sample['problem']}\n\nSolution:\n{body}\n"
        f"Final Answer: The final answer is {answer}. I hope it is correct."
    )
    expected = f"Problem:\n{sample['problem']}\n\nSolution:\n{solution}"
    if rebuilt != expected:
        raise ValueError("exemplar formatting drifted from the Minerva text")
    return expected


def build_fewshot_prompt(problem: str, shots: int | None = None) -> str:
    """Prompt with the first ``shots`` Minerva exemplars (all four by default)."""
    blocks = [format_exemplar(sample) for sample in fewshot_samples()[:shots]]
    return "\n\n".join(blocks) + f"\n\nProblem:\n{problem}\n\nSolution:"


def build_zeroshot_prompt(problem: str, template: str) -> str:
    return template.format(problem=problem)


def collapse_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def contamination_split(problem: str) -> tuple[str, str]:
    cut = int(len(problem) * 0.6)
    return problem[:cut], problem[cut:]


def contamination_match(problem: str, continuation: str) -> bool:
    """True when the continuation starts with the first 50 collapsed chars of the held-out tail."""
    _, remainder = contamination_split(problem)
    prefix = collapse_ws(remainder)[:50]
    if not prefix:
        return False
    return collapse_ws(continuation).startswith(prefix)


def build_prompt(problem: str, kind: str, template: str | None = None) -> str:
    if kind == "fewshot_math":
        return build_fewshot_prompt(problem)
    if kind == "fewshot_math1":
        return build_fewshot_prompt(problem, shots=1)
    if kind == "fewshot_math2":
        return build_fewshot_prompt(problem, shots=2)
    if kind == "zeroshot":
        if template is None:
            raise ValueError("zeroshot prompt needs a template")
        return build_zeroshot_prompt(problem, template)
    if kind == "contamination":
        return contamination_split(problem)[0]
    raise ValueError(f"unknown prompt kind {kind}")


def gold_answer(solution: str, fallback: str | None = None) -> str | None:
    boxed = extract_last_boxed(solution or "")
    if boxed:
        cleaned = strip_dollars(boxed)
        return cleaned or None
    if fallback:
        cleaned = strip_dollars(str(fallback))
        return cleaned or None
    return None


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dumps_jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def row_from_doc(doc: dict) -> dict:
    problem = doc["problem"]
    answer = gold_answer(doc.get("solution") or "", doc.get("answer"))
    level = doc.get("level", "")
    kind = doc.get("type") or doc.get("subject") or ""
    return {
        "id": problem_id(problem),
        "problem": problem,
        "answer": answer,
        "level": level,
        "type": kind,
    }


def eligible_order(train_rows: list[dict], excluded_problems: set[str], seed: int = 0) -> list[dict]:
    """The fixed shuffled order that every train split is cut from."""
    eligible = [row for row in train_rows if row["problem"].strip() not in excluded_problems]
    eligible.sort(key=lambda row: row["id"])
    rng = random.Random(seed)
    rng.shuffle(eligible)
    return eligible


def choose_splits(
    train_rows: list[dict],
    excluded_problems: set[str],
    n: int = 500,
    seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    eligible = eligible_order(train_rows, excluded_problems, seed)
    if len(eligible) < 2 * n:
        raise RuntimeError(f"need {2 * n} train problems after exclusions, found {len(eligible)}")
    return eligible[:n], eligible[n : 2 * n]


def extend_pilot(order: list[dict], pilot: list[dict], start: int = 500, size: int = 1000) -> list[dict]:
    """A larger pilot file whose first rows are exactly ``pilot``."""
    larger = order[start : start + size]
    if len(larger) != size:
        raise RuntimeError(f"need {start + size} eligible train problems, found {len(order)}")
    if [row["id"] for row in larger[: len(pilot)]] != [row["id"] for row in pilot]:
        raise RuntimeError(f"pilot{size} does not start with pilot{len(pilot)}")
    if len({row["id"] for row in larger}) != size:
        raise RuntimeError(f"pilot{size} ids are not unique")
    return larger


def check_unchanged(storage: Storage, rel: str, rows: list[dict]) -> None:
    """Refuse to replace a stored problem file that cached samples point into."""
    if not storage.exists(rel):
        return
    storage.pull(rel)
    if [row["id"] for row in read_jsonl(storage.local_path(rel))] != [row["id"] for row in rows]:
        raise RuntimeError(f"{rel} would change; cached sample pools depend on it")


def _load_split(name: str, config: str | None, split: str):
    from datasets import load_dataset

    if config is None:
        return load_dataset(name, split=split)
    return load_dataset(name, config, split=split)


def load_math_train() -> list[dict]:
    rows = []
    for subject in SUBJECTS:
        logger.info("loading hendrycks_math %s", subject)
        dataset = _load_split("EleutherAI/hendrycks_math", subject, "train")
        for doc in dataset:
            rows.append(row_from_doc(doc))
    return rows


def load_math_test() -> list[dict]:
    rows = []
    for subject in SUBJECTS:
        logger.info("loading hendrycks_math %s test", subject)
        dataset = _load_split("EleutherAI/hendrycks_math", subject, "test")
        for doc in dataset:
            rows.append(row_from_doc(doc))
    return rows


def choose_test_subset(
    test_rows: list[dict],
    math500_rows: list[dict],
    excluded_rows: list[dict],
    excluded_problems: set[str],
    size: int = 2000,
    seed: int = 0,
) -> tuple[list[dict], dict]:
    """Stratified subset of MATH test problems disjoint from MATH-500, train/val splits, and exemplars.

    Removes exact MATH-500 matches (asserting all len(math500_rows) are matched), excludes any
    problem overlapping ``excluded_rows`` or ``excluded_problems`` by id or collapsed text, then
    samples ``size`` problems proportionally across (type, level) strata using largest-remainder
    rounding. Deterministic for a given ``seed``.
    """
    from collections import defaultdict

    dropped_missing = [row["id"] for row in test_rows if not row.get("answer")]
    with_answers = [row for row in test_rows if row.get("answer")]

    # Deduplicate test rows by id (defensive; Hendrycks MATH test ids are unique).
    unique_by_id: dict[str, dict] = {}
    for row in with_answers:
        unique_by_id.setdefault(row["id"], row)
    dedup_test = sorted(unique_by_id.values(), key=lambda r: r["id"])

    math500_ids = {row["id"] for row in math500_rows}
    math500_norm = {collapse_ws(row["problem"]) for row in math500_rows}
    matched_m500 = [
        row for row in dedup_test
        if row["id"] in math500_ids or collapse_ws(row["problem"]) in math500_norm
    ]
    if len(matched_m500) != len(math500_rows):
        raise RuntimeError(
            f"expected {len(math500_rows)} MATH-500 matches in MATH test, found {len(matched_m500)}"
        )
    matched_m500_ids = {row["id"] for row in matched_m500}

    excl_ids = {row["id"] for row in excluded_rows} | {problem_id(text) for text in excluded_problems}
    excl_norm = {collapse_ws(row["problem"]) for row in excluded_rows} | {
        collapse_ws(text) for text in excluded_problems
    }

    eligible: list[dict] = []
    overlap_excluded: list[str] = []
    for row in dedup_test:
        if row["id"] in matched_m500_ids:
            continue
        if row["id"] in excl_ids or collapse_ws(row["problem"]) in excl_norm:
            overlap_excluded.append(row["id"])
            continue
        eligible.append(row)

    if len(eligible) < size:
        raise RuntimeError(f"need {size} eligible MATH test problems, found {len(eligible)}")

    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in eligible:
        strata[(str(row.get("type", "")), str(row.get("level", "")))].append(row)

    total = len(eligible)
    quotas: dict[tuple[str, str], int] = {}
    remainders: list[tuple[float, tuple[str, str]]] = []
    for key in sorted(strata):
        exact = size * len(strata[key]) / total
        base = int(exact)
        quotas[key] = base
        remainders.append((exact - base, key))
    leftover = size - sum(quotas.values())
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, key in remainders[:leftover]:
        quotas[key] += 1

    rng = random.Random(seed)
    chosen: list[dict] = []
    stratum_counts: dict[str, int] = {}
    for key in sorted(strata):
        pool = sorted(strata[key], key=lambda r: r["id"])
        rng.shuffle(pool)
        picked = pool[: quotas[key]]
        chosen.extend(picked)
        stratum_counts[f"{key[0]}|{key[1]}"] = len(picked)

    rng.shuffle(chosen)

    chosen_ids = {row["id"] for row in chosen}
    chosen_norm = {collapse_ws(row["problem"]) for row in chosen}
    if len(chosen) != size or len(chosen_ids) != size:
        raise RuntimeError(f"test subset size/uniqueness mismatch: {len(chosen)} / {len(chosen_ids)}")
    if chosen_ids & math500_ids or chosen_norm & math500_norm:
        raise RuntimeError("chosen test subset overlaps MATH-500")
    if chosen_ids & excl_ids or chosen_norm & excl_norm:
        raise RuntimeError("chosen test subset overlaps train/val splits or exemplars")

    meta = {
        "seed": seed,
        "size": size,
        "source_test_total": len(test_rows),
        "dropped_missing_answer": dropped_missing,
        "matched_math500_removed": len(matched_m500),
        "overlap_excluded_ids": sorted(overlap_excluded),
        "eligible_pool_size": len(eligible),
        "stratum_counts": stratum_counts,
        "ids": [row["id"] for row in chosen],
    }
    return chosen, meta


def load_math500() -> list[dict]:
    logger.info("loading MATH-500")
    try:
        dataset = _load_split("HuggingFaceH4/MATH-500", None, "test")
    except Exception:
        logger.info("MATH-500 has no test split; trying train")
        dataset = _load_split("HuggingFaceH4/MATH-500", None, "train")
    return [row_from_doc(doc) for doc in dataset]


def _require_answers(name: str, rows: list[dict]) -> None:
    missing = [row["id"] for row in rows if not row.get("answer")]
    if missing:
        raise RuntimeError(f"{name} has {len(missing)} rows without a gold answer, e.g. {missing[:5]}")


def _write_rows(storage: Storage, rel: str, rows: list[dict]) -> None:
    storage.atomic_write(storage.local_path(rel), dumps_jsonl(rows))
    storage.push(rel)


def prepare(cfg: dict) -> None:
    storage = Storage(cfg["local"], cfg["remote"])
    storage.local.mkdir(parents=True, exist_ok=True)
    math500 = load_math500()
    train = load_math_train()
    _require_answers("math500", math500)
    # Two Hendrycks train solutions contain an empty \\boxed{}, so there is
    # nothing to grade. Drop them instead of inventing an answer.
    dropped = [row["id"] for row in train if not row.get("answer")]
    if dropped:
        logger.warning("dropping %d train problems with no gold answer: %s", len(dropped), dropped)
        train = [row for row in train if row.get("answer")]
    _require_answers("math train", train)
    if len(math500) != 500:
        raise RuntimeError(f"MATH-500 has {len(math500)} rows, expected 500")
    excluded = exemplar_problems()
    val, pilot = choose_splits(train, excluded, n=500, seed=0)
    _require_answers("val500", val)
    _require_answers("pilot500", pilot)
    val_ids = {row["id"] for row in val}
    pilot_ids = {row["id"] for row in pilot}
    if val_ids & pilot_ids:
        raise RuntimeError("pilot500 and val500 overlap")
    if len(val_ids) != 500 or len(pilot_ids) != 500:
        raise RuntimeError("split ids are not unique")
    exemplar_ids = {problem_id(text) for text in excluded}
    if (val_ids | pilot_ids) & exemplar_ids:
        raise RuntimeError("a split contains a few-shot exemplar")
    again_val, again_pilot = choose_splits(train, excluded, n=500, seed=0)
    if [row["id"] for row in again_val] != [row["id"] for row in val]:
        raise RuntimeError("val500 is not deterministic")
    if [row["id"] for row in again_pilot] != [row["id"] for row in pilot]:
        raise RuntimeError("pilot500 is not deterministic")

    pilot1000 = extend_pilot(eligible_order(train, excluded, seed=0), pilot)
    _require_answers("pilot1000", pilot1000)
    pilot1000_ids = {row["id"] for row in pilot1000}
    if pilot1000_ids & val_ids or pilot1000_ids & exemplar_ids:
        raise RuntimeError("pilot1000 overlaps val500 or the few-shot exemplars")
    check_unchanged(storage, "data/pilot500.jsonl", pilot)
    check_unchanged(storage, "data/pilot1000.jsonl", pilot1000)

    _write_rows(storage, "data/math500.jsonl", math500)
    _write_rows(storage, "data/val500.jsonl", val)
    _write_rows(storage, "data/pilot500.jsonl", pilot)
    _write_rows(storage, "data/pilot1000.jsonl", pilot1000)
    splits = {
        "seed": 0,
        "excluded_exemplar_ids": sorted(exemplar_ids),
        "dropped_missing_answer": dropped,
        "val500": [row["id"] for row in val],
        "pilot500": [row["id"] for row in pilot],
        "pilot1000": [row["id"] for row in pilot1000],
    }
    storage.write_text_remote("data/splits.json", json.dumps(splits, indent=2) + "\n")
    logger.info(
        "wrote math500=%d val500=%d pilot500=%d pilot1000=%d",
        len(math500), len(val), len(pilot), len(pilot1000),
    )

    extra_cfg = cfg.get("math_test_extra")
    if extra_cfg:
        rel = str(extra_cfg["rel"])
        size = int(extra_cfg["size"])
        seed = int(extra_cfg.get("seed", 0))
        test_rows = load_math_test()
        extra_rows, meta = choose_test_subset(
            test_rows,
            math500,
            excluded_rows=val + pilot1000,
            excluded_problems=excluded,
            size=size,
            seed=seed,
        )
        _require_answers(rel, extra_rows)
        check_unchanged(storage, rel, extra_rows)
        _write_rows(storage, rel, extra_rows)
        combined_rel = extra_cfg.get("combined_rel")
        if combined_rel:
            combined = math500 + extra_rows
            check_unchanged(storage, str(combined_rel), combined)
            _write_rows(storage, str(combined_rel), combined)
        splits_rel = str(extra_cfg.get("splits_rel", "data/math2500_splits.json"))
        storage.write_text_remote(splits_rel, json.dumps(meta, indent=2) + "\n")
        logger.info("wrote %s=%d (eligible=%d, overlap_excluded=%d)",
                    rel, len(extra_rows), meta["eligible_pool_size"], len(meta["overlap_excluded_ids"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build MATH-500, pilot500, pilot1000, and val500")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg["local"], "data")
    prepare(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
