#!/usr/bin/env python3
"""Grade three-field channel, cause and action answers with the standard library.

The continuous accuracy reward is the mean of three exact field matches. The
all_correct reward is 1 only when all three fields match. This file is copied
into each diagnosis task's private tests/ folder.
"""

import argparse
import json
from pathlib import Path


SCORING_METHOD = "diagnosis_cca_v1"
ALLOWED = {
    "anomalous_channel": frozenset(("vibration", "temperature", "both", "none")),
    "cause_choice": frozenset("ABCDEFGH"),
    "action_choice": frozenset("ABCDEFGH"),
}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
    )


def check_answer(value):
    """Validate the exact public answer contract without changing strings."""
    if not isinstance(value, dict) or set(value) != set(ALLOWED):
        raise ValueError("The answer must be an object containing exactly the three requested fields")
    for field, choices in ALLOWED.items():
        actual = value[field]
        if not isinstance(actual, str) or actual not in choices:
            raise ValueError(f"Invalid category for {field}")
    return value


def settings(meta):
    """Validate private evaluation settings."""
    if not isinstance(meta, dict) or set(meta) != {"scoring_method"}:
        raise ValueError("scenario_meta.json must contain only the scoring method")
    if meta["scoring_method"] != SCORING_METHOD:
        raise ValueError(f"scoring_method must be {SCORING_METHOD}")


def grade(answer, gold, meta, answer_error=None):
    """Return continuous accuracy, binary acceptance and private diagnostics.

    Bad private fixtures raise an infrastructure error. An invalid submission
    earns zero for the complete answer, rather than passing on partial syntax.
    """
    expected = check_answer(gold)
    settings(meta)
    format_error = answer_error
    matches = {field: False for field in ALLOWED}
    if format_error is None:
        try:
            submitted = check_answer(answer)
            matches = {field: submitted[field] == expected[field] for field in ALLOWED}
        except (ValueError, TypeError, OverflowError) as exc:
            format_error = str(exc)
    correct = sum(matches.values())
    overall = correct / len(ALLOWED)
    passed = format_error is None and correct == len(ALLOWED)
    rewards = {"accuracy": overall, "all_correct": int(passed)}
    report = {
        "rewards": rewards,
        "scoring_method": SCORING_METHOD,
        "valid_answer": format_error is None,
        "format_error": format_error,
        "field_matches": matches,
        "fields_correct": correct,
        "fields_total": len(ALLOWED),
        "overall": overall,
        "passed": bool(passed),
    }
    return rewards, report


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer", type=Path, default=Path("/work/answer.json"))
    parser.add_argument("--expected", type=Path, default=here / "ground_truth.json")
    parser.add_argument("--meta", type=Path, default=here / "scenario_meta.json")
    parser.add_argument("--output-dir", type=Path, default=Path("/logs/verifier"))
    args = parser.parse_args()
    gold = check_answer(read_json(args.expected))
    meta = read_json(args.meta)
    settings(meta)
    answer_error = None
    try:
        answer = read_json(args.answer)
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        answer = None
        answer_error = f"Cannot read a valid JSON answer: {type(exc).__name__}"
    rewards, report = grade(answer, gold, meta, answer_error)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("reward.json", rewards), ("grading.json", report)):
        (args.output_dir / name).write_text(
            json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(rewards, allow_nan=False))


if __name__ == "__main__":
    main()
