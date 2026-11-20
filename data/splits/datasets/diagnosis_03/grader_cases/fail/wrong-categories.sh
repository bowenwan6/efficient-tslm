#!/bin/sh
set -eu
# Private grader case: this script replaces the reference solution in a test trial.
python3 - <<'PY'
import json
import os
from pathlib import Path

solution = Path(os.environ.get("ASSETOPSBENCH_CASE_SOLUTION_DIR", "/solution"))
work = Path(os.environ.get("ASSETOPSBENCH_CASE_WORK_DIR", "/work"))
work.mkdir(parents=True, exist_ok=True)
answer = work / "answer.json"
gold = json.loads((solution / "answer.json").read_text(encoding="utf-8"))

# A single wrong field earns legitimate partial credit. Change all three.
choices = {
    "anomalous_channel": ("vibration", "temperature", "both", "none"),
    "cause_choice": tuple("ABCDEFGH"),
    "action_choice": tuple("ABCDEFGH"),
}
for field, alternatives in choices.items():
    gold[field] = next(value for value in alternatives if value != gold[field])
answer.write_text(json.dumps(gold, allow_nan=False) + "\n", encoding="utf-8")
PY
