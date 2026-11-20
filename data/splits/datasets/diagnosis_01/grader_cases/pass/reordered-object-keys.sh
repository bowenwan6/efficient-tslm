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

def reordered(value):
    if isinstance(value, dict):
        return {key: reordered(value[key]) for key in reversed(value)}
    if isinstance(value, list):
        return [reordered(item) for item in value]
    return value

answer.write_text(json.dumps(reordered(gold), allow_nan=False) + "\n", encoding="utf-8")
PY
