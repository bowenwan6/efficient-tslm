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

# Remove a prior answer too; an empty submission must not reuse stale output.
answer.unlink(missing_ok=True)
PY
