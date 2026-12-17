"""Compare computed-v3 question content and order independently of file metadata."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def compare_banks(local_path: Path, teammate_path: Path) -> dict:
    files = [local_path.read_bytes(), teammate_path.read_bytes()]
    left, right = map(json.loads, files)
    differences = {}
    for split in ("train", "test"):
        lhs, rhs = left[split], right[split]
        counts = [Counter(json.dumps(question, sort_keys=True) for question in rows) for rows in (lhs, rhs)]
        differences[split] = {
            "counts": [len(lhs), len(rhs)],
            "same_content": counts[0] == counts[1],
            "same_order": lhs == rhs,
        }
    return {
        "sha256": [hashlib.sha256(data).hexdigest() for data in files],
        "same_bank": left["bank"] == right["bank"],
        "same_windows": left["windows"] == right["windows"],
        "questions": differences,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("teammate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare_banks(args.local, args.teammate), indent=2))
