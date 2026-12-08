"""Summarize paired option flips, damage and rescues for cycle_masks.py output."""
import csv
import json
import re
import sys
from pathlib import Path


def options(text):
    return frozenset(re.findall(r"\b([a-e])\b", text.strip().lower().split(":")[0]))


rows = [json.loads(x) for x in Path(sys.argv[1]).read_text().splitlines()]
writer = csv.writer(sys.stdout)
writer.writerow(["mask", "questions", "correct", "option_flips", "lost_correct", "rescued", "delta_pp"])
for key in rows[0]["pred"]:
    correct = flips = lost = rescued = 0
    for row in rows:
        ref, base, pred = map(options, [row["ref"], row["pred"]["dense"], row["pred"][key]])
        correct += pred == ref
        flips += pred != base
        lost += base == ref and pred != ref
        rescued += base != ref and pred == ref
    writer.writerow([key, len(rows), correct, flips, lost, rescued, round(100*(rescued-lost)/len(rows),2)])
