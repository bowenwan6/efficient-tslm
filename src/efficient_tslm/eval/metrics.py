"""Metrics for EngineMT-QA.

Closed questions (stages 2-3, multiple choice): exact match of the chosen option set and
macro-F1 over options. Open questions (stages 1 and 4): corpus BLEU-4 and ROUGE-L F1 on
lower-cased words. ITFormer computes BLEU on its own tokenizer ids; we use words so that
models with different tokenizers stay comparable.
"""

from __future__ import annotations

import re

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from rouge_score import rouge_scorer
from sklearn.metrics import f1_score

_OPTION = re.compile(r"\b([a-e])\b")


def parse_options(text: str) -> frozenset[str]:
    """Option letters in an answer such as "b", "b: Fault" or "a, c"; empty if none."""
    head = text.strip().lower().split(":")[0]
    return frozenset(_OPTION.findall(head))


def closed_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    pred_sets = [parse_options(p) for p in predictions]
    ref_sets = [parse_options(r) for r in references]
    n = len(ref_sets)
    exact = sum(p == r for p, r in zip(pred_sets, ref_sets)) / n if n else 0.0
    pred_lab = ["".join(sorted(p)) or "none" for p in pred_sets]
    ref_lab = ["".join(sorted(r)) or "none" for r in ref_sets]
    labels = sorted(set(ref_lab))
    macro_f1 = f1_score(ref_lab, pred_lab, labels=labels, average="macro", zero_division=0) if n else 0.0
    invalid = sum(not p for p in pred_sets) / n if n else 0.0
    return {"accuracy": exact, "macro_f1": float(macro_f1), "invalid_rate": invalid, "n": n}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def open_metrics(predictions: list[str], references: list[str]) -> dict[str, float]:
    refs = [[_words(r)] for r in references]
    hyps = [_words(p) for p in predictions]
    bleu = corpus_bleu(refs, hyps, smoothing_function=SmoothingFunction().method1) if hyps else 0.0
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    rouge_l = [scorer.score(r, p)["rougeL"].fmeasure for p, r in zip(predictions, references)]
    return {
        "bleu4": float(bleu),
        "rougeL": float(sum(rouge_l) / len(rouge_l)) if rouge_l else 0.0,
        "n": len(references),
    }
