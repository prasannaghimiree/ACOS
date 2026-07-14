"""
Phase 1 — Exact-match quadruple metrics (micro-averaged P / R / F1).

A predicted quadruple counts as correct ONLY if all four elements
(aspect, category, opinion, sentiment) exactly match a gold quadruple.
This is the standard, non-negotiable ACOS metric (Cai et al. 2021).

Quadruples are compared via their canonical key:
    (aspect.lower(), category.upper(), opinion.lower(), sentiment.lower())
Implicit slots are the literal string "NULL" and match like any other token.

Matching is multiset-aware: a single gold quad can satisfy at most one
prediction (and vice-versa), so duplicate predictions do not inflate the score.
"""

from collections import Counter
from typing import List, Tuple

QuadKey = Tuple[str, str, str, str]


def _count_matches(pred: List[QuadKey], gold: List[QuadKey]) -> int:
    """Number of true positives, respecting multiplicity."""
    pred_c, gold_c = Counter(pred), Counter(gold)
    return sum((pred_c & gold_c).values())


def prf1(pred_lists: List[List[QuadKey]], gold_lists: List[List[QuadKey]]) -> dict:
    """
    Micro-averaged precision / recall / F1 over a corpus.

    pred_lists[i] / gold_lists[i] are the predicted / gold quad keys for
    sentence i.
    """
    assert len(pred_lists) == len(gold_lists), "pred/gold length mismatch"

    tp = n_pred = n_gold = 0
    for pred, gold in zip(pred_lists, gold_lists):
        tp += _count_matches(pred, gold)
        n_pred += len(pred)
        n_gold += len(gold)

    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "n_pred": n_pred,
        "n_gold": n_gold,
    }


def format_prf1(name: str, m: dict) -> str:
    return (
        f"{name:18s} P={m['precision']*100:5.2f}  R={m['recall']*100:5.2f}  "
        f"F1={m['f1']*100:5.2f}  (tp={m['tp']}, pred={m['n_pred']}, gold={m['n_gold']})"
    )


if __name__ == "__main__":
    # Tiny self-test
    gold = [[("food", "FOOD#QUALITY", "lousy", "negative"),
             ("food", "FOOD#QUALITY", "too sweet", "negative")]]
    pred_perfect = [list(gold[0])]
    pred_half = [[("food", "FOOD#QUALITY", "lousy", "negative")]]
    print("perfect:", format_prf1("perfect", prf1(pred_perfect, gold)))
    print("half   :", format_prf1("half", prf1(pred_half, gold)))
    assert abs(prf1(pred_perfect, gold)["f1"] - 1.0) < 1e-9
    assert abs(prf1(pred_half, gold)["f1"] - (2 * 1 * 0.5 / 1.5)) < 1e-9
    print("metrics self-test passed.")
