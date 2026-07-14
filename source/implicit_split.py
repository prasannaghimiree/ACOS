"""
Splits gold/predicted quads into the four implicit/explicit buckets
(EAEO / EAIO / IAEO / IAIO), based on whether aspect and opinion are
literally "NULL" or not, then reports exact-match P/R/F1 per bucket.

    EAEO = explicit aspect, explicit opinion
    EAIO = explicit aspect, implicit opinion
    IAEO = implicit aspect, explicit opinion
    IAIO = implicit aspect, implicit opinion

a predicted quad gets bucketed by its own aspect/opinion implicit-ness and
scored against gold quads from that same bucket, so it only counts as a hit
if it matches AND lands in the right bucket (which just falls out naturally
since the bucket is a function of the quad).
"""

from typing import List
from metrics import prf1, QuadKey, format_prf1

NULL = "NULL"
BUCKETS = ["EAEO", "EAIO", "IAEO", "IAIO"]


def bucket_of(key: QuadKey) -> str:
    aspect, _category, opinion, _sentiment = key
    a_implicit = aspect.lower() == NULL.lower()
    o_implicit = opinion.lower() == NULL.lower()
    a = "IA" if a_implicit else "EA"
    o = "IO" if o_implicit else "EO"
    return a + o


def split_by_bucket(quad_lists: List[List[QuadKey]]):
    """Return {bucket: list-of-lists} preserving per-sentence grouping."""
    out = {b: [[] for _ in quad_lists] for b in BUCKETS}
    for i, quads in enumerate(quad_lists):
        for key in quads:
            out[bucket_of(key)][i].append(key)
    return out


def implicit_breakdown(pred_lists: List[List[QuadKey]],
                       gold_lists: List[List[QuadKey]]) -> dict:
    """Compute P/R/F1 for each implicit/explicit bucket plus overall."""
    pred_b = split_by_bucket(pred_lists)
    gold_b = split_by_bucket(gold_lists)

    result = {}
    for b in BUCKETS:
        result[b] = prf1(pred_b[b], gold_b[b])
    result["Overall"] = prf1(pred_lists, gold_lists)
    return result


def format_breakdown(result: dict) -> str:
    lines = ["Implicit/Explicit breakdown (exact-match F1):"]
    for b in BUCKETS + ["Overall"]:
        m = result[b]
        lines.append("  " + format_prf1(b, m))
    return "\n".join(lines)


if __name__ == "__main__":
    gold = [[
        ("food", "FOOD#QUALITY", "lousy", "negative"),       # EAEO
        (NULL, "SERVICE#GENERAL", "rude", "negative"),        # IAEO
        ("food", "FOOD#QUALITY", NULL, "positive"),           # EAIO
        (NULL, "RESTAURANT#GENERAL", NULL, "neutral"),        # IAIO
    ]]
    pred = [[
        ("food", "FOOD#QUALITY", "lousy", "negative"),        # correct EAEO
        (NULL, "SERVICE#GENERAL", "rude", "negative"),        # correct IAEO
    ]]
    res = implicit_breakdown(pred, gold)
    print(format_breakdown(res))
    assert res["EAEO"]["tp"] == 1 and res["IAEO"]["tp"] == 1
    assert res["EAIO"]["tp"] == 0 and res["IAIO"]["tp"] == 0
    assert res["Overall"]["n_gold"] == 4
    print("implicit_split self-test passed.")