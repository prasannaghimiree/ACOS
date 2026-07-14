"""
stage 3 - splits GEN-SCL-NAT scores into EAEO / EAIO / IAEO / IAIO.

metric code is just copied from before, dont touch:
  metrics.prf1  -> micro P/R/F1 (exact match)
  implicit_split.implicit_breakdown / bucket_of -> the EA/IA x EO/IO buckets

does NOT run the model again. it only reads the gold/pred quads the official
metric already gave us. either straight from evaluate() (report_from_lists) or
from results-<dataset>.json after its been dumped (load_quads / cli).

quick notes about the format mismatch:
- official extract_spans_para gives [category, aspect, sentiment, opinion],
  but bucket_of wants (aspect, category, opinion, sentiment). so we flip.
- implicit aspect comes out as "it" and implicit opinion as "NULL" in the
  official code. so rename "it"/"null" aspect -> "NULL", otherwise bucket_of
  wont see it as implicit. we do this for gold AND pred so f1 doesnt change
  (check at the bottom proves this)
- dedupe each sentence. official compute_f1_scores uses set() anyway so this
  just matches that. only affects input, prf1 untouched.
"""

import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from metrics import prf1  
from implicit_split import implicit_breakdown, BUCKETS 


def to_key(q):
    """Official [category, aspect, sentiment, opinion] -> (aspect, category, opinion, sentiment)."""
    category, aspect, sentiment, opinion = (list(q) + ["", "", "", ""])[:4]
    if str(aspect).strip().lower() in ("it", "null"):
        aspect = "NULL"
    return (aspect, category, opinion, sentiment)


def _dedupe(keys):
    seen, out = set(), []
    for k in keys:
        if k not in seen:
            seen.add(k)
            out.append(k)
    return out


def _prep(pred_lists, gold_lists):
    pred = [_dedupe([to_key(q) for q in s]) for s in pred_lists]
    gold = [_dedupe([to_key(q) for q in s]) for s in gold_lists]
    return pred, gold


def _print_table(res):
    print(f"\n{'subset':10s} {'P':>8} {'R':>8} {'F1':>8} {'support':>9}")
    print("-" * 48)
    for b in BUCKETS:
        m = res[b]
        print(f"{b:10s} {m['precision']*100:8.2f} {m['recall']*100:8.2f} "
              f"{m['f1']*100:8.2f} {m['n_gold']:9d}")
    o = res["Overall"]
    print("-" * 48)
    print(f"{'Overall':10s} {o['precision']*100:8.2f} {o['recall']*100:8.2f} "
          f"{o['f1']*100:8.2f} {o['n_gold']:9d}")


def _check(res, official):
    o = res["Overall"]
    sup = sum(res[b]["n_gold"] for b in BUCKETS)
    print("\n[consistency check]")
    print(f"  sum of subset support        = {sup}   (overall gold = {o['n_gold']})")
    off_f1 = (official or {}).get("f1")
    if off_f1 is None:
        print("  (no official F1 in source to compare against)")
        return True
    print(f"  ported overall F1            = {o['f1']*100:.4f}")
    print(f"  official overall F1 (source) = {off_f1*100:.4f}")
    ok = abs(o["f1"] - off_f1) < 1e-6 and sup == o["n_gold"]
    print(f"  MATCH: {ok}")
    if not ok:
        print("  [FAIL] bucketing/parse drift -- fix before proceeding")
    else:
        print("  [OK] subset micro-average reproduces the official overall")
    return ok


def report_from_lists(pred_lists, gold_lists, official=None):
    """print the 4 subset table + the check. 
     returns (result_dict, ok)"""
    pred, gold = _prep(pred_lists, gold_lists)
    res = implicit_breakdown(pred, gold)
    _print_table(res)
    ok = _check(res, official)
    return res, ok


def load_quads(results_json):
    data = json.load(open(results_json, encoding="utf-8"))
    exs = data["examples"]
    pred = [ex["labels_pred"] for ex in exs]
    gold = [ex["labels_correct"] for ex in exs]
    return pred, gold, data.get("performance_metrics", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="the results-<dataset>.json that evaluate() writes")
    ap.add_argument("--out", default="", help="optional, dump breakdown json here")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    pred, gold, official = load_quads(args.results)
    res, ok = report_from_lists(pred, gold, official)
    if args.out:
        json.dump({"breakdown": res, "official": official, "consistent": ok},
                  open(args.out, "w"), indent=2)
        print(f"\nsaved -> {args.out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
