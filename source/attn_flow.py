"""
Attention-flow comparison for the faithful GEN-SCL-NAT base (Table 5 style).

For IMPLICIT vs EXPLICIT test cases, measure how much attention mass lands on the
aspect / opinion / context tokens of the encoder input, for up to three flows:

  * GEN-SCL cross-attn : decoder->encoder cross-attention at the slot-generation steps
                         (the "it"/"NULL" step for an implicit slot, else the term step).
                         Available for BOTH the baseline and the custom checkpoint.
  * custom alpha       : the custom head's attention distribution (custom checkpoint only).

Reuses the user's verified `masses()` convention (special tokens excluded via the "ignore"
group, then row-renormalised over sentence tokens). Run once per checkpoint; the baseline run
yields the GEN-SCL cross-attn rows, the custom run yields custom cross-attn + custom alpha rows.

Usage (pinned env):
  /content/venv310/bin/python source/attn_flow.py --checkpoint <output_dir> --dataset acos_restaurant_data
"""

import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from transformers import T5ForConditionalGeneration, T5TokenizerFast   # noqa: E402
from custom_attn import CustomImplicitAttention                        # noqa: E402
from data_utils import read_line_examples_from_file                    # noqa: E402
from generate_data import get_gen_scl_nat_data                         # noqa: E402

GROUPS = ["aspect", "opinion", "context"]


def masses(row, groups):
    """Attention mass per group, renormalised over non-ignored (sentence) tokens.
    Uses the same attention-mass convention as our other attention-analysis utilities."""
    m = {g: 0.0 for g in GROUPS}
    tot = 0.0
    for a, g in zip(row, groups):
        if g == "ignore":
            continue
        m[g] += float(a); tot += float(a)
    if tot > 0:
        for g in GROUPS:
            m[g] /= tot
    return m


def first_char_span(text, term):
    i = text.find(term)
    return (i, i + len(term)) if (term and i >= 0) else None


def build_groups(sent_str, offsets, asp_terms, opn_terms):
    """Label each encoder token aspect/opinion/context; special tokens (0-width) -> ignore."""
    asp_spans = [s for s in (first_char_span(sent_str, t) for t in asp_terms) if s]
    opn_spans = [s for s in (first_char_span(sent_str, t) for t in opn_terms) if s]

    def overlaps(tok_span, spans):
        s, e = tok_span
        return any(not (e <= ss or s >= ee) for ss, ee in spans)

    groups = []
    for (s, e) in offsets:
        if s == e:                       # special token (</s>, pad)
            groups.append("ignore")
        elif overlaps((s, e), asp_spans):
            groups.append("aspect")
        elif overlaps((s, e), opn_spans):
            groups.append("opinion")
        else:
            groups.append("context")
    return groups


def first_piece(tok, surface):
    ids = tok(surface, add_special_tokens=False)["input_ids"]
    pieces = tok.convert_ids_to_tokens(ids)
    return pieces[0] if pieces else None


def step_for(tgt_toks, piece):
    return next((i for i, t in enumerate(tgt_toks) if t == piece), None)


@torch.no_grad()
def example_flows(model, head, tok, words, label, layer, device):
    """Return {'case', 'cross': masses or None, 'alpha': masses or None} for one example."""
    sent_str = " ".join(words)
    enc = tok(sent_str, return_offsets_mapping=True, truncation=True,
              max_length=128, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}

    asp_terms = [q[0] for q in label if q[0] != "NULL"]      # raw .txt order: [asp, cat, sent, opn]
    opn_terms = [q[3] for q in label if q[3] != "NULL"]
    imp_a = any(q[0] == "NULL" for q in label)
    imp_o = any(q[3] == "NULL" for q in label)
    case = "implicit" if (imp_a or imp_o) else "explicit"
    groups = build_groups(sent_str, offsets, asp_terms, opn_terms)

    out = {"case": case, "cross": None, "alpha": None}

    # ---- GEN-SCL cross-attention (teacher-forced on the gold target) ----
    _, tgt_tok_lists = get_gen_scl_nat_data([words], [label], "gen_scl_nat")
    target_str = " ".join(tgt_tok_lists[0])
    tgt_ids = tok(target_str, truncation=True, max_length=200, return_tensors="pt")["input_ids"].to(device)
    dec_in = model._shift_right(tgt_ids)
    mout = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                 decoder_input_ids=dec_in, output_attentions=True)
    cross = mout.cross_attentions[layer][0].mean(0).cpu().numpy()      # [tgt, src]
    tgt_toks = tok.convert_ids_to_tokens(tgt_ids[0])

    a_surf = "it" if imp_a else (asp_terms[0] if asp_terms else None)
    o_surf = "NULL" if imp_o else (opn_terms[0] if opn_terms else None)
    steps = []
    for surf in (a_surf, o_surf):
        if surf:
            st = step_for(tgt_toks, first_piece(tok, surf))
            if st is not None and st < cross.shape[0]:
                steps.append(st)
    if steps:
        cross_dist = cross[steps].mean(0)                              # average the relevant steps
        out["cross"] = masses(cross_dist, groups)

    # ---- custom head alpha (gate-independent distribution) ----
    if head is not None:
        h = model.get_encoder()(input_ids=enc["input_ids"],
                                attention_mask=enc["attention_mask"]).last_hidden_state
        pooled = (h * enc["attention_mask"].unsqueeze(-1)).sum(1)
        _, alpha = head(h, enc["attention_mask"], pooled, gate=None)
        out["alpha"] = masses(alpha[0].cpu().numpy(), groups)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="trained output_dir (T5 save_pretrained)")
    ap.add_argument("--dataset", default="acos_restaurant_data")
    ap.add_argument("--model_tag", default="model", help="label for this checkpoint in the table")
    ap.add_argument("--layer", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="", help="optional path to dump the aggregated JSON")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = T5TokenizerFast.from_pretrained(args.checkpoint)
    model = T5ForConditionalGeneration.from_pretrained(args.checkpoint).to(device).eval()

    head = None
    head_path = os.path.join(args.checkpoint, "custom_attn.pt")
    if os.path.exists(head_path):
        head = CustomImplicitAttention(model.config.d_model).to(device).eval()
        head.load_state_dict(torch.load(head_path, map_location=device))
        print(f"[loaded custom head] {head_path}")
    else:
        print("[no custom_attn.pt] cross-attn flow only")

    sents, labels = read_line_examples_from_file(f"data/{args.dataset}/test.txt")
    if args.limit:
        sents, labels = sents[:args.limit], labels[:args.limit]

    agg = {flow: {case: defaultdict(list) for case in ("implicit", "explicit")}
           for flow in ("cross", "alpha")}
    for words, label in zip(sents, labels):
        r = example_flows(model, head, tok, words, label, args.layer, device)
        for flow in ("cross", "alpha"):
            if r[flow] is not None:
                for g in GROUPS:
                    agg[flow][r["case"]][g].append(r[flow][g])

    rows = []
    print(f"\n=== attention-flow ({args.model_tag}, layer {args.layer}) ===")
    print(f"{'flow':12s} {'case':9s} {'aspect':>8} {'opinion':>8} {'context':>8} {'n':>5}")
    print("-" * 56)
    for flow, fname in (("cross", "cross-attn"), ("alpha", "custom alpha")):
        for case in ("implicit", "explicit"):
            vals = agg[flow][case]
            n = len(vals["context"])
            if not n:
                continue
            mean = {g: 100 * float(np.mean(vals[g])) for g in GROUPS}
            print(f"{fname:12s} {case:9s} {mean['aspect']:8.1f} {mean['opinion']:8.1f} "
                  f"{mean['context']:8.1f} {n:5d}")
            rows.append({"model": args.model_tag, "flow": fname, "case": case,
                         "n": n, **mean})
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=2)
        print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
