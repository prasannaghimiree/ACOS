"""
quick check that the custom attention head works right on a real t5-base
encoder. alpha should sum to 1, fused should be [B,768], no NaNs, explicit
examples should pass through untouched, and the head should be able to learn
at all (tiny overfit test at the end).

python source/gate2_forward_check.py
"""

import os
import sys

import torch
import torch.nn.functional as F
from transformers import T5ForConditionalGeneration, T5TokenizerFast

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from custom_attn import CustomImplicitAttention


def main():
    name = "t5-base"
    tok = T5TokenizerFast.from_pretrained(name)
    t5 = T5ForConditionalGeneration.from_pretrained(name)
    encoder = t5.get_encoder()
    d = t5.config.d_model
    print("d_model =", d)
    assert d == 768, "expected t5-base hidden size 768"

    head = CustomImplicitAttention(d)

    sents = ["the food was absolutely great", "it was overpriced and the wait was long"]
    enc = tok(sents, return_tensors="pt", padding=True)
    with torch.no_grad():
        h = encoder(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state
    mask = enc.attention_mask
    pooled = (h * mask.unsqueeze(-1)).sum(1)  # same pooling the SCL views use

    gate = torch.tensor([0, 1])  # ex0 = explicit, ex1 = implicit aspect ("it")
    fused, alpha = head(h, mask, pooled, gate=gate)

    print("h:", tuple(h.shape), "fused:", tuple(fused.shape), "alpha:", tuple(alpha.shape))
    assert fused.shape == (2, d), "fused shape wrong"
    assert alpha.shape == mask.shape, "alpha shape wrong"
    assert torch.allclose(alpha.sum(-1), torch.ones(2), atol=1e-5), "rows of alpha don't sum to 1"
    assert torch.isfinite(fused).all() and torch.isfinite(alpha).all(), "nan or inf somewhere"
    assert torch.allclose(fused[0], pooled[0], atol=1e-5), "ex0 should be untouched, it's explicit"
    assert not torch.allclose(fused[1], pooled[1]), "ex1 should've changed, it's implicit"
    # ex1 is the shorter sentence so it has padding, that should get basically no attention
    pad = mask == 0
    if pad.any():
        assert float(alpha[pad].sum()) < 1e-5, "padding got attention it shouldn't have"
    print("forward pass fine - alpha sums right, shapes match, explicit passthrough works, no nans")

    # can it even learn something trivial? train for a few steps and see
    proj = torch.nn.Linear(d, 2)
    opt = torch.optim.Adam(list(head.parameters()) + list(proj.parameters()), lr=1e-2)
    y = torch.tensor([0, 1])
    loss = None
    for _ in range(60):
        f, _ = head(h, mask, pooled, gate=torch.tensor([1, 1]))
        loss = F.cross_entropy(proj(f), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"final loss after training: {loss.item():.4f}, want this close to 0")
    assert loss.item() < 0.05, "couldn't even learn this easy split, something's off"
    print("gate2 check passed")


if __name__ == "__main__":
    main()