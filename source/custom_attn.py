"""
single-head attention on top of GEN-SCL-NAT. adds to the pooled rep, doesn't
replace it - fused = LayerNorm(pooled_rep + W_o @ context), and that's what
feeds the SCL heads. no extra loss, alpha just gets shaped by training normally.

gate=1 means implicit example (gets fused), gate=0 means explicit (passes
through unchanged, fused == pooled_rep). so the head only really learns off
the implicit ones.

`python custom_attn.py` runs a quick sanity check.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomImplicitAttention(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.scale = d_model ** -0.5

    def forward(self, encoder_hidden, attention_mask, pooled_rep, gate=None):
        """
        encoder_hidden - [B,T,d] last encoder layer
        attention_mask - [B,T], 1 real token 0 pad
        pooled_rep - [B,d] the pooled rep that the SCL view normally uses
        gate - [B] or None, 1 implicit (fuse) / 0 explicit (skip fusion)

        returns fused [B,d] and alpha [B,T]
        """
        q = self.W_q(pooled_rep)
        k = self.W_k(encoder_hidden)
        scores = torch.einsum("btd,bd->bt", k, q) * self.scale
        scores = scores.masked_fill(attention_mask == 0, float("-inf"))
        alpha = F.softmax(scores, dim=-1)

        v = self.W_v(encoder_hidden)
        context = torch.einsum("bt,btd->bd", alpha, v)
        fused = self.norm(pooled_rep + self.W_o(context))  # residual, this is the "augment" part

        if gate is not None:
            g = gate.to(fused.dtype).unsqueeze(-1)
            fused = g * fused + (1.0 - g) * pooled_rep  
        return fused, alpha


if __name__ == "__main__":
    # check
    torch.manual_seed(0)
    B, T, d = 8, 12, 768
    h = torch.randn(B, T, d)
    mask = torch.ones(B, T)
    mask[0, 8:] = 0   # give example 0 some padding
    mask[1, 5:] = 0
    pooled = (h * mask.unsqueeze(-1)).sum(1)
    gate = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0]) 

    head = CustomImplicitAttention(d)
    fused, alpha = head(h, mask, pooled, gate=gate)

    print("shapes:", tuple(fused.shape), tuple(alpha.shape))
    sums = alpha.sum(-1)
    print("alpha row sums:", [round(float(s), 5) for s in sums])
    assert torch.allclose(sums, torch.ones(B), atol=1e-5), "alpha should sum to 1 across tokens"
    # padded positions shouldnt get any real mass
    assert float(alpha[0, 8:].sum()) < 1e-6 and float(alpha[1, 5:].sum()) < 1e-6
    assert torch.isfinite(fused).all() and torch.isfinite(alpha).all(), "got NaN/inf somewhere"
    # gate=0 rows should be untouched
    expl = gate == 0
    assert torch.allclose(fused[expl], pooled[expl], atol=1e-6), "explicit rows didnt pass through right"
    assert not torch.allclose(fused[~expl], pooled[~expl]), "implicit rows should actually change"
    fused.sum().backward()
    for n, p in head.named_parameters():
        assert p.grad is not None, f"no grad for {n}"
    print("self test passed")