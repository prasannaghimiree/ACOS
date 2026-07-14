Code to reproduce *"A Study of Implicit-Aware Methods for Generative ACOS Extraction."*
Builds on the official **GEN-SCL-NAT** codebase (Peper & Wang, EMNLP 2022) on a
**T5-Base** backbone, and adds two probes aimed at implicit aspect/opinion recovery:
We add two modifications:
1. **Anchor weighting** (`--lambda_imp`) — up-weights implicit-bearing examples in the
   supervised contrastive loss reduction. `lambda_imp=1` is exactly the base loss.
2. **Custom implicit-attention head** (`--use_custom_attn`) — a small attention-pooling
   module, residual-fused into the pooled encoder representation feeding the aspect/opinion
   SCL views, gated to implicit-bearing examples only. With the flag off the model is
   byte-identical to the baseline.


## Methodology

![Pipeline diagram: T5-Base encoder, pooled representation, implicit-attention head, contrastive views, anchor weighting](system_diagram.png)

Grey = unchanged GEN-SCL-NAT base pipeline. Teal = this work's additions. The
implicit-attention head reshapes the pooled representation before it reaches the
aspect/opinion contrastive views only (the sentiment view keeps the original pooling);
the anchor weighting reweights the contrastive loss reduction over implicit-bearing
examples. Both reduce to the identity at their control setting (`use_custom_attn=False`,
`lambda_imp=1`), so disabling both recovers the base model exactly.

## Requirements

- Python 3.10, CUDA GPU (16 GB+; T5-Base was trained on a single NVIDIA T4)
- `torch==1.13.1+cu117`, `pytorch-lightning==1.8.6`, `torchmetrics==0.11.0`,
  `lightning-utilities==0.5.0`, `transformers==4.25.1`, `tokenizers==0.13.2`,
  `sentencepiece==0.1.97`, `parse==1.19.0`, `protobuf==3.20.1`, `numpy==1.24.1`

## Setup

```bash
bash scripts/colab_setup.sh /content/venv310   # or any target venv path
source /content/venv310/bin/activate
python scripts/check_env.py                    # check python/torch/CUDA
```

## Reproducing the results

```bash
# 1. lambda_imp sweep {1,2,3,4} on a dataset, 3 seeds used (42, 123, 999)
bash scripts/run_lambda_sweep.sh acos_laptop_data 42

# 2. collect metrics into outputs/summary.csv, pick the best lambda_imp
python scripts/collect_results.py

# 3. full model: best lambda_imp + custom attention head
bash scripts/run_custom_attn.sh acos_laptop_data 3 42

# 4. attention-flow analysis (Fig. 2 / Table 4) on saved checkpoints
bash scripts/run_attn_flow.sh acos_laptop_data 3


Datasets: `acos_restaurant_data`, `acos_laptop_data` (Cai et al., 2021 ACOS release).
All runs use AdamW, lr `9e-5`, 45 epochs, effective batch size 32, beam width 5,
SCL temperature `0.25`, `lambda_scl=0.05` — released defaults, not re-tuned.

Datasets: data\acos_laptop_data and data\acos_restaurant_data
## Setup

## Results (mean ± std over seeds 42/123/999)

| Configuration | Restaurant F1 | Laptop F1 |
|---|---|---|
| Base (`lambda_imp=1`) | 58.41 ± 1.06 | 42.35 ± 0.92 |
| `lambda_imp=3` | 59.14 ± 0.35 | 42.99 ± 1.15 |
| Full model (`lambda_imp=3` + attention head) | 58.38 ± 0.68 | **43.79 ± 0.70** |

Largest, most consistent gain: **Laptop EAIO +3.32 F1**, all 3 seeds improve — the
subset where the aspect is written and only the opinion is implicit. **IAIO** (both
implicit) does not improve in any configuration, in either domain.

## Attention analysis

The decoder's cross-attention concentrates on the aspect/opinion tokens when they're
explicit (~58–59% of mass) and disperses into the surrounding context when they're
implicit (~74% context share)

![Cross-attention over aspect/opinion/context tokens](attn_analysis.png)

## Notes

- Set `LIMP_BEST` (best `lambda_imp` from the sweep) before running the full-model step.
- Every training run writes `results-<dataset>.json` under `outputs/<run_dir>/`; this is
  what `collect_results.py` aggregates.

## Attribution

- Base architecture and target-format construction adapted from the official
  GEN-SCL-NAT release (Peper & Wang, EMNLP 2022): https://github.com/IsakZhang/ABSA-QUAD
- Supervised contrastive loss (`source/losses.py`) adapted from Khosla et al.,
  *Supervised Contrastive Learning*, 2020 (arXiv:2004.11362).
