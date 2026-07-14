
Code for reproducing the results in the paper. Builds on the official GEN-SCL-NAT
(Peper & Wang, EMNLP 2022) codebase and adds a custom, interpretable implicit-attention
head that is residual-fused into the pooled encoder representation feeding the existing
SCL aspect/opinion projection heads. The addition is gated by `--use_custom_attn`; with
the flag off, the model is byte-identical to the faithful baseline.

## Directory layout

```
GEN_SCL_NAT/
├── source/                     # all model / training / eval code
│   ├── gen_scl_nat_main.py     # main training & eval entry point
│   ├── generate_data.py        # GEN-SCL-NAT target-sequence construction
│   ├── data_utils.py           # dataset loading utilities
│   ├── custom_attn.py          # custom implicit-attention head (this work)
│   ├── gate2_forward_check.py  # unit test for the custom head's forward pass
│   ├── attn_flow.py            # attention-flow analysis (Table 5-style)
│   ├── implicit_split.py       # EAEO/EAIO/IAEO/IAIO bucketing
│   ├── subset_eval.py          # per-subset F1 breakdown
│   ├── metrics.py              # exact-match quadruple P/R/F1
│   ├── eval_utils.py           # evaluation helpers
│   ├── losses.py               # supervised contrastive loss (Khosla et al., 2020)
│   ├── utils.py                # category-mapping loader
│   └── category_mappings.json  # ACOS category label mappings
├── notebooks/                  # experiment notebooks (Colab-style, run locally)
│   ├── colab_stage1_baseline_official.ipynb   # Stage 1: faithful baseline reproduction
│   ├── colab_custom_attn.ipynb                # Stage 2: custom attention head, gates 1-3
│   ├── colab_extend_experiment.ipynb          # lambda_imp sweep (restaurant)
│   └── colab_extend_laptop.ipynb              # cross-domain check (laptop)
├── data/                        # place ACOS datasets here (see below)
└── outputs/                     # training/eval outputs land here
```

## Setup

```bash
pip install torch==1.13.1 pytorch-lightning==1.8.6 torchmetrics==0.11.0 \
    lightning-utilities==0.5.0 transformers==4.25.1 tokenizers==0.13.2 \
    sentencepiece==0.1.97 parse==1.19.0 protobuf==3.20.1 numpy==1.24.1
```

Place the ACOS restaurant/laptop datasets under `data/acos_restaurant_data/` and
`data/acos_laptop_data/` (each with `train.txt`, `dev.txt`, `test.txt`), following the
format of the original GEN-SCL-NAT release.

## Reproducing the results

Run the notebooks in order from the repo root, or call the underlying commands directly, e.g.:

```bash
# Stage 1 — faithful baseline
python source/gen_scl_nat_main.py --task gen_scl_nat --do_train --do_direct_eval \
  --dataset acos_restaurant_data --model_name_or_path t5-base --n_gpu 1 \
  --train_batch_size 16 --gradient_accumulation_steps 2 --eval_batch_size 32 \
  --learning_rate 9e-5 --num_train_epochs 45 --num_beams 5 --weight_decay 0.0 \
  --cont_loss 0.05 --cont_temp 0.25 --seed 42 --output_folder outputs \
  --model_prefix restaurant_base_stage1

# Stage 2 — with the custom implicit-attention head
python source/gen_scl_nat_main.py --task gen_scl_nat --do_train --do_direct_eval \
  --dataset acos_restaurant_data --model_name_or_path t5-base --n_gpu 1 \
  --train_batch_size 16 --gradient_accumulation_steps 2 --eval_batch_size 32 \
  --learning_rate 9e-5 --num_train_epochs 45 --num_beams 5 --weight_decay 0.0 \
  --cont_loss 0.05 --cont_temp 0.25 --seed 42 --output_folder outputs --use_custom_attn \
  --lambda_imp <best_lambda> --model_prefix custom_restaurant
```

Attention-flow analysis (Table 5-style):

```bash
python source/attn_flow.py --checkpoint <output_dir> --dataset acos_restaurant_data
```

## Attribution

- Base architecture and target-format construction adapted from the official
  GEN-SCL-NAT release (Peper & Wang, EMNLP 2022): https://github.com/IsakZhang/ABSA-QUAD
- Supervised contrastive loss (`source/losses.py`) adapted from Khosla et al.,
  *Supervised Contrastive Learning*, 2020 (arXiv:2004.11362).
