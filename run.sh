#!/bin/bash

# python ./train.py ~/Data/ReacSpec/sml_ir_norm_4000.npy    \
#     --model transformer   \
#     --epochs 100   \
#     --batch-size 128   \
#     --lr 5e-4   \
#     --scheduler plateau   \
#     --loss-type mae \
#     --spec-loss-type grad_l1 --spec-loss-weight 0.1 \
#     --dropout 0.2   \
#     --weight-decay 2e-4   \
#     --device cuda  \
#     --noise-std 0.02


# PID 158081

python scripts/sweep.py ~/Data/ReacSpec/sml_ir_norm_4000.npy \
  --models transformer unet \
  --lrs 5e-4 3e-4 \
  --batch-sizes 128 \
  --loss-types mae smoothl1 \
  --spec-loss-types grad_l1 \
  --spec-loss-weights 0.1 0.2 \
  --dropouts 0.2 \
  --weight-decays 2e-4 1e-4 \
  --noise-stds 0.01 0.02 \
  --pearson-weights 0.7 \
  --epochs 100 \
  --checkpoint-every 20 \
  --device cuda \
  --out-root ~/Data/ReacSpec/experiments/sweep_results