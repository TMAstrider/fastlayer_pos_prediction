#!/usr/bin/env bash
set -euo pipefail

# Four-times capacity ablation trained for 20 complete epochs. The network,
# dataset, B losses, optimization and 32,768-point sampling match the
# completed 10-epoch 4x-capacity experiment. Only the endpoint changes.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

name="ablation_B_4x_20epoch_6848_do005"
if [[ -e "runs/$name" || -e "reports/$name" ]]; then
  printf 'Existing experiment directory found: %s\n' "$name" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="${ABLATION_CUDA_VISIBLE_DEVICES:-0,2,3}" \
  torchrun --standalone --nproc_per_node=3 \
  tools/train_pointnet_direction_scorer.py \
  --dataset labels/layered_query_support_6848_v1_32768 \
  --name "$name" \
  --architecture point_direction \
  --epochs 20 \
  --max-steps 42320 \
  --patience 0 \
  --lr-decay-start-step 500 \
  --lr-decay-end-step 42320 \
  --eval-every-steps 500 \
  --no-dev \
  --batch-shapes 1 \
  --accumulate-steps 1 \
  --point-count 32768 \
  --point-embedding-dim 384 \
  --direction-hidden-dim 384 \
  --interaction-point-dim 384 \
  --interaction-hidden-dim 64 \
  --candidate-chunk-size 16 \
  --point-encoder-hidden-dims 64 128 256 384 384 384 \
  --direction-mlp-layers 5 \
  --condition-refine-layers 1 \
  --score-head-hidden-dims 1280 640 384 \
  --dropout 0.05 \
  --learning-rate 3e-4 \
  --weight-decay 1e-4 \
  --mse-weight 0.0 \
  --pairwise-weight 0.5 \
  --listwise-weight 0.0 \
  --listwise-temperature 0.1 \
  --topk-weight 2.0 \
  --topk-positive-count 10 \
  --topk-pairwise-samples 256 \
  --hit-weight 0.0 \
  --coverage-weight 0.0 \
  --global-listwise-weight 0.0 \
  --coverage-k 5 \
  --acceptable-relative-tolerance 0.05 \
  --acceptable-absolute-tolerance 0.0 \
  --seed 20261120
