#!/usr/bin/env bash
set -euo pipefail

# Freeze the best 4x/20-epoch support-area backbone and train the query BCE
# and weighted-global pairwise violation-ranking heads from scratch.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

name="query_violation_ranking_B4x20e39500_weighted_pairwise_6848_v1"
if [[ -e "runs/$name" ]]; then
  printf 'Existing query experiment directory found: %s\n' "$name" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="${QUERY_TRAIN_CUDA_VISIBLE_DEVICES:-0,2,3}" \
  torchrun --standalone --nproc_per_node=3 \
  scripts/train_query_violation_area.py \
  --checkpoint runs/ablation_B_4x_20epoch_6848_do005/best_model.pt \
  --train-dir labels/layered_query_support_6848_rich_v2_32768/fit \
  --test-dir labels/layered_query_support_6848_rich_v2_32768/test \
  --output-dir "runs/$name" \
  --name "$name" \
  --point-count 32768 \
  --candidate-chunk-size 128 \
  --dropout 0.05 \
  --max-steps 10000 \
  --accumulate-steps 1 \
  --learning-rate 0.001 \
  --minimum-learning-rate 0.00001 \
  --warmup-steps 500 \
  --weight-decay 0.0001 \
  --violation-classification-weight 1.0 \
  --violation-ranking-head-weight 1.0 \
  --violation-ranking-loss-mode weighted_global \
  --violation-ranking-pairwise-weight 0.5 \
  --violation-ranking-topk-weight 0.0 \
  --violation-ranking-listwise-weight 0.0 \
  --violation-ranking-only \
  --pairs-per-query 256 \
  --checkpoint-every 500 \
  --eval-every 1000 \
  --eval-max-parts 0 \
  --eval-train-max-parts 512 \
  --log-every 10 \
  --feature-cache-dir "runs/$name/backbone_features" \
  --seed 20261216
