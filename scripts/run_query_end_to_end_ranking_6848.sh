#!/usr/bin/env bash
set -euo pipefail

# Fine-tune the shared 4x/20-epoch geometry encoder and one final score head
# directly on the composed lexicographic query-ranking labels.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

name="query_end_to_end_lexicographic_B4x20e39500_6848_v1"
if [[ -e "runs/$name" ]]; then
  printf 'Existing query experiment directory found: %s\n' "$name" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="${QUERY_E2E_CUDA_VISIBLE_DEVICES:-0,2,3}" \
  torchrun --standalone --nproc_per_node=3 \
  scripts/train_query_end_to_end_ranking.py \
  --checkpoint runs/ablation_B_4x_20epoch_6848_do005/best_model.pt \
  --train-dir labels/layered_query_support_6848_rich_v2_32768/fit \
  --test-dir labels/layered_query_support_6848_rich_v2_32768/test \
  --output-dir "runs/$name" \
  --name "$name" \
  --point-count 32768 \
  --candidate-chunk-size 16 \
  --dropout 0.05 \
  --epochs 5 \
  --max-steps 10000 \
  --learning-rate 0.0001 \
  --minimum-learning-rate 0.000002 \
  --warmup-steps 500 \
  --weight-decay 0.0001 \
  --pairwise-weight 1.0 \
  --topk-weight 2.0 \
  --listwise-weight 1.0 \
  --pairs-per-query 512 \
  --positive-count 10 \
  --topk-samples 256 \
  --listwise-temperature 0.1 \
  --feasibility-pair-weight 8.0 \
  --top-pair-weight 2.0 \
  --checkpoint-every 500 \
  --eval-every 2000 \
  --eval-train-max-parts 512 \
  --log-every 10 \
  --seed 20261217
