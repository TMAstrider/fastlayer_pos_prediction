#!/usr/bin/env bash
set -euo pipefail

# Run the remaining loss ablations sequentially on GPUs 0, 2, and 3.
# Experiment D (v10) is already complete and is intentionally omitted.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

visible_devices="${ABLATION_CUDA_VISIBLE_DEVICES:-0,2,3}"
dataset="labels/layered_query_support_6848_v1_32768"

common_args=(
  --dataset "$dataset"
  --architecture point_direction
  --epochs 5
  --max-steps 10000
  --patience 0
  --lr-decay-start-step 500
  --lr-decay-end-step 10000
  --eval-every-steps 500
  --no-dev
  --batch-shapes 1
  --point-count 32768
  --point-embedding-dim 128
  --shape-hidden-dim 256
  --direction-hidden-dim 128
  --interaction-point-dim 128
  --interaction-hidden-dim 64
  --candidate-chunk-size 16
  --dropout 0.05
  --learning-rate 3e-4
  --weight-decay 1e-4
  --mse-weight 0.0
  --listwise-weight 0.0
  --listwise-temperature 0.1
  --topk-positive-count 10
  --topk-pairwise-samples 256
  --coverage-weight 0.0
  --coverage-k 5
  --acceptable-relative-tolerance 0.05
  --acceptable-absolute-tolerance 0.0
  --hit-margin 0.2
  --loss-negative-samples 16
  --seed 20261120
)

run_experiment() {
  local name="$1"
  shift

  if [[ -e "runs/$name" || -e "reports/$name" ]]; then
    printf 'Skipping existing experiment: %s\n' "$name"
    return
  fi

  printf 'Starting experiment %s at %s\n' "$name" "$(date -Is)"
  CUDA_VISIBLE_DEVICES="$visible_devices" \
    torchrun --standalone --nproc_per_node=3 \
    tools/train_pointnet_direction_scorer.py \
    --name "$name" \
    "${common_args[@]}" \
    "$@"
  printf 'Finished experiment %s at %s\n' "$name" "$(date -Is)"
}

# A: ordinary pairwise only.
run_experiment ablation_A_pairwise_6848_do005 \
  --pairwise-weight 0.5 \
  --topk-weight 0.0 \
  --hit-weight 0.0 \
  --global-listwise-weight 0.0

# B: old baseline combination, pairwise + Top-K pairwise.
run_experiment ablation_B_pairwise_topk_6848_do005 \
  --pairwise-weight 0.5 \
  --topk-weight 2.0 \
  --hit-weight 0.0 \
  --global-listwise-weight 0.0

# C: current hit/global-listwise objectives plus both pairwise losses.
run_experiment ablation_C_hit_global_topk_pairwise_6848_do005 \
  --pairwise-weight 0.5 \
  --topk-weight 2.0 \
  --hit-weight 1.0 \
  --global-listwise-weight 1.0

# E: hit/global-listwise objectives without Top-K pairwise.
run_experiment ablation_E_hit_global_6848_do005 \
  --pairwise-weight 0.0 \
  --topk-weight 0.0 \
  --hit-weight 1.0 \
  --global-listwise-weight 1.0

printf 'All remaining loss ablations completed at %s\n' "$(date -Is)"
