#!/usr/bin/env bash
set -euo pipefail

# Wait for the sequential training driver, evaluate D at its full fifth-epoch
# endpoint, then build the fixed-step A-E comparison report.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

driver_pid="${1:?usage: finalize_loss_ablation_6848.sh DRIVER_PID}"
status_dir="${LOSS_ABLATION_STATUS_DIR:-/tmp/loss_ablation_6848}"
mkdir -p "$status_dir"

while kill -0 "$driver_pid" 2>/dev/null; do
  sleep 30
done

for name in \
  ablation_A_pairwise_6848_do005 \
  ablation_B_pairwise_topk_6848_do005 \
  ablation_C_hit_global_topk_pairwise_6848_do005 \
  topk_hit_6848_do005_v10_scratch_topk \
  ablation_E_hit_global_6848_do005; do
  if [[ ! -f "reports/$name/metrics.json" ]]; then
    printf 'Training did not produce a complete report: %s\n' "$name" \
      > "$status_dir/finalize.failed"
    exit 2
  fi
done

rm -f "$status_dir/finalize.failed"
CUDA_VISIBLE_DEVICES="${FINAL_CUDA_VISIBLE_DEVICES:-0}" \
  python tools/evaluate_direction_scorer_checkpoint.py \
  --checkpoint runs/topk_hit_6848_do005_v10_scratch_topk/last_model.pt \
  --dataset labels/layered_query_support_6848_v1_32768 \
  --name ablation_D_final_step10580 \
  --point-count 32768 \
  --device cuda:0

python scripts/summarize_loss_ablation.py
touch "$status_dir/finalize.done"
