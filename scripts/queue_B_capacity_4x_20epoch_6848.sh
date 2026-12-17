#!/usr/bin/env bash
set -euo pipefail

# Start the 20-epoch experiment only after the 10-epoch 4x-capacity run has
# completed successfully. This avoids sharing the three training GPUs.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

previous_name="ablation_B_4x_10epoch_6848_do005"
next_name="ablation_B_4x_20epoch_6848_do005"
previous_run="runs/$previous_name"
previous_report="reports/$previous_name"
next_run="runs/$next_name"
next_report="reports/$next_name"

if [[ -e "$next_run" || -e "$next_report" ]]; then
  printf 'Queued experiment already exists: %s\n' "$next_name" >&2
  exit 1
fi

printf 'Queued %s behind %s at %s\n' \
  "$next_name" "$previous_name" "$(date -Is)"

while pgrep -f \
  "[t]ools/train_pointnet_direction_scorer.py --dataset labels/layered_query_support_6848_v1_32768 --name $previous_name" \
  >/dev/null; do
  sleep 30
done

# The final training metadata and report are written only after all epochs,
# the selected-checkpoint test evaluation, and all report artifacts finish.
for required in \
  "$previous_run/config.json" \
  "$previous_run/last_model.pt" \
  "$previous_report/metrics.json"; do
  if [[ ! -f "$required" ]]; then
    printf 'Previous experiment did not complete cleanly; missing %s\n' \
      "$required" >&2
    exit 1
  fi
done

sleep 5
printf 'Starting queued %s at %s\n' "$next_name" "$(date -Is)"
exec scripts/run_B_capacity_4x_20epoch_6848.sh
