#!/usr/bin/env bash
# Ablation trên bản reimplement (c), Alg, 2 protocol × 5 seed, 4 job song song.
# Mỗi dòng: tag | các ghi đè cấu hình (--set).
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
VARIANTS=(
  "posbias_batch|pos_bias_len=\"batch\""
  "no_posbias|use_pos_bias=false"
  "no_msdiff|use_msdiff=false"
  "no_tcloss|lambda_temporal=0"
  "no_asi|use_asi=false"
  "no_agentinfo|use_agent_info=false"
  "no_tfe|use_tfe=false"
)
jobs=()
for v in "${VARIANTS[@]}"; do
  tag=${v%%|*}; set=${v#*|}
  for proto in paper clean; do for seed in 0 1 2 3 4; do
    jobs+=("$tag $proto $seed $set")
  done; done
done
mkdir -p logs/ablation
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c '
  .venv/bin/python -m src.stepfinder_reimpl.train --config experiments/configs/alg_paper.json \
    --protocol "$1" --seeds "$2" --tag "$0" --out_dir experiments/runs/ablation --set "$3" \
    > "logs/ablation/$0__$1__seed$2.log" 2>&1'
