#!/usr/bin/env bash
# Kiểm chứng deviation M2 trên Hand-Crafted bằng nhiều seed.
# So sánh, mỗi seed và mỗi protocol:
#   (c) main          : position bias theo T của từng trajectory (Eq. 9 của paper)
#   (c) posbias_batch : position bias theo T_max của batch (như code gốc)
#   (b) official      : code gốc
# Seed 0-4 (seed 42 đã có ở experiments/runs/s42/). Cấu hình HC giống hc_s42.json.
#   bash scripts/run_hc_m2.sh [P]
set -u
cd "$(dirname "$0")/.."
P=${1:-4}
CFG=experiments/configs/hc_s42.json
OUT=experiments/runs/hc_m2
LOG=experiments/logs/hc_m2
mkdir -p "$OUT/reimpl" "$OUT/official" "$LOG"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1 CFG OUT LOG
jobs=()
for s in 0 1 2 3 4; do
  for proto in paper clean; do
    jobs+=("main $proto $s" "posbias_batch $proto $s" "official $proto $s")
  done
done
if [ "${DRY:-0}" = 1 ]; then printf '%s\n' "${jobs[@]}"; exit 0; fi
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c '
  tag=$0 proto=$1 seed=$2
  if [ "$tag" = official ]; then
    [ -f "$OUT/official/official__${proto}__seed${seed}.json" ] && exit 0
    .venv/bin/python scripts/run_official.py --config "$CFG" --protocol "$proto" --tag official --seeds "$seed" \
      --feat_dir features_gpu --work "features/official_cache_s42_$proto" --out_dir "$OUT/official" \
      > "$LOG/official__${proto}__seed$seed.log" 2>&1
  else
    [ -f "$OUT/reimpl/${tag}__${proto}__seed${seed}.json" ] && exit 0
    set_args=(); [ "$tag" = posbias_batch ] && set_args=(--set "pos_bias_len=\"batch\"")
    .venv/bin/python -m src.stepfinder_reimpl.train --config "$CFG" --protocol "$proto" --tag "$tag" --seeds "$seed" \
      --feat_dir features_gpu --out_dir "$OUT/reimpl" "${set_args[@]}" > "$LOG/${tag}__${proto}__seed$seed.log" 2>&1
  fi'
echo "done hc_m2"
