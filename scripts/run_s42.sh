#!/usr/bin/env bash
# Toàn bộ thí nghiệm của paper với MỘT seed (42, mặc định của main.py gốc), 2 protocol.
#   bash scripts/run_s42.sh alg|hc [P]     (P = số job song song, mặc định 4)
# Kết quả: experiments/runs/s42/<subset>/{official,reimpl}/<tag>__<protocol>__seed42.json
# Đã có file JSON thì bỏ qua, nên chạy lại được sau khi bị ngắt.
# Feature: features_gpu/ = encode fp16 trên Kaggle T4 (giống dtype của paper), cho cả hai subset.
set -u
cd "$(dirname "$0")/.."
case "$1" in
  alg) SUB=Algorithm-Generated; CFG=experiments/configs/alg_s42.json ;;
  hc)  SUB=Hand-Crafted;        CFG=experiments/configs/hc_s42.json ;;
  *) echo "usage: $0 alg|hc [P]"; exit 1 ;;
esac
P=${2:-4}
OUT=experiments/runs/s42/$SUB
LOG=experiments/logs/s42/$SUB
mkdir -p "$OUT/reimpl" "$OUT/official" "$LOG"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CFG OUT LOG

VARIANTS=(
  "main|"
  # Bảng 5: ablation
  "no_tfe|use_tfe=false"
  "no_asi|use_asi=false"
  "no_agentinfo|use_agent_info=false"
  "no_msdiff|use_msdiff=false"
  "no_posbias|use_pos_bias=false"
  "no_tcloss|lambda_temporal=0"
  "posbias_batch|pos_bias_len=\"batch\""
  # Bảng 5: thay encoder của TFE
  "enc_lstm|encoder=\"lstm\""
  "enc_bigru|encoder=\"bigru\""
  "enc_transformer|encoder=\"transformer\""
  # Bảng 2-3, Hình 3-4: baseline tuần tự (encoder + MLP, chỉ CE)
  "base_bigru|seq_baseline=true encoder=\"bigru\" lambda_temporal=0"
  "base_tcn|seq_baseline=true encoder=\"tcn\" lambda_temporal=0"
  "base_transformer|seq_baseline=true encoder=\"transformer\" lambda_temporal=0"
)
# Hình 5: độ nhạy, mỗi tham số 0.1..0.9
for p in alpha beta gamma lambda_temporal; do
  for v in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9; do VARIANTS+=("sens_${p}_$v|$p=$v"); done
done

jobs=("OFFICIAL paper" "OFFICIAL clean")
for v in "${VARIANTS[@]}"; do
  # không để dấu cách cuối dòng: với xargs -L, dòng kết thúc bằng dấu cách bị nối với dòng sau
  for proto in paper clean; do jobs+=("$(echo "${v%%|*} $proto ${v#*|}" | sed 's/ *$//')"); done
done

if [ "${DRY:-0}" = 1 ]; then printf '%s\n' "${jobs[@]}"; exit 0; fi
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -L 1 bash -c '
  # bash -c: $0 = tag, $1 = protocol, phần còn lại = các ghi đè cấu hình
  tag=$0 proto=$1; shift 1
  if [ "$tag" = OFFICIAL ]; then
    .venv/bin/python scripts/run_official.py --config "$CFG" --protocol "$proto" --tag official \
      --feat_dir features_gpu \
      --work "features/official_cache_s42_$proto" --out_dir "$OUT/official" > "$LOG/official__$proto.log" 2>&1
  else
    [ -f "$OUT/reimpl/${tag}__${proto}__seed42.json" ] && exit 0
    set_args=(); [ $# -gt 0 ] && set_args=(--set "$@")
    .venv/bin/python -m src.stepfinder_reimpl.train --config "$CFG" --protocol "$proto" --tag "$tag" \
      --feat_dir features_gpu --out_dir "$OUT/reimpl" "${set_args[@]}" > "$LOG/${tag}__$proto.log" 2>&1
  fi'
echo "done $SUB"
