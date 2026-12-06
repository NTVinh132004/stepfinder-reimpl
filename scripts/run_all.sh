#!/usr/bin/env bash
# Chạy toàn bộ thí nghiệm chính (Alg): (b) code gốc và (c) reimplement, 2 protocol × 5 seed.
# 4 job song song, mỗi job 1 thread. Log ở logs/, kết quả JSON ở experiments/runs/.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1
PY=.venv/bin/python
mkdir -p logs
$PY -m src.stepfinder_reimpl.train --config experiments/configs/alg_paper.json --protocol paper > logs/reimpl_paper.log 2>&1 &
$PY -m src.stepfinder_reimpl.train --config experiments/configs/alg_paper.json --protocol clean > logs/reimpl_clean.log 2>&1 &
$PY scripts/run_official.py --protocol paper > logs/official_paper.log 2>&1 &
$PY scripts/run_official.py --protocol clean > logs/official_clean.log 2>&1 &
wait
