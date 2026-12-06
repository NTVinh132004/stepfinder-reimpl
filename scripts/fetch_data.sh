#!/usr/bin/env bash
# Tải dữ liệu Who&When (test) và dữ liệu train của StepFinder ở commit cố định.
# Dữ liệu KHÔNG được commit vào repo này (thư mục data/ nằm trong .gitignore).
set -euo pipefail

STEPFINDER_URL=https://github.com/taiyu-zhu/StepFinder.git
STEPFINDER_COMMIT=48d71c7090adca3667a31b043a78484f407b4a2f   # tag StepFinder, MIT
WHOWHEN_URL=https://github.com/mingyin1/Agents_Failure_Attribution.git
WHOWHEN_COMMIT=b2bae5c5b06d681d04ea5e9b63b7a30525c04925      # MIT

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${DATA_DIR:-$ROOT/data}"
mkdir -p "$DATA/raw"

fetch() {  # url commit dir
  if [ ! -d "$3/.git" ]; then git clone -q "$1" "$3"; fi
  git -C "$3" fetch -q origin "$2" 2>/dev/null || true
  git -C "$3" -c advice.detachedHead=false checkout -q "$2"
  echo "[fetch] $3 @ $(git -C "$3" rev-parse HEAD)"
}
fetch "$STEPFINDER_URL" "$STEPFINDER_COMMIT" "$DATA/raw/StepFinder"
fetch "$WHOWHEN_URL"    "$WHOWHEN_COMMIT"    "$DATA/raw/WhoWhen"

for SUB in Algorithm-Generated Hand-Crafted; do
  mkdir -p "$DATA/$SUB"
  rm -rf "$DATA/$SUB/train" "$DATA/$SUB/test"
  cp -r "$DATA/raw/StepFinder/data/$SUB/train" "$DATA/$SUB/train"
  cp -r "$DATA/raw/WhoWhen/Who&When/$SUB" "$DATA/$SUB/test"
  echo "[fetch] $SUB: train=$(ls "$DATA/$SUB/train" | grep -c '\.json$') test=$(ls "$DATA/$SUB/test" | grep -c '\.json$')"
done
