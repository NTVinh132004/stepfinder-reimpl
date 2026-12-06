#!/usr/bin/env bash
# Push kernel encode lên Kaggle, gắn với commit HEAD hiện tại (phải đã push lên GitHub).
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=$(git rev-parse HEAD)
TMP=$(mktemp -d)
sed "s/__REPO_COMMIT__/$COMMIT/" kaggle/encode/encode_kernel.py > "$TMP/encode_kernel.py"
cp kaggle/encode/kernel-metadata.json "$TMP/"
KAGGLE_USERNAME=${KAGGLE_USERNAME:-nguynthvnh} python3 kaggle/kaggle_cli.py kernels push -p "$TMP" --accelerator NvidiaTeslaT4
echo "pushed with REPO_COMMIT=$COMMIT"
