#!/usr/bin/env bash
# Đóng gói code + dữ liệu thành Kaggle Dataset PRIVATE và push kernel GPU không internet.
# Cần: đã chạy scripts/fetch_data.sh; Kaggle token (proxy tiêm), KAGGLE_USERNAME.
# Lý do: kernel GPU bật internet bị kẹt hàng đợi (docs/deviations.md E1), nên mọi input
# được gắn vào kernel dưới dạng Dataset/Model.
set -euo pipefail
cd "$(dirname "$0")/../.."
U=${KAGGLE_USERNAME:-nguynthvnh}
DS=$U/stepfinder-reimpl-bundle
KCLI="python3 kaggle/kaggle_cli.py"
B=$(mktemp -d)/bundle; mkdir -p "$B"
DATA=${DATA_DIR:-data}

git archive --format=tar.gz -o "$B/repo.tar.gz" HEAD
tar -czf "$B/data.tar.gz" -C "$DATA" Algorithm-Generated
tar -czf "$B/official.tar.gz" -C "$DATA/raw/StepFinder" --exclude=.git --exclude=data --exclude=tests .
cat > "$B/manifest.json" <<EOF
{"repo_commit": "$(git rev-parse HEAD)",
 "official_commit": "$(git -C "$DATA/raw/StepFinder" rev-parse HEAD)",
 "whowhen_commit": "$(git -C "$DATA/raw/WhoWhen" rev-parse HEAD)",
 "created": "$(date -u +%FT%TZ)"}
EOF
cat > "$B/dataset-metadata.json" <<EOF
{"title": "stepfinder-reimpl-bundle", "id": "$DS", "licenses": [{"name": "other"}]}
EOF
if $KCLI datasets status "$DS" >/dev/null 2>&1; then
  $KCLI datasets version -p "$B" -m "repo $(git rev-parse --short HEAD)"
else
  $KCLI datasets create -p "$B"          # mặc định là private
fi

K=$(mktemp -d)
cp kaggle/offline/run_kernel.py "$K/"
cat > "$K/kernel-metadata.json" <<EOF
{"id": "$U/stepfinder-reimpl-gpu", "title": "stepfinder-reimpl-gpu", "code_file": "run_kernel.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_internet": false,
 "dataset_sources": ["$DS"], "competition_sources": [], "kernel_sources": [],
 "model_sources": ["qwen-lm/qwen-3-embedding/transformers/0.6b/1"]}
EOF
echo "Đợi dataset sẵn sàng rồi chạy:"
echo "  $KCLI kernels push -p $K --accelerator NvidiaTeslaT4"
echo "$K" > /tmp/stepfinder_kernel_dir
