#!/usr/bin/env bash
# Đóng gói code + dữ liệu (+ model) thành Kaggle Dataset PRIVATE và chuẩn bị kernel GPU.
# Cần: đã chạy scripts/fetch_data.sh; Kaggle token (proxy tiêm); KAGGLE_USERNAME.
# Lần đầu cần MODEL_DIR = thư mục Qwen3-Embedding-0.6B tải từ HF ở revision 97b0c614.
#
# Kernel chạy offline (không internet, không Kaggle Models) để ít phụ thuộc bên ngoài.
# Kernel GPU gửi qua API thường kẹt QUEUED rất lâu (hàng đợi thất thường, xem deviations E1).
# Cách chạy được ngay: mở kernel trên web, chọn GPU T4, Run All, rồi Quick Save kèm output.
set -euo pipefail
cd "$(dirname "$0")/../.."
U=${KAGGLE_USERNAME:-nguynthvnh}
DS=$U/stepfinder-reimpl-bundle
MDS=$U/qwen3-embedding-0-6b-97b0c614
MODEL_DIR=${MODEL_DIR:-}
KCLI="python3 kaggle/kaggle_cli.py"
DATA=${DATA_DIR:-data}

# ---- dataset 1: code + dữ liệu (tạo mới hoặc thêm version)
B=$(mktemp -d)/bundle; mkdir -p "$B"
git archive --format=tar.gz -o "$B/repo.tar.gz" HEAD
tar -czf "$B/data.tar.gz" -C "$DATA" Algorithm-Generated Hand-Crafted
tar -czf "$B/official.tar.gz" -C "$DATA/raw/StepFinder" --exclude=.git --exclude=data --exclude=tests .
printf '{"repo_commit": "%s", "official_commit": "%s", "whowhen_commit": "%s", "created": "%s"}\n' \
  "$(git rev-parse HEAD)" "$(git -C "$DATA/raw/StepFinder" rev-parse HEAD)" \
  "$(git -C "$DATA/raw/WhoWhen" rev-parse HEAD)" "$(date -u +%FT%TZ)" > "$B/manifest.json"
printf '{"title": "stepfinder-reimpl-bundle", "id": "%s", "licenses": [{"name": "other"}]}\n' "$DS" \
  > "$B/dataset-metadata.json"
if $KCLI datasets status "$DS" >/dev/null 2>&1; then
  $KCLI datasets version -p "$B" -m "repo $(git rev-parse --short HEAD)"
else
  $KCLI datasets create -p "$B"                       # mặc định private
fi

# ---- dataset 2: model (chỉ tạo một lần)
if ! $KCLI datasets status "$MDS" >/dev/null 2>&1; then
  [ -n "$MODEL_DIR" ] || { echo "Cần MODEL_DIR để tạo $MDS" >&2; exit 1; }
  M=$(mktemp -d)/model; mkdir -p "$M/1_Pooling"
  for f in "$MODEL_DIR"/*; do [ -f "$f" ] && { ln "$f" "$M/" 2>/dev/null || cp "$f" "$M/"; }; done
  cp "$MODEL_DIR"/1_Pooling/* "$M/1_Pooling/" 2>/dev/null || true
  echo "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3" > "$M/HF_REVISION.txt"
  printf '{"title": "qwen3-embedding-0.6b-97b0c614", "id": "%s", "licenses": [{"name": "apache-2.0"}]}\n' "$MDS" \
    > "$M/dataset-metadata.json"
  $KCLI datasets create -p "$M" --dir-mode tar
fi

# ---- kernel: KERNEL=gpu (Alg, run_kernel.py) | hc (Hand-Crafted + Bảng 6, run_kernel_hc.py)
KERNEL=${KERNEL:-gpu}
SCRIPT=$([ "$KERNEL" = hc ] && echo run_kernel_hc.py || echo run_kernel.py)
K=$(mktemp -d)
cp "kaggle/offline/$SCRIPT" "$K/"
printf '%s\n' "{\"id\": \"$U/stepfinder-reimpl-$KERNEL\", \"title\": \"stepfinder-reimpl-$KERNEL\",
 \"code_file\": \"$SCRIPT\", \"language\": \"python\", \"kernel_type\": \"script\",
 \"is_private\": true, \"enable_gpu\": true, \"enable_internet\": false,
 \"dataset_sources\": [\"$DS\", \"$MDS\"], \"competition_sources\": [], \"kernel_sources\": []}" \
  > "$K/kernel-metadata.json"
echo "$K" > /tmp/stepfinder_kernel_dir
echo "Khi cả hai dataset 'ready':  $KCLI kernels push -p $K --accelerator NvidiaTeslaT4"
