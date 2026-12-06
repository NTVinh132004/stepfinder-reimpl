# stepfinder-reimpl

Tái lập (reimplementation) paper **StepFinder: A Temporal Semantic Framework for Failure Attribution in Multi-Agent Systems** (KDD 2026, [arXiv:2606.03467](https://arxiv.org/abs/2606.03467)) trên subset **Who&When Algorithm-Generated**. Đây là đồ án cuối kỳ thạc sĩ CS.

- Code chính thức (tham khảo, MIT): https://github.com/taiyu-zhu/StepFinder @ `48d71c7`
- Ghi chú paper: [`docs/paper-notes.md`](docs/paper-notes.md) · Kế hoạch: [`docs/plan.md`](docs/plan.md)

Ba nguồn số liệu luôn được tách riêng: **(a)** số trong paper, **(b)** kết quả chạy code chính thức, **(c)** kết quả của bản reimplement trong `src/`.

## Cấu trúc
```
scripts/fetch_data.sh         tải dữ liệu ở commit cố định (không commit dữ liệu vào repo)
scripts/check_overlap.py      kiểm tra trùng task giữa train và test
scripts/make_splits.py        tạo split train/val theo task + test_disjoint (đã chạy, kết quả commit)
src/stepfinder_reimpl/        bản reimplement (encode.py: Qwen3-Embedding)
kaggle/                       notebook Kaggle (GPU) để encode + wrapper CLI
experiments/configs/          hyperparameter
experiments/splits/           split cố định và báo cáo trùng lặp
experiments/runs/             log từng lần chạy (nguồn của mọi con số trong bảng)
reports/                      báo cáo cuối kỳ (tiếng Việt)
```

## Cách chạy
```bash
# 1. Môi trường (Python 3.12; torch 2.3.0 không hỗ trợ 3.13)
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.3.0 numpy==1.26.4 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# 2. Dữ liệu
./scripts/fetch_data.sh

# 3. Encode (cần GPU + truy cập huggingface.co). Chạy trên Kaggle:
#    ./kaggle/push_encode.sh   (cần Kaggle API token)
#    hoặc chạy trực tiếp trên máy có GPU:
python -m src.stepfinder_reimpl.encode --subset Algorithm-Generated --out_dir features
```
Bước train/eval sẽ được bổ sung ở task 3–4.
