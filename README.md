# stepfinder-reimpl

Tái lập (reimplementation) paper **StepFinder: A Temporal Semantic Framework for Failure Attribution in Multi-Agent Systems** (KDD 2026, [arXiv:2606.03467](https://arxiv.org/abs/2606.03467)) trên subset **Who&When Algorithm-Generated**. Đây là đồ án cuối kỳ thạc sĩ CS.

- Code chính thức (tham khảo, MIT): https://github.com/taiyu-zhu/StepFinder @ `48d71c7`
- Ghi chú paper: [`docs/paper-notes.md`](docs/paper-notes.md) · Kế hoạch: [`docs/plan.md`](docs/plan.md) · Deviation: [`docs/deviations.md`](docs/deviations.md)
- Kết quả: [`experiments/tables/alg_main.md`](experiments/tables/alg_main.md) · Báo cáo: [`reports/`](reports/)

Ba nguồn số liệu luôn được tách riêng: **(a)** số trong paper, **(b)** kết quả chạy code chính thức, **(c)** kết quả của bản reimplement trong `src/`.

## Cấu trúc
```
scripts/fetch_data.sh         tải dữ liệu ở commit cố định (không commit dữ liệu vào repo)
scripts/check_overlap.py      kiểm tra trùng task giữa train và test
scripts/make_splits.py        tạo split train/val theo task + test_disjoint (đã chạy, kết quả commit)
src/stepfinder_reimpl/        bản reimplement (c): encode.py, model.py, data.py, metrics.py, train.py
tests/                        unit test (gồm test so khớp với model chính thức)
scripts/run_official.py       chạy code chính thức (b) trên cùng feature
scripts/run_all.sh            thí nghiệm chính; scripts/run_ablations.sh: ablation
scripts/make_tables.py        dựng bảng từ experiments/runs/
kaggle/                       notebook Kaggle (GPU) để encode + wrapper CLI
experiments/configs/          hyperparameter
experiments/splits/           split cố định và báo cáo trùng lặp
experiments/runs/             JSON từng lần chạy (nguồn của mọi con số trong bảng)
experiments/logs/             stdout của các lần chạy
experiments/tables/           bảng sinh tự động
reports/                      báo cáo cuối kỳ (tiếng Việt)
```

## Cách chạy
```bash
# 1. Môi trường (Python 3.12; torch 2.3.0 không hỗ trợ 3.13)
uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install torch==2.3.0 numpy==1.26.4 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple

# 2. Dữ liệu
./scripts/fetch_data.sh

# 3. Encode Qwen3-Embedding-0.6B (đã chạy trên CPU fp32, tổng cộng khoảng 3–3,5 giờ cho test + train trên 4 CPU;
#    xem docs/deviations.md E1). Có thể resume; checksum ở experiments/features_manifest.json
python -m src.stepfinder_reimpl.encode --model_path <thư mục model> --splits test train --out_dir features

# 4. Unit test
python -m pytest -q tests

# 5. Thí nghiệm chính (b)+(c), 2 protocol × 5 seed (~10 phút với 4 CPU), ablation, rồi dựng bảng
./scripts/run_all.sh && ./scripts/run_ablations.sh
python scripts/const_baseline.py
python scripts/make_tables.py > experiments/tables/alg_main.md
```
