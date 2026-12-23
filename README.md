# stepfinder-reimpl

Tái lập (reimplementation) paper **StepFinder: A Temporal Semantic Framework for Failure Attribution in Multi-Agent Systems** (KDD 2026, [arXiv:2606.03467](https://arxiv.org/abs/2606.03467)) trên **Who&When Algorithm-Generated** (5 seed, hai protocol), cùng một đợt tái lập toàn bộ thực nghiệm của paper với seed 42 trên cả Algorithm-Generated và Hand-Crafted. Đây là đồ án cuối kỳ thạc sĩ CS.

- Code chính thức (tham khảo, MIT): https://github.com/taiyu-zhu/StepFinder @ `48d71c7`
- Tài liệu ôn tập thuyết trình: [`on-tap/`](on-tap/)
- Ghi chú paper: [`docs/paper-notes.md`](docs/paper-notes.md) · Kế hoạch: [`docs/plan.md`](docs/plan.md) · Deviation: [`docs/deviations.md`](docs/deviations.md)
- Kết quả: [`experiments/tables/alg_main.md`](experiments/tables/alg_main.md) (5 seed, Alg) · [`experiments/tables/s42_full.md`](experiments/tables/s42_full.md) (seed 42, toàn bộ Bảng 2–6 và Hình 3–5, cả hai subset) · [`experiments/tables/hc_m2.md`](experiments/tables/hc_m2.md) (kiểm chứng M2 trên HC, 6 seed) · [`experiments/tables/hc_m2.md`](experiments/tables/hc_m2.md) (kiểm chứng M2 trên HC, 6 seed) · Báo cáo: [`reports/`](reports/)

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
scripts/run_s42.sh            seed 42: baseline, ablation, encoder, độ nhạy (alg|hc); scripts/make_tables_s42.py
kaggle/offline/               kernel Kaggle offline (T4): encode fp16, đo Bảng 6 (run_kernel_hc.py)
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

# 6. Seed 42, toàn bộ paper (feature fp16 từ Kaggle trong features_gpu/, checksum ở experiments/features_manifest_gpu.json)
KERNEL=hc bash kaggle/offline/push_offline.sh       # encode Hand-Crafted + đo Bảng 6 trên T4
python scripts/random_baseline.py Algorithm-Generated; python scripts/random_baseline.py Hand-Crafted
bash scripts/run_s42.sh alg 4 && bash scripts/run_s42.sh hc 4
python scripts/make_tables_s42.py > experiments/tables/s42_full.md
bash scripts/run_hc_m2.sh 4 && python scripts/make_table_hc_m2.py > experiments/tables/hc_m2.md   # kiểm chứng M2, seed 0-4
```
