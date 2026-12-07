# Kết quả chính: Who&When Algorithm-Generated

Sinh tự động bởi `scripts/make_tables.py` từ `experiments/runs/`. Đơn vị %, mean ± std (độ lệch chuẩn mẫu) qua các seed. *paper protocol* = chọn checkpoint trên test (giống `main.py` gốc); *clean protocol* = chọn trên validation tách theo task, test đánh giá một lần.

## test đầy đủ (126)

| Nguồn | Protocol | seeds | acc | acc@2 | acc@3 | mrr@3 | tol1 | tol3 | tol5 | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) paper | không nói | ? | 29.63 ± 1.50 | 45.24 | 60.31 | ≈ 50 | — | — | — | — |
| (b) official | paper | 0,1,2,3,4 | 29.37 ± 2.63 | 47.78 ± 3.09 | 61.75 ± 3.98 | 43.23 ± 2.44 | 44.92 ± 3.75 | 74.13 ± 3.83 | 90.79 ± 1.20 | 15.8 |
| (b) official | clean | 0,1,2,3,4 | 24.92 ± 3.25 | 43.97 ± 2.14 | 60.95 ± 2.83 | 40.11 ± 2.40 | 39.21 ± 1.74 | 73.02 ± 1.12 | 89.52 ± 1.30 | 16.6 |
| (c) reimpl | paper | 0,1,2,3,4 | 29.52 ± 2.34 | 47.14 ± 3.58 | 61.59 ± 1.74 | 43.15 ± 1.92 | 43.49 ± 1.98 | 74.92 ± 1.74 | 90.79 ± 2.35 | 14.0 |
| (c) reimpl | clean | 0,1,2,3,4 | 22.86 ± 2.34 | 42.54 ± 3.95 | 59.21 ± 2.07 | 38.25 ± 2.20 | 39.37 ± 3.95 | 75.56 ± 2.77 | 90.79 ± 1.44 | 16.6 |

## test_disjoint (111)

| Nguồn | Protocol | seeds | acc | acc@2 | acc@3 | mrr@3 | tol1 | tol3 | tol5 | best epoch |
|---|---|---|---|---|---|---|---|---|---|---|
| (b) official | paper | 0,1,2,3,4 | 28.83 ± 1.91 | 44.86 ± 2.33 | 58.92 ± 3.41 | 41.53 ± 1.83 | 45.23 ± 3.21 | 72.61 ± 3.75 | 90.45 ± 1.37 | 15.8 |
| (b) official | clean | 0,1,2,3,4 | 25.41 ± 4.24 | 42.34 ± 2.38 | 58.92 ± 3.22 | 39.40 ± 3.36 | 40.18 ± 3.29 | 71.53 ± 1.37 | 89.19 ± 1.69 | 16.6 |
| (c) reimpl | paper | 0,1,2,3,4 | 28.83 ± 2.11 | 45.05 ± 3.06 | 58.92 ± 2.35 | 41.56 ± 2.04 | 42.88 ± 1.51 | 73.69 ± 2.50 | 90.63 ± 2.67 | 14.0 |
| (c) reimpl | clean | 0,1,2,3,4 | 22.34 ± 2.33 | 39.10 ± 4.83 | 55.50 ± 2.43 | 36.19 ± 2.33 | 38.92 ± 4.57 | 74.05 ± 2.95 | 90.45 ± 1.97 | 16.6 |

## Baseline hằng số (luôn dự đoán step k, 0-based)

Từ `experiments/runs/baselines/const_step.json` (`scripts/const_baseline.py`).

| Chọn k trên | k | acc test (126) | acc test_disjoint (111) |
|---|---|---|---|
| train_full | 6 | 4.76 | 4.50 |
| train_split | 4 | 8.73 | 7.21 |
| val | 5 | 11.11 | 10.81 |

Tham khảo (nhìn test, KHÔNG hợp lệ để so sánh): k=0: 15.87, k=1: 26.98, k=2: 8.73, k=3: 10.32, k=4: 8.73.

## Ablation trên (c), Accuracy %

Đầy đủ = các run chính của (c). Số paper từ Bảng 5 (paper không nói protocol chọn checkpoint).

| Biến thể | paper Bảng 5 | (c) paper protocol | (c) clean protocol | (c) clean, test_disjoint |
|---|---|---|---|---|
| Đầy đủ (mặc định của (c)) | 29.63 | 29.52 ± 2.34 | 22.86 ± 2.34 | 22.34 ± 2.33 |
| Position bias theo T_max của batch (như code gốc) | — | 30.16 ± 2.63 | 23.17 ± 2.20 | 23.24 ± 3.21 |
| w/o PB (γ = 0) | 26.98 | 28.73 ± 3.34 | 24.76 ± 4.43 | 23.96 ± 3.75 |
| w/o MsDiff (β = 0) | 29.37 | 29.37 ± 2.31 | 23.81 ± 4.05 | 22.88 ± 4.06 |
| w/o TCLoss (λ = 0) | 25.13 | 29.68 ± 3.79 | 24.92 ± 2.89 | 23.42 ± 2.38 |
| w/o ASI | 27.51 | 26.98 ± 1.77 | 23.65 ± 3.14 | 23.78 ± 3.91 |
| w/o AI (bỏ agent bias + gating) | 28.04 | 28.57 ± 3.17 | 26.51 ± 2.55 | 25.95 ± 2.42 |
| w/o TFE (thay BiLSTM bằng Linear) | 25.13 | 25.08 ± 0.71 | 20.48 ± 2.41 | 17.84 ± 1.95 |

Nguồn số paper: acc: Bảng 2; acc@2: Bảng 3 (cấu hình 'cân bằng', Acc@1 = 28.84); acc@3: Bảng 3; mrr@3: Hình 4 (đọc từ biểu đồ).

