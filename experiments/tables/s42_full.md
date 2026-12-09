# Tái lập toàn bộ thực nghiệm của paper, seed 42

Sinh tự động bởi `scripts/make_tables_s42.py` từ `experiments/runs/s42/`. Một seed (42, mặc định của `main.py` gốc), nên không có std; chênh lệch dưới khoảng 2–3 điểm (std đo được qua 5 seed ở `alg_main.md`) không có ý nghĩa thống kê. Feature: Qwen3-Embedding-0.6B fp16 encode trên Kaggle T4 (`features_gpu/`, checksum ở `experiments/features_manifest_gpu.json`).

## Bảng 2: Accuracy (%)

Paper: mean ± std (paper không nói số seed). Ở đây: một lần chạy, seed 42. *paper* = chọn checkpoint trên test như `main.py` gốc; *clean* = chọn trên validation tách theo task.

### Alg

| Method | Paper | (c) paper protocol | (c) clean protocol | (b) code gốc, paper | (b) code gốc, clean |
|---|---|---|---|---|---|
| Random | 15.08 ± 1.71 | 11.11 (lấy mẫu seed 42); kỳ vọng 12.00 | — | — | — |
| All-at-Once | 11.90 ± 1.59 | not run (cần API LLM) | — | — | — |
| Step-by-Step | 14.02 ± 1.21 | not run (cần API LLM) | — | — | — |
| Binary Search | 15.61 ± 1.21 | not run (cần API LLM) | — | — | — |
| All-at-Once (G) | 15.87 ± 2.86 | not run (cần API LLM) | — | — | — |
| Step-by-Step (G) | 20.11 ± 2.55 | not run (cần API LLM) | — | — | — |
| Binary Search (G) | 20.10 ± 2.00 | not run (cần API LLM) | — | — | — |
| BiGRU | 23.28 ± 0.99 | 30.16 | 20.63 | — | — |
| TCN | 24.34 ± 0.75 | 30.16 | 25.40 | — | — |
| Transformer | 24.87 ± 1.35 | 28.57 | 26.19 | — | — |
| **StepFinder** | 29.63 ± 1.50 | 29.37 | 21.43 | 33.33 | 24.60 |

### HC

| Method | Paper | (c) paper protocol | (c) clean protocol | (b) code gốc, paper | (b) code gốc, clean |
|---|---|---|---|---|---|
| Random | 4.60 ± 3.54 | 8.62 (lấy mẫu seed 42); kỳ vọng 4.16 | — | — | — |
| All-at-Once | 2.87 ± 1.99 | not run (cần API LLM) | — | — | — |
| Step-by-Step | 7.47 ± 2.63 | not run (cần API LLM) | — | — | — |
| Binary Search | 6.32 ± 1.00 | not run (cần API LLM) | — | — | — |
| All-at-Once (G) | 4.60 ± 2.64 | not run (cần API LLM) | — | — | — |
| Step-by-Step (G) | 6.90 ± 1.73 | not run (cần API LLM) | — | — | — |
| Binary Search (G) | 5.75 ± 1.00 | not run (cần API LLM) | — | — | — |
| BiGRU | 12.64 ± 2.15 | not run | not run | — | — |
| TCN | 10.35 ± 2.44 | not run | not run | — | — |
| Transformer | 9.19 ± 0.81 | not run | not run | — | — |
| **StepFinder** | 22.99 ± 2.15 | not run | not run | not run | not run |

## Bảng 3: Acc@K (%), paper protocol

Paper lấy Bảng 3 từ một cấu hình 'cân bằng nhất trên mọi metric' (Acc@1 khác Bảng 2). Ở đây dùng đúng checkpoint của Bảng 2.

### Alg

| Method | Paper Acc@1/2/3 | (c) Acc@1/2/3 | (c) clean Acc@1/2/3 |
|---|---|---|---|
| All-at-Once | 15.87 / 22.22 / 28.57 | not run | not run |
| BiGRU | 20.63 / 40.48 / 54.76 | 30.16 / 46.83 / 57.94 | 20.63 / 45.24 / 57.14 |
| TCN | 23.81 / 42.86 / 52.38 | 30.16 / 43.65 / 57.94 | 25.40 / 48.41 / 59.52 |
| Transformer | 25.40 / 41.27 / 56.35 | 28.57 / 46.03 / 65.08 | 26.19 / 47.62 / 63.49 |
| StepFinder | 28.84 / 45.24 / 60.31 | 29.37 / 41.27 / 58.73 | 21.43 / 43.65 / 55.56 |

### HC

| Method | Paper Acc@1/2/3 | (c) Acc@1/2/3 | (c) clean Acc@1/2/3 |
|---|---|---|---|
| All-at-Once | 12.07 / 15.52 / 18.97 | not run | not run |
| BiGRU | 15.52 / 17.24 / 17.24 | not run | not run |
| TCN | 12.07 / 15.52 / 18.97 | not run | not run |
| Transformer | 10.34 / 17.24 / 22.41 | not run | not run |
| StepFinder | 21.26 / 25.29 / 30.46 | not run | not run |

## Hình 3–4: Tolerance accuracy ±δ và MRR@3 (%), paper protocol

Paper chỉ có biểu đồ (không có bảng số), nên ở đây chỉ báo số của bản tái lập.

### Alg

| Method | ±1 | ±2 | ±3 | ±4 | ±5 | MRR@3 |
|---|---|---|---|---|---|---|
| Random (kỳ vọng) | 33.81 | 50.51 | 65.67 | 78.10 | 87.24 | 21.99 |
| BiGRU | 42.86 | 57.14 | 70.63 | 84.92 | 89.68 | 42.20 |
| TCN | 44.44 | 58.73 | 64.29 | 81.75 | 92.06 | 41.67 |
| Transformer | 47.62 | 65.87 | 72.22 | 87.30 | 92.06 | 43.65 |
| StepFinder (c) | 40.48 | 55.56 | 69.84 | 83.33 | 90.48 | 41.14 |
| StepFinder (b) | 47.62 | 64.29 | 73.81 | 83.33 | 90.48 | 45.11 |

### HC

| Method | ±1 | ±2 | ±3 | ±4 | ±5 | MRR@3 |
|---|---|---|---|---|---|---|
| Random (kỳ vọng) | 11.22 | 17.85 | 24.21 | 29.72 | 34.11 | 7.62 |
| BiGRU | not run | not run | not run | not run | not run | not run |
| TCN | not run | not run | not run | not run | not run | not run |
| Transformer | not run | not run | not run | not run | not run | not run |
| StepFinder (c) | not run | not run | not run | not run | not run | not run |
| StepFinder (b) | not run | not run | not run | not run | not run | not run |

## Bảng 4: chọn checkpoint theo từng metric (StepFinder, %)

Với *paper protocol*, mỗi epoch đều đã được đánh giá trên test (log trong `history`). Chọn epoch có Acc@K cao nhất (K = 1, 2, 3; epoch sớm nhất nếu hoà) và báo cả ba metric ở epoch đó, giống cách paper làm. Với clean protocol, chọn theo validation nên không có bảng này.

### Alg

| Tối ưu theo | Paper Acc@1/2/3 | (c) Acc@1/2/3 (epoch) | (b) Acc@1/2/3 (epoch) |
|---|---|---|---|
| Acc@1 | 29.63 / 43.65 / 60.84 | 29.37 / 41.27 / 58.73 (ep 13) | 33.33 / 50.00 / 60.32 (ep 16) |
| Acc@2 | 29.10 / 48.41 / 57.94 | 26.19 / 47.62 / 60.32 (ep 15) | 26.19 / 53.17 / 62.70 (ep 17) |
| Acc@3 | 26.98 / 46.83 / 64.81 | 23.81 / 44.44 / 61.11 (ep 6) | 25.40 / 47.62 / 65.08 (ep 21) |

### HC

| Tối ưu theo | Paper Acc@1/2/3 | (c) Acc@1/2/3 (epoch) | (b) Acc@1/2/3 (epoch) |
|---|---|---|---|
| Acc@1 | 22.99 / 26.44 / 29.89 | not run | not run |
| Acc@2 | 20.69 / 28.16 / 31.03 | not run | not run |
| Acc@3 | 16.67 / 25.29 / 35.06 | not run | not run |

## Bảng 5: Ablation (Accuracy %)

| Biến thể | Alg paper | Alg (c) paper | Alg (c) clean | HC paper | HC (c) paper | HC (c) clean |
|---|---|---|---|---|---|---|
| Encoder LSTM | 25.93 | 28.57 | 26.98 | 9.20 | not run | not run |
| Encoder BiGRU | 26.19 | 28.57 | 19.05 | 17.82 | not run | not run |
| Encoder Transformer | 26.45 | 11.90 | 20.63 | 16.67 | not run | not run |
| w/o TFE | 25.13 | 23.02 | 19.05 | 12.64 | not run | not run |
| w/o ASI | 27.51 | 30.16 | 23.02 | 18.97 | not run | not run |
| w/o AI | 28.04 | 31.75 | 26.19 | 19.54 | not run | not run |
| w/o MsDiff | 29.37 | 26.98 | 22.22 | 19.54 | not run | not run |
| w/o PB | 26.98 | 28.57 | 26.98 | 20.11 | not run | not run |
| w/o TCLoss | 25.13 | 27.78 | 15.87 | 16.67 | not run | not run |
| PB theo T_max của batch (như code gốc) | — | 26.19 | 24.60 | — | not run | not run |
| **Đầy đủ** | 29.63 | 29.37 | 21.43 | 22.99 | not run | not run |

## Bảng 6: hiệu năng mỗi trajectory test (StepFinder)

Paper: RTX 3080 Ti. Ở đây: Kaggle Tesla T4, fp16; thời gian = encode mọi step (content + tên agent, không cache) + một lần forward, bỏ lần warm-up. Từ `experiments/runs/kaggle_hc/efficiency.json`.

| Subset | Paper input tokens | Đo input tokens | Output tokens | Paper thời gian (s) | Đo thời gian TB (s) | Đo trung vị (s) |
|---|---|---|---|---|---|---|
| Alg | 3,289.35 | not run | 0 | 0.61 | not run | not run |
| HC | 19,257.17 | not run | 0 | 3.56 | not run | not run |

## Hình 5: độ nhạy hyperparameter (Accuracy %, (c))

Mỗi lần chỉ đổi một tham số, các tham số khác giữ mặc định của subset (Bảng 1). Paper chỉ có biểu đồ. Ô in đậm là giá trị mặc định.

### Alg, paper protocol

| Tham số | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| alpha | **29.37** | 30.95 | 26.98 | 23.81 | 27.78 | 30.95 | 33.33 | 26.19 | 27.78 |
| beta | 31.75 | 28.57 | 26.98 | 29.37 | 28.57 | 26.98 | 27.78 | 27.78 | **29.37** |
| gamma | 24.60 | 26.98 | 30.95 | **29.37** | 26.19 | 29.37 | 30.16 | 28.57 | 31.75 |
| lambda | 27.78 | 32.54 | 28.57 | 28.57 | 27.78 | 29.37 | 29.37 | 27.78 | **29.37** |

### Alg, clean protocol

| Tham số | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| alpha | **21.43** | 22.22 | 21.43 | 22.22 | 19.05 | 20.63 | 21.43 | 21.43 | 20.63 |
| beta | 21.43 | 26.98 | 23.02 | 23.02 | 23.02 | 19.84 | 19.05 | 25.40 | **21.43** |
| gamma | 23.02 | 22.22 | 26.98 | **21.43** | 19.84 | 20.63 | 22.22 | 25.40 | 23.02 |
| lambda | 25.40 | 26.19 | 26.98 | 26.19 | 24.60 | 21.43 | 22.22 | 23.02 | **21.43** |

### HC, paper protocol

| Tham số | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| alpha | not run | not run | **not run** | not run | not run | not run | not run | not run | not run |
| beta | **not run** | not run | not run | not run | not run | not run | not run | not run | not run |
| gamma | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| lambda | not run | not run | not run | not run | not run | not run | not run | not run | not run |

### HC, clean protocol

| Tham số | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| alpha | not run | not run | **not run** | not run | not run | not run | not run | not run | not run |
| beta | **not run** | not run | not run | not run | not run | not run | not run | not run | not run |
| gamma | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| lambda | not run | not run | not run | not run | not run | not run | not run | not run | not run |

