# Kiểm chứng deviation M2 trên Hand-Crafted (nhiều seed)

Sinh bởi `scripts/make_table_hc_m2.py`. Chạy bằng `scripts/run_hc_m2.sh` (seed 0–4) cộng với seed 42 từ `experiments/runs/s42/`. Cấu hình HC theo Bảng 1 (`experiments/configs/hc_s42.json`), feature fp16 Kaggle T4. Test HC có 58 trajectory, nên 1 trajectory = 1,72 điểm. Đơn vị: %.

## Protocol paper

Seed đủ cả ba biến thể: [0, 1, 2, 3, 4, 42] (n = 6).

| Biến thể | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | seed 42 | Acc mean ± std | Acc@3 mean ± std | MRR@3 mean ± std |
|---|---|---|---|---|---|---|---|---|---|
| (c) PB theo T của trajectory (mặc định, Eq. 9) | 8.62 | 20.69 | 17.24 | 13.79 | 13.79 | 17.24 | 15.23 ± 4.14 | 29.02 ± 9.59 | 20.88 ± 6.19 |
| (c) PB theo T_max của batch (như code gốc) | 17.24 | 22.41 | 20.69 | 25.86 | 15.52 | 24.14 | 20.98 ± 3.99 | 35.06 ± 7.45 | 26.68 ± 4.27 |
| (b) code gốc | 17.24 | 25.86 | 24.14 | 22.41 | 15.52 | 24.14 | 21.55 ± 4.19 | 36.49 ± 7.35 | 27.78 ± 5.29 |

So sánh cặp theo seed (Acc, điểm %; t-test cặp hai phía, α = 0.05):

| So sánh | chênh TB ± std | t | có ý nghĩa? | số seed thắng / thua |
|---|---|---|---|---|
| posbias_batch − main | +5.75 ± 4.18 | 3.37 | có | 6 / 0 |
| official − main | +6.32 ± 2.60 | 5.97 | có | 6 / 0 |
| official − posbias_batch | +0.57 ± 2.60 | 0.54 | không | 2 / 1 |

## Protocol clean

Seed đủ cả ba biến thể: [0, 1, 2, 3, 4, 42] (n = 6).

| Biến thể | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | seed 42 | Acc mean ± std | Acc@3 mean ± std | MRR@3 mean ± std |
|---|---|---|---|---|---|---|---|---|---|
| (c) PB theo T của trajectory (mặc định, Eq. 9) | 8.62 | 10.34 | 12.07 | 6.90 | 5.17 | 13.79 | 9.48 ± 3.23 | 22.13 ± 2.29 | 14.66 ± 2.70 |
| (c) PB theo T_max của batch (như code gốc) | 6.90 | 20.69 | 12.07 | 12.07 | 5.17 | 15.52 | 12.07 ± 5.67 | 26.44 ± 5.94 | 17.96 ± 5.45 |
| (b) code gốc | 12.07 | 13.79 | 15.52 | 8.62 | 5.17 | 12.07 | 11.21 ± 3.74 | 25.29 ± 3.56 | 17.05 ± 3.46 |

So sánh cặp theo seed (Acc, điểm %; t-test cặp hai phía, α = 0.05):

| So sánh | chênh TB ± std | t | có ý nghĩa? | số seed thắng / thua |
|---|---|---|---|---|
| posbias_batch − main | +2.59 ± 4.46 | 1.42 | không | 3 / 1 |
| official − main | +1.72 ± 2.18 | 1.94 | không | 4 / 1 |
| official − posbias_batch | -0.86 ± 4.59 | -0.46 | không | 2 / 3 |

