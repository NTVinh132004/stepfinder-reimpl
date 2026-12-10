# Báo cáo đồ án: Tái lập StepFinder trên Who&When (Algorithm-Generated, kèm Hand-Crafted)

**Paper:** *StepFinder: A Temporal Semantic Framework for Failure Attribution in Multi-Agent Systems*, KDD 2026, arXiv:2606.03467.

**Code chính thức:** taiyu-zhu/StepFinder @ `48d71c7` (giấy phép MIT).

**Repo này:** bản reimplement trong `src/` cùng toàn bộ log, cấu hình và bảng kết quả trong `experiments/`.

Mọi con số dưới đây lấy từ `experiments/tables/alg_main.md`. Bảng đó được sinh tự động từ các file JSON trong `experiments/runs/`. Số liệu có ba nguồn, không trộn lẫn:

- **(a)** số in trong paper;
- **(b)** kết quả chạy code chính thức;
- **(c)** kết quả bản em tự viết lại.

---

## 1. Tóm tắt

| | Accuracy Alg (%) |
|---|---|
| (a) Paper, Bảng 2 | 29.63 ± 1.50 |
| (b) Code gốc, chọn checkpoint trên test (như `main.py`) | 29.37 ± 2.63 |
| (c) Reimplement, chọn checkpoint trên test | 29.52 ± 2.34 |
| (b) Code gốc, chọn checkpoint trên validation | 24.92 ± 3.25 |
| (c) Reimplement, chọn checkpoint trên validation | 22.86 ± 2.34 |

Mỗi dòng (b) và (c) là trung bình ± độ lệch chuẩn của 5 seed.

- **Tái lập được con số của paper**, với điều kiện dùng đúng quy trình của code gốc: sau mỗi epoch đánh giá trên test, rồi giữ epoch có test accuracy cao nhất. Bản tự viết lại cho kết quả gần như trùng với code gốc.
- **Con số đó lạc quan.** Nếu chọn checkpoint trên một tập validation tách theo task, accuracy giảm khoảng 4,5–6,7 điểm, về mức ngang các baseline BiGRU, TCN và Transformer mà paper báo (23–25%).
- Những ý chính của paper chưa được xác nhận dưới protocol sạch. Đó là StepFinder vượt rõ các baseline học máy, và các thành phần đều đóng góp vào kết quả. Ablation (mục 5) cho thấy chỉ BiLSTM (TFE) có đóng góp nhất quán. Bỏ temporal consistency loss, position bias hoặc thông tin agent không làm giảm accuracy, trái với Bảng 5 của paper.

- **Tái lập toàn bộ paper với seed 42, cả hai subset (mục 5b).** Code gốc tái lập được Bảng 2 trên HC (24.14 so với 22.99). Các baseline BiGRU, TCN và Transformer, khi train trên cùng feature và cùng protocol, ngang StepFinder chứ không thua 5–6 điểm như paper báo. Số token của Bảng 6 khớp paper. Không chạy baseline LLM, vì cần API trả phí.

## 2. Bài toán và phương pháp (tóm tắt)

**Bài toán.** Who&When step-level failure attribution: cho log của một hệ multi-agent đã chạy thất bại, tìm **bước** (step) đầu tiên gây ra thất bại. Metric chính là Accuracy (top-1 đúng step), kèm Acc@K, MRR@3 và Tolerance Acc ±δ.

**Phương pháp.** StepFinder là một mô hình nhẹ, huấn luyện có giám sát, chạy trên embedding đã đóng băng:

1. Mỗi step được encode bằng Qwen3-Embedding-0.6B. Nội dung lấy 128 chiều đầu, tên agent lấy 32 chiều đầu.
2. **TFE:** LayerNorm → BiLSTM 2 lớp → LayerNorm.
3. **ASI:** multi-head attention có cộng thêm bias α·cos(agent_i, agent_j), sau đó là agent gating.
4. **Scoring:** MLP + β·(sai phân đa thang trên chuỗi biểu diễn) + γ·(position bias ưu tiên step sớm).
5. **Loss:** Cross-entropy cộng λ·temporal consistency (dự đoán biểu diễn của step kế tiếp).

Chi tiết từng phương trình và các điểm code gốc khác paper nằm trong `docs/paper-notes.md`.

## 3. Thiết lập tái lập

**Dữ liệu.**
- Test: 126 trajectory Algorithm-Generated của Who&When, lấy từ repo Who&When @ `b2bae5c`.
- Train: 1.564 trajectory do tác giả sinh lại, lấy từ repo StepFinder.
- Dữ liệu không được commit vào repo; `scripts/fetch_data.sh` tải ở commit cố định.

**Embedding.**
- Qwen3-Embedding-0.6B, last-token pooling, không chuẩn hoá, `max_length` 8192, giống code gốc.
- Kết quả chính chạy trên **CPU ở fp32**, trong khi code gốc chạy GPU ở fp16 (deviation E1). Sau đó em chạy lại toàn bộ trên **Kaggle 2× T4 ở fp16** để kiểm tra (mục 4.4).
- (b) và (c) dùng **cùng một** file feature (checksum ở `experiments/features_manifest.json`), nên so sánh giữa (b) và (c) là công bằng.

**Hyperparameter.** Theo Bảng 1 của paper, trùng với default của `main.py`:
- lr 1e-3, α 0.1, β 0.9, γ 0.4, λ 0.9, S = {1, 2};
- AdamW, weight decay 1e-5, batch 16, tối đa 50 epoch, patience 10, gradient clip 1.0.

**Hai protocol đánh giá.**
- *Paper protocol:* train trên toàn bộ 1.564 trajectory. Sau mỗi epoch đánh giá test, giữ epoch có test accuracy cao nhất, early-stop theo test. Đây chính là `main.py` gốc.
- *Clean protocol:* tách train theo task (seed 0): 74 task / 1.330 trajectory để train, 13 task / 234 trajectory để validation. Chọn epoch và early-stop theo validation accuracy, rồi đánh giá test đúng một lần. Split được cố định và commit trước khi chạy bất kỳ thí nghiệm nào.

**Seed.** 5 seed (0–4) cho mỗi ô. Báo mean ± std (độ lệch chuẩn mẫu).

**Tập test_disjoint.** Theo paper, train và test "tách biệt hoàn toàn ở mức task". Khi kiểm tra, em thấy **15/126 file test** có cùng câu hỏi và cùng đáp án với một task trong train (sau khi bỏ dòng đường dẫn file đính kèm). Vì vậy em báo thêm kết quả trên 111 file còn lại.

**Phần cứng.** Container 4 CPU, không GPU: mỗi lần train mất khoảng 2 phút (1 thread, 4 job song song). Lần chạy lại trên Kaggle dùng 2× Tesla T4 (torch 2.11, CUDA 13), mỗi lần train khoảng 40–55 giây.

## 4. Kết quả chính

### 4.1 Test đầy đủ (126 trajectory), %

| Nguồn | Protocol | Acc | Acc@2 | Acc@3 | MRR@3 | Tol ±1 | Tol ±3 | Tol ±5 | Epoch được chọn |
|---|---|---|---|---|---|---|---|---|---|
| (a) paper | không nói | 29.63 ± 1.50 | 45.24 | 60.31 | ≈ 50 | — | — | — | — |
| (b) code gốc | paper | 29.37 ± 2.63 | 47.78 ± 3.09 | 61.75 ± 3.98 | 43.23 ± 2.44 | 44.92 ± 3.75 | 74.13 ± 3.83 | 90.79 ± 1.20 | 15.8 |
| (b) code gốc | clean | 24.92 ± 3.25 | 43.97 ± 2.14 | 60.95 ± 2.83 | 40.11 ± 2.40 | 39.21 ± 1.74 | 73.02 ± 1.12 | 89.52 ± 1.30 | 16.6 |
| (c) reimpl | paper | 29.52 ± 2.34 | 47.14 ± 3.58 | 61.59 ± 1.74 | 43.15 ± 1.92 | 43.49 ± 1.98 | 74.92 ± 1.74 | 90.79 ± 2.35 | 14.0 |
| (c) reimpl | clean | 22.86 ± 2.34 | 42.54 ± 3.95 | 59.21 ± 2.07 | 38.25 ± 2.20 | 39.37 ± 3.95 | 75.56 ± 2.77 | 90.79 ± 1.44 | 16.6 |

Ghi chú về số của paper:
- Acc@2 và Acc@3 lấy từ Bảng 3. Bảng đó dùng một cấu hình "cân bằng nhất trên mọi metric", có Acc@1 = 28.84.
- MRR@3 ≈ 50 là em đọc từ biểu đồ Hình 4.

### 4.2 test_disjoint (111 trajectory), %

| Nguồn | Protocol | Acc | Acc@3 | MRR@3 |
|---|---|---|---|---|
| (b) code gốc | paper | 28.83 ± 1.91 | 58.92 ± 3.41 | 41.53 ± 1.83 |
| (b) code gốc | clean | 25.41 ± 4.24 | 58.92 ± 3.22 | 39.40 ± 3.36 |
| (c) reimpl | paper | 28.83 ± 2.11 | 58.92 ± 2.35 | 41.56 ± 2.04 |
| (c) reimpl | clean | 22.34 ± 2.33 | 55.50 ± 2.43 | 36.19 ± 2.33 |

Bỏ 15 file trùng task chỉ làm accuracy thay đổi chưa tới 1 điểm. Phần trùng lặp tồn tại thật nhưng **không** phải nguyên nhân chính khiến con số cao.

### 4.3 Baseline hằng số và phân phối nhãn

Phân phối nhãn của train và test lệch nhau:
- Bước lỗi trung bình là **3,0** ở test nhưng **8,0** ở train.
- Ở test, step 1 (0-based) là bước lỗi của **34/126 file (27,0%)**.

Baseline "luôn dự đoán step k":

| k được chọn trên | k | Acc test | Acc test_disjoint |
|---|---|---|---|
| toàn bộ train | 6 | 4.76 | 4.50 |
| phần train của split | 4 | 8.73 | 7.21 |
| validation | 5 | 11.11 | 10.81 |
| *(nhìn test — không hợp lệ)* | 1 | 26.98 | — |

Hai điều rút ra từ bảng này:
- Mô hình học được tín hiệu thật. Dưới clean protocol, nó đạt 23–25%, cao hơn hẳn mọi baseline hằng số chọn mà không nhìn test (5–11%).
- Mặt khác, riêng việc biết trước "nên đoán step 1" đã cho 27%, gần bằng con số của paper. Đây là bối cảnh cần nhớ khi đọc mọi con số trên Alg.

Trước khi chạy ablation, em đoán rằng position bias (γ) được lợi nhờ sự lệch này. **Ablation ở mục 5 không ủng hộ giả thuyết đó:** tắt position bias không làm giảm accuracy.

### 4.4 Chạy lại trên Kaggle GPU (2× T4, fp16)

Kernel `kaggle/offline/run_kernel.py` chạy không cần internet, tổng thời gian 5.656 giây. Nó encode lại toàn bộ dữ liệu ở fp16 bằng **cả** `encode.py` của repo **và** `feature_construction.py` gốc, rồi chạy lại 4 ô chính, mỗi ô 5 seed. Kết quả nằm ở `experiments/runs/kaggle_gpu/`, log ở `experiments/logs/kaggle_gpu/`.

**Feature:**
- `encode.py` và `feature_construction.py` gốc cho ra feature **giống hệt nhau** (chênh lệch tuyệt đối lớn nhất 0.0 trên cả 1.690 file, nhãn khớp 100%). Như vậy, việc (b) dùng chung feature với (c) (deviation E2) không làm sai lệch gì.
- So feature fp16 (GPU) với fp32 (CPU): cosine nhỏ nhất 0,99999. Chênh lệch tuyệt đối lớn nhất là 0,086, trong khi giá trị tuyệt đối trung bình của feature khoảng 2,8. Đây chỉ là sai số làm tròn của fp16.

**Accuracy, test 126, %:**

| Nguồn | Protocol | CPU fp32 | Kaggle T4 fp16 |
|---|---|---|---|
| (b) code gốc | paper | 29.37 ± 2.63 | 28.41 ± 1.18 |
| (b) code gốc | clean | 24.92 ± 3.25 | 22.06 ± 0.87 |
| (c) reimpl | paper | 29.52 ± 2.34 | 28.10 ± 3.10 |
| (c) reimpl | clean | 22.86 ± 2.34 | 23.33 ± 3.44 |

Tất cả chênh lệch giữa CPU và GPU (0,5–2,9 điểm) đều nằm trong khoảng 1 std. Feature gần như trùng nhau, nên phần chênh còn lại chủ yếu đến từ thứ tự phép tính trên GPU so với CPU, cộng với nhiễu do chỉ có 5 seed. Kết luận chính vẫn giữ nguyên trên GPU:
- Dưới paper protocol, kết quả sát paper (28–29%).
- Dưới clean protocol, kết quả giảm khoảng 5–6 điểm (22–23%).

Bảng đầy đủ mọi metric nằm ở `experiments/tables/alg_main.md`.

## 5. Ablation (bản (c))

**Thiết lập.** Mỗi biến thể chạy 5 seed × 2 protocol (`scripts/run_ablations.sh`, kết quả ở `experiments/runs/ablation/`). Số liệu là Accuracy %, mean ± std.

| Biến thể | (a) paper, Bảng 5 | (c) paper protocol | (c) clean protocol | (c) clean, test_disjoint |
|---|---|---|---|---|
| Đầy đủ | 29.63 | 29.52 ± 2.34 | 22.86 ± 2.34 | 22.34 ± 2.33 |
| Position bias theo T_max của batch (như code gốc) | — | 30.16 ± 2.63 | 23.17 ± 2.20 | 23.24 ± 3.21 |
| w/o PB (γ = 0) | 26.98 | 28.73 ± 3.34 | 24.76 ± 4.43 | 23.96 ± 3.75 |
| w/o MsDiff (β = 0) | 29.37 | 29.37 ± 2.31 | 23.81 ± 4.05 | 22.88 ± 4.06 |
| w/o TCLoss (λ = 0) | 25.13 | 29.68 ± 3.79 | 24.92 ± 2.89 | 23.42 ± 2.38 |
| w/o ASI | 27.51 | 26.98 ± 1.77 | 23.65 ± 3.14 | 23.78 ± 3.91 |
| w/o AI (bỏ agent bias + gating) | 28.04 | 28.57 ± 3.17 | 26.51 ± 2.55 | 25.95 ± 2.42 |
| w/o TFE (BiLSTM → Linear) | 25.13 | 25.08 ± 0.71 | 20.48 ± 2.41 | 17.84 ± 1.95 |

**Nhận xét.** Với 5 seed và std 2–4 điểm, chênh lệch dưới khoảng 3 điểm khó phân biệt với nhiễu.

1. **TFE (BiLSTM) là thành phần duy nhất có đóng góp nhất quán.** Bỏ nó làm giảm khoảng 4,4 điểm dưới paper protocol, khớp với Bảng 5 (25.13). Dưới clean protocol nó giảm 2,4 điểm, và 4,5 điểm trên test_disjoint.
2. **ASI:** bỏ đi làm giảm 2,5 điểm dưới paper protocol, khớp hướng với paper (27.51). Dưới clean protocol thì không thấy giảm.
3. **Temporal consistency loss:** paper báo bỏ nó làm giảm 4,5 điểm (29.63 → 25.13). Bản tái lập **không thấy hiệu ứng này** ở cả hai protocol (29.68 và 24.92). Đây là điểm lệch rõ nhất so với paper. Có một khả năng em nêu ra mà chưa kiểm chứng: L_temporal có độ lớn khoảng 10², lấn át CE (deviation M6), nên tắt nó chủ yếu làm mô hình hội tụ sớm hơn (epoch được chọn ở clean protocol trung bình 9 so với 16,6) chứ không làm kết quả kém đi.
4. **Position bias (PB), multi-scale diff (MsDiff), agent information (AI):** bỏ từng cái đều **không** làm giảm accuracy, ở cả hai protocol. Dưới clean protocol, bỏ AI còn cho kết quả tốt nhất (26.51 so với 22.86; Welch t ≈ 2,4, p ≈ 0,05 với n = 5, chỉ ở mức biên).
5. **Position bias theo batch hay theo trajectory:** không tạo khác biệt đo được (30.16 so với 29.52). Lỗi này của code gốc tồn tại, nhưng không ảnh hưởng đến kết luận.

Tóm lại, dưới paper protocol, ablation tái lập được hướng tác động của TFE và ASI. Nó **không** tái lập được tác động của TCLoss, PB và AI. Dưới clean protocol, ngoài TFE, không thành phần nào cho thấy đóng góp có ý nghĩa.

## 5b. Tái lập toàn bộ thực nghiệm của paper, seed 42, cả hai subset

**Phạm vi.** Mỗi ô chạy đúng một lần với seed 42 (mặc định của `main.py` gốc), trên feature fp16 encode bằng Kaggle T4, ở cả Algorithm-Generated (Alg) lẫn Hand-Crafted (HC). Các thí nghiệm gồm:
- Bảng 2: baseline Random, BiGRU, TCN, Transformer và StepFinder.
- Bảng 3: Acc@K.
- Hình 3–4: tolerance accuracy và MRR@3.
- Bảng 4: chọn checkpoint theo từng metric.
- Bảng 5: ablation, kèm biến thể encoder LSTM / BiGRU / Transformer.
- Bảng 6: số token và thời gian suy luận.
- Hình 5: độ nhạy của α, β, γ, λ trên lưới 0.1–0.9.

**Không chạy:** baseline LLM (All-at-Once, Step-by-Step, Binary Search, cần API GPT-4o trả phí) và Bảng 7 (số trích từ các paper khác).

**Nguồn số liệu.** Bảng đầy đủ nằm ở `experiments/tables/s42_full.md`, sinh bởi `scripts/make_tables_s42.py`. Script chạy là `scripts/run_s42.sh`. Kết quả ở `experiments/runs/s42/`, log ở `experiments/logs/s42/`. Mỗi file kết quả lưu các override cấu hình, và em đã kiểm tra lại: không có lần chạy nào sai cấu hình. Các điểm khác paper ghi ở `docs/deviations.md`, mục S1–S9.

**Lưu ý về nhiễu.** Chỉ có một seed nên không có std.
- Trên Alg, std đo qua 5 seed là 2–3 điểm.
- Trên HC, test chỉ có 58 trajectory, nên **một trajectory = 1,72 điểm**. Chênh lệch dưới khoảng 5 điểm trên HC không đủ để kết luận.

### Bảng 2 (Accuracy %, seed 42)

| Method | Alg paper | Alg (c) paper / clean | Alg (b) paper / clean | HC paper | HC (c) paper / clean | HC (b) paper / clean |
|---|---|---|---|---|---|---|
| Random | 15.08 | 12.00 (kỳ vọng) | — | 4.60 | 4.16 (kỳ vọng) | — |
| BiGRU | 23.28 | 30.16 / 20.63 | — | 12.64 | 22.41 / 13.79 | — |
| TCN | 24.34 | 30.16 / 25.40 | — | 10.35 | 13.79 / 13.79 | — |
| Transformer | 24.87 | 28.57 / 26.19 | — | 9.19 | 13.79 / 12.07 | — |
| **StepFinder** | 29.63 | 29.37 / 21.43 | 33.33 / 24.60 | 22.99 | 17.24 / 13.79 | 24.14 / 12.07 |

**Nhận xét:**
1. **Dưới paper protocol, StepFinder tái lập được.** Trên Alg, (c) đạt 29.37 và (b) đạt 33.33, so với 29.63 của paper. Trên HC, code gốc (b) đạt 24.14, so với 22.99 của paper.
2. **Trên HC, bản (c) mặc định thấp hơn (b)** (17.24 so với 24.14). Biến thể "PB theo T_max của batch", tức đúng cách code gốc làm (deviation M2), cho **đúng 24.14**. Em đã kiểm chứng giả thuyết này bằng 5 seed thêm (0–4), xem mục 5c bên dưới: dưới paper protocol, M2 giải thích gần như toàn bộ khoảng chênh.
3. **Ưu thế so với baseline học máy không được tái lập.** Dùng cùng feature, cùng lịch train và cùng protocol, BiGRU, TCN và Transformer đạt 28–30% trên Alg dưới paper protocol, ngang StepFinder. Dưới clean protocol, chúng còn nhỉnh hơn (20.6–26.2 so với 21.4). Trên HC, BiGRU đạt 22.41 dưới paper protocol, cao hơn StepFinder (c). Dưới clean protocol, mọi phương pháp trên HC đều ở mức 12–14%. Các baseline trong paper thấp hơn hẳn (Alg 23–25, HC 9–13), có thể do paper train chúng với cấu hình kém hơn. Paper không công bố code baseline (deviation S4).
4. **Random:** kỳ vọng giải tích trên Alg là 12.00, thấp hơn 15.08 của paper (deviation S6).

### Bảng 4: chọn checkpoint theo metric (paper protocol)

Hiện tượng paper mô tả xuất hiện ở cả hai subset: epoch tốt nhất cho Acc@1 khác epoch tốt nhất cho Acc@2 và Acc@3.
- Alg (b): epoch tối ưu Acc@1 cho 33.33 / 50.00 / 60.32. Epoch tối ưu Acc@3 cho 25.40 / 47.62 / 65.08.
- HC (b): epoch tối ưu Acc@1 cho 24.14 / 29.31 / 34.48. Epoch tối ưu Acc@3 cho 15.52 / 24.14 / 34.48.

Bảng này chỉ dựng được vì mỗi epoch đều được đánh giá trên test. Đây chính là việc chọn checkpoint trên test đã nêu ở mục 4.

### Bảng 5: ablation (Accuracy %, seed 42)

| Biến thể | Alg paper | Alg (c) paper / clean | HC paper | HC (c) paper / clean |
|---|---|---|---|---|
| Đầy đủ | 29.63 | 29.37 / 21.43 | 22.99 | 17.24 / 13.79 |
| Encoder LSTM | 25.93 | 28.57 / 26.98 | 9.20 | 10.34 / 8.62 |
| Encoder BiGRU | 26.19 | 28.57 / 19.05 | 17.82 | 18.97 / 13.79 |
| Encoder Transformer | 26.45 | 11.90 / 20.63 | 16.67 | 8.62 / 12.07 |
| w/o TFE | 25.13 | 23.02 / 19.05 | 12.64 | 12.07 / 12.07 |
| w/o ASI | 27.51 | 30.16 / 23.02 | 18.97 | 12.07 / 6.90 |
| w/o AI | 28.04 | 31.75 / 26.19 | 19.54 | 24.14 / 13.79 |
| w/o MsDiff | 29.37 | 26.98 / 22.22 | 19.54 | 12.07 / 12.07 |
| w/o PB | 26.98 | 28.57 / 26.98 | 20.11 | 17.24 / 15.52 |
| w/o TCLoss | 25.13 | 27.78 / 15.87 | 16.67 | 17.24 / 18.97 |
| PB theo T_max của batch (code gốc) | — | 26.19 / 24.60 | — | 24.14 / 15.52 |

**Nhận xét:**
- **Khớp với paper:**
  - Bỏ TFE làm giảm accuracy ở cả hai subset.
  - Encoder LSTM một chiều rất kém trên HC (10.34, paper báo 9.20). Đây là kết quả khớp paper rõ nhất.
  - Trên HC, bỏ ASI hoặc MsDiff làm giảm khoảng 5 điểm dưới paper protocol, cùng hướng với paper.
- **Không khớp với paper:**
  - Bỏ AI, PB hoặc TCLoss không làm giảm accuracy một cách nhất quán, giống kết luận 5 seed ở mục 5.
  - Encoder Transformer cho 11.90 trên Alg dưới paper protocol. Lý do: L_temporal (≈ 30) lấn át CE, mô hình không học được và early-stop ở epoch 11 (deviation M6, S5). Đây là kết quả thật, em giữ nguyên.

### Hình 5: độ nhạy hyperparameter

- **Alg:** dưới paper protocol, accuracy dao động 24–33% trên toàn lưới của cả bốn tham số, không có xu hướng rõ. Biên độ này cỡ nhiễu giữa các seed.
- **HC:** λ là tham số nhạy nhất. Mặc định λ = 0.02. Với mọi λ ≥ 0.1, accuracy chỉ còn 8.6–10.3% (paper protocol) và 1.7–12% (clean protocol). Nguyên nhân giống M6: trajectory HC dài, L_temporal lớn và lấn át CE. α lớn hơn 0.3 cũng làm giảm accuracy (12% so với 17–22%).
- Vì vậy, khuyến nghị của paper về λ nhỏ cho HC là đúng, nhưng đó là hệ quả của việc L_temporal chưa được chuẩn hoá, hơn là một đặc tính của dữ liệu.

### Bảng 6: hiệu năng suy luận mỗi trajectory test

| Subset | Input tokens (paper / đo) | Output tokens | Thời gian TB (paper / đo) | Trung vị đo |
|---|---|---|---|---|
| Alg | 3,289 / 2,925 | 0 | 0.61 s / 1.53 s | 1.01 s |
| HC | 19,257 / 17,131 | 0 | 3.56 s / 9.59 s | 5.81 s |

- Số token khớp paper trong khoảng 11%. Phần lệch có thể do paper đếm thêm prompt hoặc định dạng.
- Thời gian chậm hơn khoảng 2,5 lần. Em đo trên Tesla T4, trong khi paper dùng RTX 3080 Ti có hiệu năng fp16 cao hơn nhiều. Em cũng encode từng step riêng lẻ, không batch (deviation S8).
- Kết luận chính của Bảng 6 vẫn giữ: StepFinder không sinh output token, và chạy trong vài giây mỗi trajectory, rẻ hơn hẳn các baseline LLM.

## 5c. Kiểm chứng deviation M2 trên Hand-Crafted (6 seed)

**Câu hỏi.** Ở mục 5b, với seed 42, bản (c) thấp hơn code gốc 6,9 điểm trên HC. Khi bật cách tính position bias như code gốc (theo T_max của batch thay cho T của từng trajectory), bản (c) cho đúng con số của code gốc. Chỉ một seed thì chưa đủ để kết luận, nên em chạy thêm seed 0–4 cho ba biến thể, ở cả hai protocol.

**Thiết lập.** Script `scripts/run_hc_m2.sh`, kết quả ở `experiments/runs/hc_m2/`, bảng sinh bởi `scripts/make_table_hc_m2.py` ở `experiments/tables/hc_m2.md`. Cấu hình và feature giống hệt mục 5b. Gộp với seed 42 được n = 6. Script tổng hợp có kiểm tra cấu hình `pos_bias_len` của từng file kết quả.

**Accuracy HC (%), mean ± std trên 6 seed:**

| Biến thể | Paper protocol | Clean protocol |
|---|---|---|
| (c) PB theo T của trajectory (Eq. 9, mặc định) | 15.23 ± 4.14 | 9.48 ± 3.23 |
| (c) PB theo T_max của batch (như code gốc) | 20.98 ± 3.99 | 12.07 ± 5.67 |
| (b) code gốc | 21.55 ± 4.19 | 11.21 ± 3.74 |
| (a) paper, Bảng 2 | 22.99 ± 2.15 | — |

**So sánh cặp theo seed (paper protocol, t-test cặp, n = 6):**
- PB batch − PB trajectory: **+5.75 điểm**, t = 3.37, có ý nghĩa ở α = 0.05. PB batch thắng ở cả 6/6 seed.
- Code gốc − (c) PB trajectory: +6.32 điểm, t = 5.97, có ý nghĩa, 6/6 seed.
- Code gốc − (c) PB batch: +0.57 điểm, t = 0.54, **không** có ý nghĩa (2 thắng, 1 thua, 3 hoà).

Dưới clean protocol, cùng hướng nhưng nhỏ hơn và không có ý nghĩa (PB batch − PB trajectory: +2.59, t = 1.42).

**Kết luận.**
1. **Giả thuyết M2 được xác nhận dưới paper protocol.** Khi chỉ đổi cách tính T trong position bias sang cách của code gốc, bản viết lại cho kết quả không phân biệt được với code gốc. Khoảng chênh 6 điểm giữa (b) và (c) trên HC gần như hoàn toàn đến từ M2, không phải từ lỗi khác trong bản viết lại.
2. **Con số HC của paper (22.99) dựa vào hành vi này của code gốc.** Theo đúng Eq. 9 trong paper, StepFinder chỉ đạt khoảng 15% trên HC dưới paper protocol.
3. **Lợi ích này gắn với việc chọn checkpoint trên test.** Dưới clean protocol, khác biệt nhỏ và không có ý nghĩa, và mọi biến thể đều chỉ đạt 9–12%.
4. **Trên Alg không thấy hiệu ứng này** (mục 5: 30.16 so với 29.52, 5 seed). Trajectory Alg chỉ dài 5–10 step, nên T và T_max của batch gần như bằng nhau. Trajectory HC dài 5–130 step, nên với phần lớn trajectory, T_max của batch lớn hơn T nhiều lần.
5. **Vì sao PB theo batch lại tốt hơn: em chưa kiểm chứng.** Một khả năng là khi T_max ≫ T, position bias gần như phẳng trên các step của trajectory ngắn. Như vậy nó yếu đi, tương đương một γ nhỏ hơn cho trajectory ngắn. Dù lý do là gì, cách này làm dự đoán của một trajectory phụ thuộc vào việc trajectory nào nằm cùng batch (test `test_batch_independence`), nên em vẫn giữ cách theo Eq. 9 làm mặc định.

## 6. Đã tái lập được và chưa tái lập được

**Tái lập được:**
- Con số Accuracy của Bảng 2 trên Alg (29.6%), cùng Acc@2 và Acc@3 của Bảng 3. Điều kiện là dùng đúng quy trình chọn checkpoint trên test của code gốc. Kết quả này giữ được cả với code gốc lẫn bản em viết độc lập từ paper.
- Kiến trúc mô tả trong paper đủ rõ để viết lại. Lõi TFE, ASI và MLP của bản viết lại cho ra kết quả trùng với code gốc khi chép cùng trọng số (`tests/test_model.py::test_matches_official_core`).

**Chưa tái lập được hoặc không giữ được:**
- **MRR@3:** khoảng 43%, thấp hơn mức ≈ 50% đọc từ Hình 4.
- **Ưu thế so với baseline học máy:** dưới clean protocol, StepFinder chỉ đạt 23–25%, ngang BiGRU, TCN và Transformer mà paper báo. Khi chạy lại các baseline này trên cùng feature và cùng protocol (seed 42, mục 5b), chúng ngang hoặc hơn StepFinder ở cả hai subset.
- **Ablation:** bản tái lập không thấy tác động của TCLoss (paper: −4,5 điểm), PB (paper: −2,65) và AI (paper: −1,6). Chỉ TFE, và ASI dưới paper protocol, cho thấy đóng góp như paper báo.
- **Subset Hand-Crafted:** đã chạy với seed 42 (mục 5b). Code gốc tái lập được Bảng 2 (24.14 so với 22.99; trung bình 6 seed 21.55 ± 4.19). Bản (c) theo đúng Eq. 9 của paper thấp hơn (15.23 ± 4.14). Khoảng chênh này do cách code gốc tính position bias theo batch (M2), đã kiểm chứng qua 6 seed (mục 5c).
- **Bảng 6:** số token khớp paper trong khoảng 11%. Thời gian chậm hơn khoảng 2,5 lần vì đo trên T4 (mục 5b).
- **Baseline LLM và Bảng 7:** không chạy (cần API trả phí; Bảng 7 là số trích từ các paper khác).

## 7. Hạn chế của bản tái lập

1. **Kết quả chính dùng embedding fp32 trên CPU** thay cho fp16 trên GPU. Ảnh hưởng của khác biệt này đã được đo ở mục 4.4: feature fp16 và fp32 có cosine ≥ 0,99999, và accuracy chênh trong khoảng 1 std. GPU dùng cho lần chạy lại là T4, khác RTX 3080 Ti của paper.
2. **Một split validation duy nhất** (seed 0, 13 task). Kết quả clean protocol phụ thuộc vào cách chia này, và tập validation khá nhỏ (234 trajectory), nên tín hiệu chọn epoch có nhiễu. Chưa thử nhiều split khác nhau.
3. **Validation lấy từ train, có phân phối giống train** (bước lỗi trung bình khoảng 8), trong khi test lệch hẳn về các step đầu. Mức giảm 4,5–6,7 điểm ở clean protocol gồm cả tác động của sự lệch phân phối này, chứ không thuần túy do "chọn trên test".
4. **Không tune lại hyperparameter** cho clean protocol. Một grid search làm đúng trên validation có thể cho kết quả khác.
5. **5 seed** cho mỗi ô; std khoảng 2–3 điểm, nên các chênh lệch dưới khoảng 2 điểm không có ý nghĩa thống kê.
6. **Hand-Crafted và các thí nghiệm phụ chỉ chạy một seed (42).** Test HC chỉ có 58 trajectory (1 trajectory = 1,72 điểm), nên các kết luận trên HC ở mục 5b mới là định tính.

## 8. Bài học rút ra

1. **Đọc vòng train/eval của code trước khi tin bảng số.** Chỉ cần đọc 20 dòng trong `main.py` là thấy checkpoint được chọn trên test. Chi tiết này làm thay đổi cách hiểu cả Bảng 2 lẫn Bảng 5, mà paper không hề nhắc tới. Khi tái lập, việc đầu tiên nên làm là xác định *số được báo cáo được chọn ra như thế nào*.
2. **Tái lập được con số chưa có nghĩa là xác nhận được kết luận.** Bản tái lập khớp paper tới 0,1 điểm (29.52 so với 29.63), nhưng cùng mô hình đó dưới protocol sạch chỉ còn 22.86. Nên báo song song hai con số: một cái để so với paper, một cái để đánh giá phương pháp.
3. **Kiểm tra dữ liệu, kể cả khi paper đã khẳng định.** Câu "tách biệt hoàn toàn ở mức task" chỉ đúng nếu so chuỗi thô. Sau khi bỏ đường dẫn file đính kèm, 15/126 file test trùng task với train. Phần trùng này hoá ra ít ảnh hưởng (dưới 1 điểm), nhưng phải đo mới biết.
4. **Baseline đơn giản giúp đặt con số vào bối cảnh.** Biết rằng "luôn đoán step 1" cho 27% trên test làm thay đổi hẳn cách đọc con số 29,6%. Mọi bài toán xếp hạng hoặc phân loại nên có baseline theo phân phối nhãn, với tham số chọn **không** nhìn test.
5. **Giả thuyết phải được đo, không chỉ suy luận.** Trước ablation, em tin rằng position bias "khai thác" độ lệch về step đầu của test. Số đo cho thấy không phải vậy. Một trong những thay đổi quan trọng nhất của bản báo cáo này đến từ việc chạy thí nghiệm thay vì dừng ở lập luận.
6. **Viết lại độc lập, rồi đối chiếu bằng test tự động.** Chép trọng số giữa hai bản và so đầu ra (đến 1e-5) giúp tách bạch "bản tái lập sai" với "paper và code khác nhau". Nhờ vậy, các khác biệt như position bias theo batch và chuẩn hoá L_temporal được phát hiện và ghi lại thành deviation có kiểm chứng, thay vì bị lẫn vào nhiễu kết quả.
7. **Seed và std quan trọng hơn một con số đẹp.** Với std 2–4 điểm, nhiều chênh lệch trong Bảng 5 của paper (0,3–2,6 điểm) không thể kết luận được bằng 3–5 seed. Báo mean ± std và tránh kết luận từ chênh lệch nhỏ hơn std.
8. **Hạ tầng tốn thời gian hơn mô hình.** Phần lớn thời gian của đồ án dành cho encode embedding: kernel GPU gửi qua Kaggle API thường nằm hàng đợi rất lâu, nên phải encode trên CPU, mất khoảng 3 giờ. Trên T4, encode chỉ mất khoảng 26 phút. Bài học là cần có sẵn phương án chạy được ngay, và không nên kết luận nguyên nhân hàng đợi từ vài lần thử. Train mỗi lần chỉ mất khoảng 2 phút. Hai thiết kế đã cứu tiến độ: lưu kết quả theo từng file để resume được, và tách bước encode khỏi bước train.
9. **Mọi con số đều sinh từ log.** Bảng trong báo cáo được sinh bởi `scripts/make_tables.py` từ các file JSON của từng lần chạy. Nhờ vậy, khi kết quả ablation bác bỏ giả thuyết ban đầu, chỉ cần sinh lại bảng là đủ, không phải sửa số bằng tay.
