# Báo cáo đồ án: Tái lập StepFinder trên Who&When Algorithm-Generated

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
- Những ý chính của paper chưa được xác nhận dưới protocol sạch. Đó là StepFinder vượt rõ các baseline học máy, và các thành phần đều đóng góp vào kết quả. Ablation ở mục 5 cho thấy rõ hơn.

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
- Chạy trên **CPU ở fp32**, trong khi code gốc chạy GPU ở fp16 (deviation E1).
- (b) và (c) dùng **cùng một** file feature (checksum ở `experiments/features_manifest.json`), nên so sánh giữa (b) và (c) là công bằng.

**Hyperparameter.** Theo Bảng 1 của paper, trùng với default của `main.py`:
- lr 1e-3, α 0.1, β 0.9, γ 0.4, λ 0.9, S = {1, 2};
- AdamW, weight decay 1e-5, batch 16, tối đa 50 epoch, patience 10, gradient clip 1.0.

**Hai protocol đánh giá.**
- *Paper protocol:* train trên toàn bộ 1.564 trajectory. Sau mỗi epoch đánh giá test, giữ epoch có test accuracy cao nhất, early-stop theo test. Đây chính là `main.py` gốc.
- *Clean protocol:* tách train theo task (seed 0): 74 task / 1.330 trajectory để train, 13 task / 234 trajectory để validation. Chọn epoch và early-stop theo validation accuracy, rồi đánh giá test đúng một lần. Split được cố định và commit trước khi chạy bất kỳ thí nghiệm nào.

**Seed.** 5 seed (0–4) cho mỗi ô. Báo mean ± std (độ lệch chuẩn mẫu).

**Tập test_disjoint.** Theo paper, train và test "tách biệt hoàn toàn ở mức task". Khi kiểm tra, em thấy **15/126 file test** có cùng câu hỏi và cùng đáp án với một task trong train (sau khi bỏ dòng đường dẫn file đính kèm). Vì vậy em báo thêm kết quả trên 111 file còn lại.

**Phần cứng.** Container 4 CPU, không GPU. Mỗi lần train mất khoảng 2 phút (1 thread, 4 job song song).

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
- Riêng việc biết trước "nên đoán step 1" đã cho 27%, gần bằng con số của paper. Vì vậy, thành phần nào kéo dự đoán về các step đầu, như position bias γ, rất dễ được "thưởng" khi hyperparameter và checkpoint đều chọn trên test. Paper nói đã grid search nhưng không nói làm trên tập nào.

## 5. Ablation (bản (c))

*(Đang chạy — sẽ cập nhật từ `experiments/tables/alg_main.md`.)*

## 6. Đã tái lập được và chưa tái lập được

**Tái lập được:**
- Con số Accuracy của Bảng 2 trên Alg (29.6%), cùng Acc@2 và Acc@3 của Bảng 3. Điều kiện là dùng đúng quy trình chọn checkpoint trên test của code gốc. Kết quả này giữ được cả với code gốc lẫn bản em viết độc lập từ paper.
- Kiến trúc mô tả trong paper đủ rõ để viết lại. Lõi TFE, ASI và MLP của bản viết lại cho ra kết quả trùng với code gốc khi chép cùng trọng số (`tests/test_model.py::test_matches_official_core`).

**Chưa tái lập được hoặc không giữ được:**
- **MRR@3:** khoảng 43%, thấp hơn mức ≈ 50% đọc từ Hình 4.
- **Ưu thế so với baseline học máy:** dưới clean protocol, StepFinder chỉ đạt 23–25%, ngang BiGRU, TCN và Transformer mà paper báo. Em chưa chạy lại các baseline này, nên chưa so sánh được trên cùng protocol.
- **Kết luận ablation:** xem mục 5.
- **Subset Hand-Crafted:** không chạy, theo phạm vi đồ án.
- **Bảng 6 (thời gian suy luận):** không đo, vì không có GPU.

## 7. Hạn chế của bản tái lập

1. **Embedding fp32 trên CPU** thay cho fp16 trên GPU. Kaggle GPU chỉ chạy được khi tắt internet; bật internet thì kernel kẹt ở hàng đợi. Em chưa đo được chênh lệch fp16/fp32. Tuy vậy, các con số dưới paper protocol đã khớp paper, nên ảnh hưởng nhiều khả năng nhỏ.
2. **Một split validation duy nhất** (seed 0, 13 task). Kết quả clean protocol phụ thuộc vào cách chia này, và tập validation khá nhỏ (234 trajectory), nên tín hiệu chọn epoch có nhiễu. Chưa thử nhiều split khác nhau.
3. **Validation lấy từ train, có phân phối giống train** (bước lỗi trung bình khoảng 8), trong khi test lệch hẳn về các step đầu. Mức giảm 4,5–6,7 điểm ở clean protocol gồm cả tác động của sự lệch phân phối này, chứ không thuần túy do "chọn trên test".
4. **Không tune lại hyperparameter** cho clean protocol. Một grid search làm đúng trên validation có thể cho kết quả khác.
5. **5 seed** cho mỗi ô; std khoảng 2–3 điểm, nên các chênh lệch dưới khoảng 2 điểm không có ý nghĩa thống kê.
6. **Chỉ một subset** (Algorithm-Generated).

## 8. Bài học rút ra

*(Viết sau khi có ablation.)*
