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
- Những ý chính của paper chưa được xác nhận dưới protocol sạch. Đó là StepFinder vượt rõ các baseline học máy, và các thành phần đều đóng góp vào kết quả. Ablation (mục 5) cho thấy chỉ BiLSTM (TFE) có đóng góp nhất quán. Bỏ temporal consistency loss, position bias hoặc thông tin agent không làm giảm accuracy, trái với Bảng 5 của paper.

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

## 6. Đã tái lập được và chưa tái lập được

**Tái lập được:**
- Con số Accuracy của Bảng 2 trên Alg (29.6%), cùng Acc@2 và Acc@3 của Bảng 3. Điều kiện là dùng đúng quy trình chọn checkpoint trên test của code gốc. Kết quả này giữ được cả với code gốc lẫn bản em viết độc lập từ paper.
- Kiến trúc mô tả trong paper đủ rõ để viết lại. Lõi TFE, ASI và MLP của bản viết lại cho ra kết quả trùng với code gốc khi chép cùng trọng số (`tests/test_model.py::test_matches_official_core`).

**Chưa tái lập được hoặc không giữ được:**
- **MRR@3:** khoảng 43%, thấp hơn mức ≈ 50% đọc từ Hình 4.
- **Ưu thế so với baseline học máy:** dưới clean protocol, StepFinder chỉ đạt 23–25%, ngang BiGRU, TCN và Transformer mà paper báo. Em chưa chạy lại các baseline này, nên chưa so sánh được trên cùng protocol.
- **Ablation:** bản tái lập không thấy tác động của TCLoss (paper: −4,5 điểm), PB (paper: −2,65) và AI (paper: −1,6). Chỉ TFE, và ASI dưới paper protocol, cho thấy đóng góp như paper báo.
- **Subset Hand-Crafted:** không chạy, theo phạm vi đồ án.
- **Bảng 6 (thời gian suy luận):** không đo. Lần chạy Kaggle GPU chỉ ghi thời gian train (40–55 giây mỗi lần), không đo riêng thời gian suy luận theo cách của paper.

## 7. Hạn chế của bản tái lập

1. **Kết quả chính dùng embedding fp32 trên CPU** thay cho fp16 trên GPU. Ảnh hưởng của khác biệt này đã được đo ở mục 4.4: feature fp16 và fp32 có cosine ≥ 0,99999, và accuracy chênh trong khoảng 1 std. GPU dùng cho lần chạy lại là T4, khác RTX 3080 Ti của paper.
2. **Một split validation duy nhất** (seed 0, 13 task). Kết quả clean protocol phụ thuộc vào cách chia này, và tập validation khá nhỏ (234 trajectory), nên tín hiệu chọn epoch có nhiễu. Chưa thử nhiều split khác nhau.
3. **Validation lấy từ train, có phân phối giống train** (bước lỗi trung bình khoảng 8), trong khi test lệch hẳn về các step đầu. Mức giảm 4,5–6,7 điểm ở clean protocol gồm cả tác động của sự lệch phân phối này, chứ không thuần túy do "chọn trên test".
4. **Không tune lại hyperparameter** cho clean protocol. Một grid search làm đúng trên validation có thể cho kết quả khác.
5. **5 seed** cho mỗi ô; std khoảng 2–3 điểm, nên các chênh lệch dưới khoảng 2 điểm không có ý nghĩa thống kê.
6. **Chỉ một subset** (Algorithm-Generated).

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
