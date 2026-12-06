# Ghi chú paper: StepFinder (KDD 2026)

> Zhu, Wu, Jin, Li, Huang. *StepFinder: A Temporal Semantic Framework for Failure Attribution in Multi-Agent Systems*. KDD '26. arXiv:2606.03467v1.
> Code chính thức: https://github.com/taiyu-zhu/StepFinder (MIT), commit `48d71c7`.
> Ghi chú này được viết ngày 2026-12-06 từ bản PDF arXiv v1 và code chính thức. Số hiệu Eq./Table theo paper.

## 1. Bài toán

- **Failure attribution** trong hệ multi-agent (MAS) dùng LLM: cho một **trajectory thất bại** τ = các step (agent, content), tìm **root-cause step** t\* — step *sớm nhất* mà nếu sửa action (giữ nguyên quá khứ) thì task thành công (Eq. 2, định nghĩa counterfactual "decisive error" của Who&When).
- Paper chỉ làm **step-level** (không làm agent-level). Đầu ra: một score cho mỗi step, argmax = dự đoán.

## 2. Động lực

- MAS dễ hỏng: lỗi nhỏ ở một step lan truyền thành cascading failure (tỉ lệ fail 41–86.7%).
- Các phương pháp hiện có dùng LLM đọc nguyên log (All-at-Once, Step-by-Step, Binary Search, ECHO, RAFFLES, AgenTracer…) → tốn token, chậm, bị nhiễu bởi log dài, và độ chính xác step-level thấp (~15–20% trên Alg, ~3–7% trên HC).
- Ý tưởng: dùng LLM **chỉ để embed** từng step, rồi để một mạng nhỏ (BiLSTM + attention) học pattern thời gian → rẻ, nhanh, không sinh text.

## 3. Phương pháp (Mục 4, Hình 2, Algorithm 1)

### 3.1 Trajectory Encoding
- Mỗi step x_t = (c_t, r_t): content c_t và tên agent r_t.
- Encode bằng **Qwen3-Embedding-0.6B**: c_t → R^{d_c}, r_t → R^{d_r}, với **d_c = 128, d_r = 32**.
- Ra hai ma trận C ∈ R^{T×128}, R ∈ R^{T×32}. Embedding được cache, encoder đóng băng.

### 3.2 Temporal Feature Extraction (TFE)
- H_out = LayerNorm(BiLSTM(LayerNorm(C))).
- BiLSTM 2 layer, hidden 64/chiều (ra 128), dropout 0.5.

### 3.3 Agent-Aware Step Interaction (ASI)
- Multi-head attention trên H_out: 2 head × 32 dim. E = QKᵀ/√d_k (Eq. 3).
- **Agent-aware bias**: B_ij = cos(r_i, r_j); Attn = softmax(E + α·B) (Eq. 4).
- Residual: H_attn = H_out + Attn·V.
- **Agent-aware gating**: r̄ = mean_t r_t; g = σ(W_g r̄ + b_g); H_final = H_attn ⊙ (1 + α·g) (Eq. 5). Cùng một α cho bias và gating.

### 3.4 Step-Level Error Scoring
- Score sơ bộ: ℓ = W2·GELU(W1·H_final + b1) + b2 (Eq. 6).
- **Multi-scale differencing** (Eq. 7–8): D_t^(s) = ‖h_t − s·h_{t−1} + (s−1)·h_{t−s}‖₂; chuẩn hoá chia cho trung bình theo trajectory; Δ_t = trung bình theo s ∈ S, S = {1, 2}.
- **Position bias** (Eq. 9): b_t = −(t−1)/(T−1), ưu tiên step sớm.
- ℓ_t^final = ℓ_t + β·Δ_t + γ·b_t (Eq. 10).
- **Temporal consistency head**: ĥ_{t+1} = f_θ(h_t), chỉ dùng lúc train.

### 3.5 Loss
- L_CE: cross-entropy trên các step hợp lệ (mask padding) (Eq. 11).
- L_temporal = 1/(T−1) Σ_{t≥2} ‖ĥ_t − h_t‖² (Eq. 12).
- L_total = L_CE + λ·L_temporal (Eq. 13).

## 4. Thiết lập thực nghiệm (Mục 5)

### 4.1 Dữ liệu
| | Alg (Algorithm-Generated) | HC (Hand-Crafted) |
|---|---|---|
| Test (Who&When chính thức) | 126 trajectory | 58 trajectory |
| Train (regeneration bằng LLM) | 92 task × 17 = 1.564 | 186 task × 14 = 2.604 |

- Train được tạo bằng cách cho LLM sinh lại trajectory thất bại khác cho cùng câu hỏi/đáp án/đội agent (prompt `TRAJECTORY_REGENERATION_PROMPT`). Paper nói train/test **tách biệt ở mức task**.
- Mỗi subset train/test độc lập.

### 4.2 Hyperparameter (Bảng 1 và Mục 5.4)
| | Alg | HC |
|---|---|---|
| lr | 1e-3 | 1e-5 |
| α | 0.1 | 0.3 |
| β | 0.9 | 0.1 |
| γ | 0.4 | 0.75 |
| λ | 0.9 | 0.02 |
| S | {1,2} | {1,2} |

Chung: AdamW, weight decay 1e-5, batch 16, tối đa 50 epoch, gradient clip 1.0, early stopping patience 10. Hyperparameter chọn bằng grid search (paper **không** nói grid search chạy trên tập nào).

### 4.3 Metric
- **Accuracy** (top-1 đúng step), **Tolerance Acc** ±δ, δ ∈ {1..5}, **Acc@K** (K = 1, 2, 3), **MRR@3**.
- Kết quả báo dạng mean ± std (Bảng 2). Số lẻ như 22.99% × 58 = 13.33 cho thấy là trung bình của **3 lần chạy** (paper không nói rõ số seed).

### 4.4 Môi trường của paper
Python 3.12, PyTorch 2.3.0, CUDA 12.1, 1× RTX 3080 Ti.

### 4.5 Kết quả chính cần đối chiếu
**Bảng 2 (Accuracy %)**

| Method | Alg | HC |
|---|---|---|
| Random | 15.08 ± 1.71 | 4.60 ± 3.54 |
| All-at-Once / Step-by-Step / Binary Search | 11.90 / 14.02 / 15.61 | 2.87 / 7.47 / 6.32 |
| … (G) có ground truth | 15.87 / 20.11 / 20.10 | 4.60 / 6.90 / 5.75 |
| BiGRU | 23.28 ± 0.99 | 12.64 ± 2.15 |
| TCN | 24.34 ± 0.75 | 10.35 ± 2.44 |
| Transformer | 24.87 ± 1.35 | 9.19 ± 0.81 |
| **StepFinder** | **29.63 ± 1.50** | **22.99 ± 2.15** |

**Bảng 3 (Acc@K %, StepFinder)**: Alg 28.84 / 45.24 / 60.31; HC 21.26 / 25.29 / 30.46. (Lưu ý Acc@1 ở đây khác Accuracy ở Bảng 2 vì paper nói Bảng 3 lấy cấu hình "cân bằng nhất trên mọi metric".)

**Bảng 4**: chọn checkpoint theo từng metric khác nhau cho kết quả khác nhau (vd. Alg Acc@3 tối đa 64.81) → xác nhận việc chọn checkpoint ảnh hưởng mạnh đến con số.

**Bảng 5 (ablation, Accuracy %)**

| Variant | Alg | HC |
|---|---|---|
| Encoder LSTM / BiGRU / Transformer | 25.93 / 26.19 / 26.45 | 9.20 / 17.82 / 16.67 |
| w/o TFE / w/o ASI / w/o AI | 25.13 / 27.51 / 28.04 | 12.64 / 18.97 / 19.54 |
| w/o MsDiff / w/o PB | 29.37 / 26.98 | 19.54 / 20.11 |
| w/o TCLoss | 25.13 | 16.67 |

**Hình 4**: MRR@3 StepFinder ≈ 50% trên Alg. **Bảng 6**: thời gian suy luận 0.61 s (Alg), 3.56 s (HC) mỗi trajectory, gồm cả encoding.

## 5. Khác biệt giữa paper và code chính thức (đọc ngày 2026-12-06)

Đây là danh sách cần xử lý khi reimplement. Mỗi điểm sẽ được ghi vào bảng deviation của báo cáo.

1. **Chọn checkpoint trên test set.** `main.py` đánh giá trên `--test_dir` sau mỗi epoch, lưu checkpoint có test accuracy cao nhất và early-stop theo test accuracy. Không có validation split. Paper không nói gì về validation. Vậy con số báo cáo là **max theo epoch trên test** → lạc quan. Bảng 4 (chọn theo Acc@1/2/3 khác nhau) củng cố điều này.
2. **Position bias dùng độ dài padding của batch, không phải T của từng trajectory.** Code: `b_t = −t/(T_max−1)` với `T_max` là độ dài dài nhất trong batch. Paper Eq. 9 dùng T của trajectory. Hệ quả: dự đoán phụ thuộc vào trajectory nào nằm cùng batch (lúc test, batch 16, không shuffle).
3. **Embedding**: last-token pooling, **không** L2-normalize, **không** dùng instruction prompt, cắt lấy 128 (content) / 32 (agent) chiều đầu của vector 1024 chiều (kiểu Matryoshka), fp16, `max_length=8192`. Agent embedding = embedding của chuỗi tên agent (`name` hoặc `role`). Model revision cố định `97b0c614…`.
4. **ASI có thêm `out_proj`** (Linear 64→128) sau attention, không có trong Eq./Algorithm 1.
5. **Multi-scale diff tính trên H_final** (sau ASI), paper viết h_t (mơ hồ). Step đầu (t < s) được gán 0.
6. **Temporal consistency**: target `H_final[t+1]` được `detach()`; loss = tổng bình phương / số step hợp lệ (không chia theo số chiều). Paper không nói detach.
7. Default trong `main.py` là cấu hình Alg (lr 1e-3, α 0.1, β 0.9, γ 0.4, λ 0.9). Seed mặc định 42; code không có vòng lặp nhiều seed.
8. `set_seed` bật `torch.use_deterministic_algorithms(True)` khi có CUDA.

## 6. Quan sát về dữ liệu (kiểm tra ngày 2026-12-06)

| | Alg train | Alg test | HC train | HC test |
|---|---|---|---|---|
| Số trajectory | 1.564 | 126 | 2.604 | 58 |
| Số câu hỏi khác nhau | 87 (paper: 92) | 126 | 145 (paper: 186) | 58 |
| Độ dài TB / trung vị / max | 16.5 / 14 / 41 | 8.7 / 10 / 10 | 21.3 / 23 / 50 | 51.6 / 32.5 / 130 |
| mistake_step TB | 8.0 | 3.0 | 9.9 | 15.2 |

- `mistake_step` là chỉ số **0-based** vào `history` (kiểm tra: tên agent tại chỉ số đó khớp `mistake_agent` ở 123/126 Alg-test, 56/58 HC-test).
- **Rò rỉ mức task (trái với câu "strictly disjoint at the task level" của paper).** Sau khi bỏ dòng file đính kèm và chuẩn hoá, có **15/126 file test Alg** (1, 3, 8, 22, 30, 34, 36, 48, 49, 50, 57, 61, 63, 84, 91) có cùng câu hỏi **và** cùng ground truth với một task train. Các task này chiếm 270/1.564 trajectory train. Với HC con số là 4/58 file test (72 trajectory train). Câu hỏi chỉ khác nhau ở đường dẫn file đính kèm (`[Attachment File]: /Data2/...`), nên phép so khớp chuỗi thô không phát hiện ra. Kết quả kiểm tra nằm ở `experiments/splits/*_overlap.json`, do `scripts/check_overlap.py` tạo.
  - Không có log nào bị sao chép nguyên văn. Trajectory train là bản LLM sinh lại cho cùng task (độ giống nội dung khoảng 0.6–0.9). Với một số task, bước lỗi trùng với nhãn test, ví dụ 6/18 trajectory train của task test 30 có cùng `mistake_step`.
  - Cách xử lý: báo kết quả trên đủ 126 file (để so với paper), kèm tập con **test_disjoint gồm 111 file** (`experiments/splits/Algorithm-Generated_split.json`).
- **Lệch phân phối rõ rệt**: train Alg dài gấp đôi test và lỗi nằm muộn hơn; HC test dài hơn train nhiều (tới 130 step). Điều này giải thích vì sao position bias quan trọng.
- Số câu hỏi khác nhau ít hơn số task paper ghi (87 vs 92, 145 vs 186) — có thể do cách đếm; sẽ ghi lại như một điểm chưa giải thích được.
- License: repo Who&When (GitHub) là MIT; repo StepFinder là MIT. Dù vậy repo này **không commit dữ liệu**, chỉ cung cấp script tải.
