# Bảng deviation (cập nhật liên tục)

Mỗi dòng ghi một điểm mà bản tái lập khác paper hoặc code chính thức, kèm lý do. Ký hiệu:

- **(b)**: chạy code chính thức.
- **(c)**: bản reimplement trong `src/`.

## Môi trường và encode

| # | Hạng mục | Paper / code gốc | Ở đây | Lý do |
|---|---|---|---|---|
| E1 | Phần cứng encode | RTX 3080 Ti, fp16 (`.half().cuda()`) | CPU, **fp32** | Container không có GPU. Kaggle GPU (tài khoản có quota 30h) cấp phát rất thất thường: kernel batch GPU thường nằm QUEUED nhiều giờ, chỉ thỉnh thoảng được chạy ngay. Ban đầu em tưởng nguyên nhân là bật internet hoặc gắn Kaggle Models, nhưng thử lặp lại ngày 2026-12-07 cho thấy cùng một kernel trơn, không internet, lúc chạy ngay lúc kẹt. Do đó em encode trên CPU. **Đã đo bù:** kernel offline (`kaggle/offline/`) đã chạy trên 2× T4 ở fp16 (kết quả ở `experiments/runs/kaggle_gpu/`). Feature fp16 so với fp32 có cosine ≥ 0,99999 và chênh lệch tuyệt đối lớn nhất 0,086. Accuracy của cả (b) và (c), ở cả hai protocol, chênh so với bản CPU trong khoảng 1 std (báo cáo mục 4.4). |
| E2 | Feature cho (b) | `feature_construction.py` gốc (cứng `.cuda()`) | Dùng chung feature của (c), cắt 128/32 chiều | Cùng pooling, max_length và cách cắt chiều; chỉ khác dtype (E1). (b) và (c) dùng **cùng** input, nên so sánh giữa (b) và (c) là công bằng. **Đã kiểm chứng** trên Kaggle GPU: `encode.py` và `feature_construction.py` gốc cho ra feature giống hệt nhau (chênh lệch lớn nhất 0.0 trên 1.690 file; `experiments/runs/kaggle_gpu/verify.json`). Trong lần chạy GPU, (b) dùng cache do code gốc sinh ra. |
| E3 | Model revision | `97b0c614…` | Snapshot HF tải ngày 2026-12-06 qua `huggingface_hub` (cùng revision) | — |
| E4 | `meta.seconds` trong `features/*_test.pt` | — | Bị ghi đè khi chạy tiếp từ các part đã lưu (1.6 s). Thời gian thực khoảng 8.8 s/trajectory, xem `logs/encode_cpu.log` | Lỗi ghi meta khi resume; không ảnh hưởng đến feature. |

## Mô hình (c) so với paper

| # | Hạng mục | Paper | Code gốc | (c) mặc định | Ghi chú |
|---|---|---|---|---|---|
| M1 | Phép chiếu sau attention | H_attn = H_out + Attn·V | thêm `out_proj` 64→128 | **có** phép chiếu 64→128 | Bắt buộc vì 2 head × 32 = 64 ≠ 128 chiều của H_out; paper không nói rõ. Tùy chọn `attn_out_proj=false` cho V ra thẳng 128 chiều. |
| M2 | T trong position bias | T của trajectory (Eq. 9) | T_max của batch | **T của trajectory** | Với code gốc, dự đoán phụ thuộc trajectory nào nằm cùng batch (test `test_batch_independence`). Tùy chọn `pos_bias_len=batch` tái tạo hành vi của code gốc. **Đã đo trên HC (6 seed, `experiments/tables/hc_m2.md`):** dưới paper protocol, PB theo batch cho +5,75 điểm (t = 3,37, 6/6 seed) và khớp code gốc (chênh 0,57, không có ý nghĩa). Trên Alg không có ảnh hưởng. |
| M3 | Multi-scale diff tính trên | h_t (mơ hồ) | H_final | H_final | Tùy chọn `diff_on=tfe`. |
| M4 | Chuẩn hoá diff | chia trung bình theo trajectory | trung bình gồm cả các vị trí t<s (giá trị 0) | trung bình **chỉ trên t ≥ s** | Theo đúng nghĩa của Eq. 8. Khác code gốc một hệ số nhỏ. |
| M5 | Target temporal consistency | không nói | `detach()` | `detach()` | Tùy chọn `tc_detach=false`. |
| M6 | Chuẩn hoá L_temporal | 1/(T−1) Σ‖·‖² theo trajectory | tổng toàn batch / số step hợp lệ | trung bình theo trajectory, rồi theo batch | Ở cả hai cách, ‖·‖² cộng trên 128 chiều nên L_temporal ≈ 10²; với λ = 0.9, nó lấn át CE (≈ 2) ở các epoch đầu. Đây là hành vi của chính paper/code, không phải lỗi tái lập. |
| M7 | "w/o TFE" (ablation) | không mô tả cách thay | — | LayerNorm + Linear 128→128 | Chỉ dùng nếu chạy ablation. |
| M8 | Hoà điểm khi xếp hạng | — | `torch.sort` (không ổn định) | sắp xếp ổn định (chỉ số nhỏ trước) | Ảnh hưởng không đáng kể với score dạng float. |
| M9 | Chỉ số trong MsDiff với s ≥ 3 | Eq. 7: h_t − s·h_{t−1} + (s−1)·h_{t−s} | `model.py:204` dùng `H[:, 1:T-s+1]`, tức h_{t−s+1} thay cho h_{t−1}; đúng với s ≤ 2, sai với s ≥ 3 | đúng Eq. 7 cho mọi s | Không ảnh hưởng kết quả vì S = {1, 2}. Kiểm bằng `on-tap/vai-tro-phuong-phap/xem_kien_truc.py` (s = 3: code [3, −6, 0], Eq. 7 [−9, −9, −3]). |

Kiểm tra tương đương: `tests/test_model.py::test_matches_official_core` chép trọng số của model gốc sang (c). Với β = γ = 0, H_final và logits trùng nhau đến 1e-5.

## Huấn luyện và đánh giá

| # | Hạng mục | Paper / code gốc | Ở đây |
|---|---|---|---|
| T1 | Chọn checkpoint | trên test (code gốc), paper không nói | Hai protocol: *paper* (giống code gốc) và *clean* (chọn trên validation, tách theo task) |
| T2 | Số seed | không nói (ước lượng 3) | 5 seed (0–4) |
| T3 | Tính tất định | `use_deterministic_algorithms` trên CUDA | CPU, `torch.manual_seed`; thứ tự shuffle dùng `torch.Generator` riêng theo seed |
| T4 | Tập test | 126 file | Báo cả 126 và **test_disjoint** (111 file, bỏ 15 file trùng task với train) |

## Đợt tái lập toàn bộ paper, seed 42 (`experiments/tables/s42_full.md`)

| # | Hạng mục | Paper / code gốc | Ở đây | Lý do / ảnh hưởng |
|---|---|---|---|---|
| S1 | Số seed | không nói | **một seed (42)**, mặc định của `main.py` gốc | Theo yêu cầu đồ án. Không có std; std đo qua 5 seed trên Alg là 2–3 điểm, nên chênh lệch nhỏ hơn mức đó không có ý nghĩa. |
| S2 | Feature | GPU fp16 | Kaggle T4, fp16 (`features_gpu/`) cho **cả hai** subset | Hand-Crafted chỉ được encode trên GPU (kernel `kaggle/offline/run_kernel_hc.py`). Checksum ở `experiments/features_manifest_gpu.json`. |
| S3 | Split clean cho Hand-Crafted | — | tách theo task (seed 0): 123 task / 2.208 trajectory train, 22 task / 396 trajectory val | Cố định và commit trước khi chạy (`experiments/splits/Hand-Crafted_split.json`). |
| S4 | Baseline BiGRU / TCN / Transformer | §5.4: thay TFE+ASI bằng encoder tuần tự, cùng đầu ra | `seq_baseline=true`: bỏ ASI, MsDiff, PB; encoder BiGRU 2 lớp, TCN 2 lớp (kernel 3, dilation 2^i, causal, residual), Transformer 2 lớp 4 head + PE sinusoid; cùng MLP head, chỉ CE (λ = 0); cùng lr và lịch train với StepFinder | Paper không công bố code hay hyperparameter riêng của baseline. |
| S5 | Encoder variant (Bảng 5) | thay BiLSTM bằng LSTM / BiGRU / Transformer | giữ ASI, MsDiff, PB, TCLoss; chỉ đổi encoder trong TFE | Với Transformer + λ = 0.9 trên Alg, L_temporal lấn át CE (M6) và mô hình không học (11.90%). Kết quả thật, giữ nguyên. |
| S6 | Random baseline | 15.08 (Alg), 4.60 (HC); không nói cách tính | kỳ vọng giải tích (trung bình 1/T) và một lần lấy mẫu đều với seed 42 | Kỳ vọng 12.00 (Alg) thấp hơn số paper; paper có thể lấy trung bình nhiều lần lấy mẫu hoặc dùng định nghĩa khác. |
| S7 | Bảng 3 | "cấu hình cân bằng nhất trên mọi metric" (Acc@1 khác Bảng 2) | dùng đúng checkpoint của Bảng 2 | Paper không nói cấu hình đó là gì. |
| S8 | Bảng 6 | RTX 3080 Ti; không nói cách đo | Tesla T4 fp16; encode từng step (content + agent, không cache, không batch giữa trajectory) + một forward, bỏ warm-up | Thời gian không so trực tiếp được vì khác GPU; số token đo bằng tokenizer Qwen3. |
| S9 | Baseline LLM (All-at-Once, Step-by-Step, Binary Search) và Bảng 7 | GPT-4o / số trích từ paper khác | **not run** | Cần API trả phí; Bảng 7 là số của paper khác, không có gì để chạy. |
