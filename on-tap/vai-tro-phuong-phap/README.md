# Ôn tập theo vai trò: rà soát phương pháp, kiến trúc và đối chiếu paper với code

**Phạm vi phụ trách:** rà soát phương pháp và kiến trúc (slide 7–22), và đối chiếu từng phần của paper với code (implementation mapping).

Thầy thường hỏi người giữ vai trò này theo ba hướng:
1. "Công thức này nằm ở đâu trong code?"
2. "Code có làm đúng như paper viết không?"
3. "Tại sao thiết kế như vậy, có điểm yếu gì?"

Tài liệu này chuẩn bị cho cả ba.

**Đọc kèm:**
- [`so-sanh-cach-tiep-can.md`](so-sanh-cach-tiep-can.md): StepFinder khác gì LLM và mô hình chuỗi (slide 2.1).
- [`content-va-agent-embedding.md`](content-va-agent-embedding.md): hai loại embedding, số liệu thật, và vì sao bias tác tử rất yếu (slide 9, 15).

**Chạy thử trước khi ôn** (mất khoảng 5 giây, cần đứng ở gốc repo):

```bash
.venv/bin/python on-tap/vai-tro-phuong-phap/xem_kien_truc.py
```

Script này in ra bốn thứ:
- kích thước tensor qua từng khối;
- số tham số của mỗi khối;
- minh hoạ M2 bằng số thật;
- lỗi chỉ số của MsDiff khi s ≥ 3.

Mọi con số trong tài liệu dưới đây đều lấy từ lần chạy đó.

Ký hiệu đường dẫn:
- **Gốc** = code chính thức `taiyu-zhu/StepFinder @ 48d71c7`, tải về `data/raw/StepFinder/`.
- **Lại** = bản viết lại `src/stepfinder_reimpl/`.

---

## 1. Bảng đối chiếu paper ↔ code

Đây là bảng quan trọng nhất của vai trò. Nên thuộc cột "Gốc", vì thầy có thể mở repo GitHub ra hỏi.

| Thành phần (paper) | Công thức | Gốc | Lại | Test kiểm tra |
|---|---|---|---|---|
| Mã hoá bước | last-token pooling, cắt 128 / 32 chiều | `Q3Emb.py:57` (`_last_token_pool`), `feature_construction.py:51` (`_encode`, cắt `[:dim]`) | `encode.py:37` (`Encoder`) | Kaggle: feature giống hệt gốc (chênh tối đa 0.0, 1.690 file) |
| Đệm batch | pad đến T_max, mask 1/0 | `collate_fn.py:5` | `data.py:24` (`collate`) | `test_shapes_and_padding` |
| **TFE** | H_out = LN(BiLSTM(LN(C))) | `model.py:6–57` (`TemporalFeatureExtraction`) | `model.py:89–129` (`TFE`) | `test_matches_official_core` |
| Attention (Eq. 3) | E = QKᵀ/√d_k, 2 đầu × 32 | `model.py:106–111` | `model.py:153–156` | như trên |
| Bias tác tử (Eq. 4) | softmax(E + α·cos(r_i, r_j)) | `model.py:114–122` | `model.py:157–161` | như trên |
| Residual | H_attn = H_out + Attn·V | `model.py:125–127`, **có `out_proj` 64→128** | `model.py:162–163` (`attn_out_proj=True`) | như trên |
| Cổng tác tử (Eq. 5) | H ⊙ (1 + α·σ(W_g·r̄ + b_g)) | `model.py:132–139` | `model.py:164–168` | như trên |
| MLP chấm điểm (Eq. 6) | 128 → 64 → GELU → 1 | `model.py:170–174`, `235` | `model.py:216`, `229` | như trên |
| **MsDiff** (Eq. 7–8) | ‖h_t − s·h_{t−1} + (s−1)·h_{t−s}‖, chia trung bình | `model.py:183–220` | `model.py:172–189` (`multiscale_diff`) | `test_multiscale_diff_manual` |
| **Position bias** (Eq. 9) | b_t = −(t−1)/(T−1) | `model.py:242–244`, **T = T_max của batch** | `model.py:192–202`, T của từng nhật ký | `test_batch_independence`, `test_position_bias_values` |
| Điểm cuối (Eq. 10) | ℓ + β·Δ + γ·b | `model.py:235–244` | `model.py:229–235` | — |
| Đầu temporal | f_θ: 128 → 128 → GELU → 128 | `model.py:177–181` | `model.py:217` | — |
| L_temporal (Eq. 12) | ‖f(h_t) − h_{t+1}‖², đích `detach()` | `model.py:247–254` | `model.py:238–251` | `test_temporal_loss_detach` |
| Loss tổng (Eq. 11, 13) | CE + λ·L_temporal | `model.py:323–339` (`compute_loss`) | `model.py:254–257` (`total_loss`) | — |
| Vòng train | AdamW, clip 1.0, patience 10 | `main.py:216–281` | `train.py:72` (`run_one`) | — |
| **Chọn checkpoint** | paper không nói | `main.py:254`, `270–274`: **đánh giá và lưu theo test** | `train.py`: tuỳ chọn `paper` hoặc `clean` | — |
| Metric | Acc, Acc@2/3, MRR@3, Tol ±δ | `main.py:98–163` (`evaluate`) | `metrics.py:17` | `test_metrics` |

Cách chứng minh hai bản tương đương: `tests/test_model.py::test_matches_official_core` chép toàn bộ trọng số của model gốc sang bản viết lại, đặt β = γ = 0, và kiểm tra H_final cùng logits trùng nhau đến 1e-5.

## 2. Luồng tensor và số tham số

Với batch B nhật ký, độ dài đệm T:

```
C [B,T,128] ─LN─► BiLSTM 2 tầng ─LN─► H_out [B,T,128]
R [B,T,32]  ─cos─────────────────┐
                                  ▼
H_out ─Q,K,V [B,2,T,32]─► E [B,2,T,T] + α·B [B,1,T,T] ─softmax─► ·V ─out_proj─► +H_out ─⊙(1+α·g)─► H_final [B,T,128]
                                                                     r̄ = TB của R ─► g [B,128] ──┘
H_final ─MLP─► ℓ [B,T];  + β·Δ [B,T];  + γ·b [T]  ─► logits [B,T]
H_final[:, :-1] ─f_θ─► dự đoán H_final[:, 1:] ─► L_temporal (vô hướng)
```

| Khối | Tham số | Cách tính (thuộc để trả lời nếu bị hỏi) |
|---|---|---|
| TFE | 199.168 | Mỗi chiều của một tầng LSTM: 4 cổng × 64 × (đầu vào 128 + ẩn 64) + 2 × 4 × 64 bias = 49.664. Nhân 2 chiều, 2 tầng (đầu vào tầng 2 cũng 128): 198.656. Cộng 2 LayerNorm × 256 = 199.168 |
| ASI | 37.120 | Q, K, V: 3 × 128 × 64 = 24.576 (không bias). `out_proj`: 64 × 128 + 128 = 8.320. Cổng: 32 × 128 + 128 = 4.224 |
| MLP chấm điểm | 8.321 | 128 × 64 + 64 + 64 × 1 + 1 |
| Đầu temporal | 33.024 | 2 × (128 × 128 + 128) |
| **Tổng** | **277.633** | Qwen3-Embedding 0,6B **không** tính vì bị đóng băng |

**Độ phức tạp:** BiLSTM tốn O(T·d²) và phải chạy tuần tự theo T; attention tốn O(T²·d). Với T ≤ 130 (HC), cả hai đều nhỏ. Thời gian suy luận chủ yếu nằm ở bước mã hoá bằng Qwen3.

## 3. Kết quả rà soát: chỗ code khác paper

Xếp theo mức ảnh hưởng. Đây là "sản phẩm" chính của vai trò rà soát, nên nói được cả **chỗ khác**, **bằng chứng** và **ảnh hưởng đo được**.

| Mã | Paper | Code gốc | Ảnh hưởng | Bằng chứng |
|---|---|---|---|---|
| **T1** | không nói cách chọn checkpoint | `main.py:254, 270`: đánh giá test mỗi epoch, lưu epoch có test accuracy cao nhất, dừng sớm theo test | **Lớn:** lạc quan 4,5–6,7 điểm (Alg), khoảng 10 điểm (HC) | `experiments/tables/alg_main.md`, `hc_m2.md` |
| **M2** | Eq. 9: T của từng nhật ký | `model.py:242`: `T` là T_max của batch | **Lớn trên HC:** +5,75 điểm (6 seed, t = 3,37); không đáng kể trên Alg | `hc_m2.md`; mục 3 của script cho thấy logits đổi khi ghép cùng nhật ký dài |
| **M6** | 1/(T−1) Σ‖·‖² theo từng nhật ký | `model.py:250–254`: tổng bình phương / số bước hợp lệ của **cả batch**, không chia số chiều | L_temporal ≈ **165** lúc khởi tạo (script), so với CE ≈ ln 6 ≈ 1,8, nên λ lớn làm loss phụ lấn át | `s42_full.md` Hình 5: HC với λ ≥ 0,1 chỉ còn 2–12% |
| M1 | H_attn = H_out + Attn·V | `model.py:87, 127`: thêm `out_proj` 64→128 | Bắt buộc: 2 × 32 = 64 ≠ 128 | Paper thiếu chi tiết này |
| M3 | MsDiff trên "h_t" (mơ hồ) | `model.py:238`: trên H_final (sau ASI) | Nhỏ | — |
| M4 | chia trung bình theo nhật ký | `model.py:214`: trung bình tính cả các số 0 ở t < s | Nhỏ (một hệ số). **Ví dụ trên slide làm giống code** (chia 8/6) | `test_multiscale_diff_manual` |
| M5 | không nói | `model.py:248`: đích `detach()` | Tránh lời giải tầm thường (xem câu hỏi B6) | `test_temporal_loss_detach` |
| M8 | — | `main.py:132`: `torch.sort` không ổn định khi hai điểm bằng nhau | Không đáng kể | — |
| **M9 (mới)** | Eq. 7 cho mọi s | `model.py:204`: dùng `H[:, 1:T-s+1]`, tức h_{t−s+1}, thay vì h_{t−1} | **Không ảnh hưởng** vì S = {1, 2}; chỉ sai khi s ≥ 3 | Mục 4 của script: s = 3 cho [3, −6, 0], Eq. 7 cho [−9, −9, −3] |

**Cách nói tóm tắt khi thầy hỏi "code có đúng paper không":**

> Lõi kiến trúc khớp paper, và bản viết lại của nhóm trùng code gốc đến 1e-5. Có ba chỗ khác ảnh hưởng thật đến kết quả: chọn checkpoint trên test, position bias theo batch (M2), và L_temporal không chuẩn hoá (M6). Ngoài ra có một lỗi chỉ số tiềm ẩn ở MsDiff, chỉ lộ ra khi dùng s ≥ 3.

## 4. Đánh giá thiết kế: điểm mạnh và điểm yếu

| Thành phần | Điểm mạnh | Điểm yếu, rủi ro |
|---|---|---|
| Embedding đóng băng, cắt 128/32 chiều | Rẻ; tính một lần; ít overfit với vài nghìn mẫu | Không tối ưu cho bài toán; mất thông tin khi cắt; nội dung dài hơn `max_length` 8192 bị cắt |
| BiLSTM | Có sẵn định kiến thứ tự; hợp dữ liệu nhỏ; ablation cho thấy đóng góp rõ nhất | Tuần tự, khó song song; bước xa bị mờ (đã có attention bù) |
| Attention + α·cos | Nối trực tiếp hai bước xa; đưa danh tính tác tử vào | Bias chỉ là một hằng số cộng, rất yếu (α = 0,1); cos của tên gần nghĩa có thể nhập nhầm hai tác tử |
| Cổng tác tử r̄ | Ít tham số | Giống nhau ở mọi bước, nên **không giúp phân biệt bước nào lỗi**; ablation "w/o AI" của repo không thấy giảm |
| Cùng một α cho bias và cổng | Bớt một hyperparameter | Gắn chặt hai cơ chế khác bản chất: muốn bias mạnh thì cổng cũng mạnh theo |
| MsDiff | Không có tham số; bắt được chỗ "rẽ hướng" | Bước đầu luôn bằng 0 (t < s); paper Alg chỉ giảm 0,26 điểm khi bỏ |
| Position bias | Khớp định nghĩa "bước sớm nhất" | Là tiên nghiệm về dữ liệu, không phải học từ nội dung; phụ thuộc phân phối (test Alg lệch về đầu) |
| L_temporal | Ý tưởng tự giám sát hợp lý | Không chuẩn hoá nên λ rất nhạy (Alg 0,9 so với HC 0,02); repo không tái lập được lợi ích |
| Softmax trên T bước | Hợp với "đúng một nhãn"; cho ra thứ hạng | Bắt buộc chọn một bước, kể cả khi không có bước nào thật sự đáng ngờ |

## 5. Câu hỏi thầy dễ hỏi người phụ trách phương pháp

<details><summary><b>B1. Chỉ trong code chỗ tính bias tác tử.</b></summary>

`model.py:114–118` của code gốc. `F.normalize` đưa mỗi vector tác tử về độ dài 1. `torch.bmm` của ma trận với chuyển vị của nó cho ra ma trận cosine B [B, T, T]. Ma trận này được cộng `alpha * B_mat.unsqueeze(1)` vào điểm của cả 2 đầu attention, trước softmax.
</details>

<details><summary><b>B2. Padding được xử lý thế nào ở từng khối?</b></summary>

- TFE dùng `pack_padded_sequence`, nên LSTM không đọc các bước đệm (`model.py:46–53`), và đầu ra được nhân mask.
- Attention đặt −1e9 tại các **khoá** đệm (`model.py:119–121`), nên không bước nào chú ý vào bước đệm.
- r̄ là trung bình có mask.
- MsDiff tính trung bình có mask.
- CE đặt logits đệm = −1e9 (`model.py:337`); khi đánh giá thì đặt −inf (`main.py:130`).

Riêng position bias **không** dùng mask, mà dùng T_max. Đó chính là M2.
</details>

<details><summary><b>B3. Vì sao cần `out_proj`, paper có không?</b></summary>

Paper viết H_attn = H_out + Attn·V. Nhưng V có 2 đầu × 32 = 64 chiều, còn H_out có 128 chiều, nên không cộng trực tiếp được. Code gốc thêm `nn.Linear(64, 128)` (`model.py:87`). Paper không ghi chi tiết này (M1). Bản viết lại có tuỳ chọn `attn_out_proj=false` cho V ra thẳng 128 chiều.
</details>

<details><summary><b>B4. Position bias trong code gốc sai ở đâu? Tại sao trên HC mới thấy?</b></summary>

`model.py:242–243` lấy `T = H_final.shape[1]`, tức T_max của batch, chứ không phải độ dài từng nhật ký. Một nhật ký 4 bước nằm cùng batch với nhật ký 20 bước sẽ có b_t giảm chậm hơn. Mục 3 của script cho thấy logits của cùng một nhật ký đổi từ [0,457; 0,667; 1,322; 1,123] thành [0,457; 0,78; 1,547; 1,459].

Trên Alg, nhật ký chỉ dài 5–10 bước nên T ≈ T_max. Trên HC, độ dài từ 5 đến 130 bước nên hai cách khác nhau nhiều: +5,75 điểm, 6 seed.
</details>

<details><summary><b>B5. Sai phân bậc hai ‖h_t − 2h_{t−1} + h_{t−2}‖ ở code nằm đâu? Có đúng không?</b></summary>

`model.py:202–206`: `H[:, s:] − s·H[:, 1:T−s+1] + (s−1)·H[:, :T−s]`. Với s = 2, đoạn giữa là H[:, 1:T−1], đúng là h_{t−1}, nên khớp Eq. 7.

Nhưng với s ≥ 3 thì sai: đoạn đó trở thành h_{t−s+1} thay vì h_{t−1}. Đây là lỗi tiềm ẩn **M9**, nhóm tự phát hiện khi rà soát. Paper chỉ dùng S = {1, 2} nên không ảnh hưởng kết quả.
</details>

<details><summary><b>B6. Vì sao đích của L_temporal được `detach()`?</b></summary>

Nếu không detach, gradient chảy vào cả đích lẫn dự đoán. Khi đó mô hình có thể giảm loss bằng cách làm mọi h_t giống nhau (biểu diễn "sụp đổ"). Detach biến h_{t+1} thành một mục tiêu cố định trong mỗi bước cập nhật: mạng phải học dự đoán, chứ không được kéo đích về phía dự đoán. Paper không nói điều này (M5); bản viết lại giữ giống code gốc.
</details>

<details><summary><b>B7. L_temporal lớn cỡ nào, và vì sao quan trọng?</b></summary>

Code gốc lấy tổng bình phương trên 128 chiều rồi chia số bước (`model.py:250–254`), **không chia số chiều**. Lúc khởi tạo, giá trị khoảng 165 (script), trong khi CE chỉ khoảng ln T ≈ 1,8. Với λ = 0,9, loss phụ lấn át ở các epoch đầu. Điều này giải thích vì sao:
- HC phải dùng λ = 0,02;
- encoder Transformer + λ = 0,9 trên Alg không học được (11,90%).
</details>

<details><summary><b>B8. MsDiff được chuẩn hoá thế nào, và tại sao cần?</b></summary>

Mỗi D^(s) được chia cho trung bình của nó trên các bước hợp lệ của **chính nhật ký đó** (`model.py:214–217`). Như vậy Δ đo mức thay đổi **tương đối** so với nhịp bình thường của nhật ký, và có trung bình khoảng 1, nên β so được giữa các nhật ký.

Code gốc tính trung bình gồm cả các số 0 ở t < s (M4). Ví dụ trên slide (chia 8/6) làm đúng như code.
</details>

<details><summary><b>B9. Dropout 0,5 đặt ở đâu?</b></summary>

Chỉ đặt **giữa hai tầng** BiLSTM, qua tham số `dropout` của `nn.LSTM` (`model.py:28`). Không có dropout ở attention hay MLP.
</details>

<details><summary><b>B10. Vì sao số tham số TFE là 199.168?</b></summary>

Một chiều của một tầng LSTM có 4 cổng, mỗi cổng có ma trận 64 × (128 + 64) cộng 2 vector bias 64, tổng 49.664. Có 2 chiều × 2 tầng nên được 198.656. Cộng 2 LayerNorm (256 tham số mỗi cái) thành 199.168.
</details>

<details><summary><b>B11. Sao bản viết lại không chép nguyên code gốc?</b></summary>

Mục tiêu là kiểm tra **paper có đủ để tái lập không**, nên viết theo phương trình rồi đối chiếu bằng test chép trọng số. Nhờ vậy phát hiện được các chỗ code khác paper (M1–M9), thay vì vô tình chép cả lỗi.

Mặc định, bản viết lại theo paper (ví dụ position bias theo từng nhật ký). Mọi hành vi của code gốc đều bật lại được bằng tuỳ chọn, ví dụ `pos_bias_len=batch`.
</details>

<details><summary><b>B12. Cổng tác tử có thật sự giúp tìm bước lỗi không?</b></summary>

Về cấu trúc thì không trực tiếp. r̄ là trung bình cả nhật ký, nên (1 + α·g) giống nhau ở mọi bước. Nó chỉ co giãn các chiều đặc trưng theo "đội tác tử". Tác động lên thứ hạng chỉ gián tiếp, qua MLP và MsDiff tính trên H_final. Paper báo bỏ AI giảm 1,6 điểm (Alg); repo không thấy giảm.
</details>

<details><summary><b>B13. Nếu được sửa kiến trúc, anh sẽ sửa gì trước?</b></summary>

1. Chọn checkpoint trên validation.
2. Tính position bias theo độ dài từng nhật ký.
3. Chuẩn hoá L_temporal theo số chiều (hoặc dùng cosine), để λ không phụ thuộc độ dài nhật ký.
4. Tách α thành α_bias và α_gate.
5. Sửa chỉ số MsDiff cho s tổng quát.

Ba mục đầu đã có bằng chứng đo được trong repo.
</details>

<details><summary><b>B14. Paper dùng 3 seed, nhóm dùng bao nhiêu? Kết quả kiến trúc có ổn định không?</b></summary>

Repo dùng 5 seed cho Alg và 6 seed cho phần kiểm chứng M2 trên HC. Std khoảng 2–4 điểm, nên các ablation chênh dưới khoảng 3 điểm không kết luận được. Chỉ TFE cho thấy đóng góp nhất quán.
</details>

## 6. Tự kiểm tra (nên làm trước buổi thuyết trình)

Gấp tài liệu lại và tự làm, rồi đối chiếu với các mục ở trên:

1. Vẽ lại luồng tensor từ C [B,T,128] đến logits [B,T], ghi kích thước ở từng mũi tên.
2. Mở `data/raw/StepFinder/model.py`, tìm đúng dòng của Eq. 4, Eq. 5, Eq. 9 và Eq. 12 mà không nhìn bảng mục 1.
3. Giải thích bằng lời, trong 30 giây, vì sao M2 làm dự đoán phụ thuộc batch.
4. Thử sửa dòng `model.py:243` của code gốc (trong một bản sao) thành b_t theo độ dài từng nhật ký, rồi chạy lại mục 3 của script để thấy hai dãy logits trùng nhau. Gợi ý: độ dài từng nhật ký là `mask.sum(1, keepdim=True)`.
