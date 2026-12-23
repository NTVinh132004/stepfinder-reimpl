# Phase 3: Phương pháp (slide 7–22)

## Nắm ý chính: pipeline 4 khối

```
Nhật ký T bước ─► (1) Mã hoá Qwen3 ─► C (T×128), R (T×32)
                        │
                        ▼
               (2) TFE: LayerNorm → BiLSTM 2 tầng → LayerNorm   → H_out (T×128)
                        │
                        ▼
               (3) ASI: attention 2 đầu + bias α·cos(tác tử) + cổng tác tử → H_final (T×128)
                        │
                        ▼
               (4) Chấm điểm: MLP(H_final) + β·Δ (biến động) + γ·b (vị trí) → điểm mỗi bước
                        │
                        ▼
                     argmax = bước lỗi dự đoán
Huấn luyện: L = CE(điểm, nhãn) + λ·L_temporal (dự đoán trạng thái bước kế tiếp)
```

Ghi nhớ bằng 4 câu:
1. **Qwen3** biến chữ thành vector. Encoder bị **đóng băng**, không huấn luyện.
2. **BiLSTM** đặt mỗi bước vào ngữ cảnh trước và sau.
3. **Attention có thêm thông tin tác tử** nối các bước liên quan.
4. **Điểm cuối = điểm học được + biến động + ưu tiên bước sớm.**

Tổng số tham số huấn luyện được: **khoảng 278 nghìn**, gồm TFE 199K, ASI 37K, MLP 8K và đầu temporal 33K (đếm từ `src/stepfinder_reimpl/model.py`).

---

## 3.1 Mã hoá từng bước (slide 9)

- Mô hình: **Qwen3-Embedding-0.6B** (revision `97b0c614`), **đóng băng**.
- Mỗi bước có hai chuỗi: **nội dung** c_t và **tên tác tử** r_t. Mỗi chuỗi được mã hoá riêng.
- **Last-token pooling:** lấy vector của token cuối cùng làm embedding cho cả chuỗi. Qwen3-Embedding được huấn luyện theo cách này.
- **Cắt chiều kiểu Matryoshka:** vector gốc có 1024 chiều. Lấy **128 chiều đầu** cho nội dung và **32 chiều đầu** cho tác tử. Qwen3-Embedding được huấn luyện với Matryoshka Representation Learning, nên các chiều đầu đã mang nhiều thông tin nhất.
- Kết quả là hai ma trận **C ∈ R^{T×128}** và **R ∈ R^{T×32}**.
- Chi tiết code gốc: không chuẩn hoá L2, không dùng instruction prompt, `max_length` 8192, chạy fp16 trên GPU.

Trong ví dụ (slide 9): bước 2 và 3 đều do tác tử SQL thực hiện nên **cùng vector tác tử**, còn vector nội dung khác nhau.

## 3.2 TFE: ngữ cảnh hai chiều với BiLSTM (slide 10–12)

**Công thức:** H_out = LayerNorm(BiLSTM(LayerNorm(C))). BiLSTM 2 tầng, mỗi chiều 64 đơn vị ẩn, ghép lại thành **64 + 64 = 128**, dropout 0,5.

### Ô LSTM (slide 10, rất hay bị hỏi)

Tại bước t, với đầu vào x_t, trạng thái ẩn h_{t−1} và ô nhớ c_{t−1}:

| Cổng | Công thức | Ý nghĩa |
|---|---|---|
| Quên (forget) | f_t = σ(W_f·[h_{t−1}, x_t] + b_f) | Giữ lại bao nhiêu phần trí nhớ cũ |
| Vào (input) | i_t = σ(W_i·[h_{t−1}, x_t] + b_i) | Ghi bao nhiêu thông tin mới |
| Ứng viên | c̃_t = tanh(W_c·[h_{t−1}, x_t] + b_c) | Nội dung mới đề xuất |
| Ô nhớ | c_t = f_t ⊙ c_{t−1} + i_t ⊙ c̃_t | Cộng có kiểm soát, nên gradient đi xa được |
| Ra (output) | o_t = σ(W_o·[h_{t−1}, x_t] + b_o) | Lộ ra bao nhiêu phần ô nhớ |
| Trạng thái ẩn | h_t = o_t ⊙ tanh(c_t) | Đầu ra tại bước t |

**Vì sao LSTM tốt hơn RNN thường:** ô nhớ c_t được cập nhật bằng **phép cộng** có cổng, nên gradient không bị nhân liên tiếp và triệt tiêu như RNN thường (vanishing gradient).

### Hai chiều (Bidirectional)

- Một LSTM đọc từ bước 1 → T (chiều thuận), một LSTM đọc từ T → 1 (chiều ngược). Hai trạng thái ẩn được ghép lại tại mỗi bước.
- Trong ví dụ (slide 12):
  - Chiều **thuận** đến bước 3 đã thấy kế hoạch yêu cầu quý I.
  - Chiều **ngược** về bước 3 đã thấy báo cáo dùng 150 tỷ cho quý I.
  - Hai phía cộng lại cho thấy bước 3 bất thường.
- Dùng được hai chiều vì bài toán phân tích **sau khi phiên đã kết thúc**: cả nhật ký đã có sẵn, không phải dự đoán trực tuyến.

### LayerNorm

Chuẩn hoá từng vector về trung bình 0, phương sai 1 theo chiều đặc trưng, rồi nhân và cộng tham số học được. Mục đích là giúp huấn luyện ổn định. Khác BatchNorm ở chỗ LayerNorm không phụ thuộc vào batch, nên hợp với chuỗi có độ dài khác nhau.

## 3.3 ASI: liên hệ giữa các bước có xét tác tử (slide 13–15)

### Multi-head attention (Eq. 3)

- Từ H_out tạo ra Q = H·W_Q, K = H·W_K, V = H·W_V. Có **2 đầu**, mỗi đầu **32 chiều**.
- E = Q·Kᵀ / √d_k là ma trận **T × T**: hàng i cho biết bước i "nhìn" sang từng bước j mạnh đến đâu. Chia cho √d_k để tích vô hướng không quá lớn, tránh softmax bị bão hoà.
- Ví dụ (slide 14) có T = 6 nên là ma trận 6 × 6. Hàng 3 cho thấy bước 3 tham chiếu bước 1 (kế hoạch), bước 2 (cùng tác tử) và bước 6 (báo cáo).

### Bias theo tác tử (Eq. 4)

- **B_ij = cos(r_i, r_j)**: độ tương đồng cosine giữa vector tên tác tử của bước i và bước j.
- **Attn = softmax(E + α·B)**: hai bước cùng tác tử (cos = 1) được cộng thêm α vào điểm tương tác.
- Ví dụ (slide 15): 1,50 + 0,1 × 1 = **1,60**, với α = 0,1 là cấu hình Alg.
- Ý tưởng: một tác tử hay mắc lỗi lặp lại, và các bước cùng tác tử thường liên quan đến nhau.

### Residual và cổng tác tử (Eq. 5)

- **Residual:** H_attn = H_out + Attn·V. Code gốc có thêm một phép chiếu `out_proj` 64 → 128, vì 2 đầu × 32 = 64 chiều không khớp 128 chiều của H_out. Paper không ghi phép chiếu này (deviation M1).
- **Cổng:**
  - r̄ = trung bình vector tác tử của cả nhật ký.
  - g = σ(W_g·r̄ + b_g).
  - **H_final = H_attn ⊙ (1 + α·g)**.
- Cổng điều chỉnh **từng chiều đặc trưng**, và **mọi bước dùng chung một bộ hệ số**, vì r̄ là của cả nhật ký. Nó mã hoá "đội tác tử này là ai".
- **Cùng một α** dùng cho cả bias lẫn cổng.

## 3.4 Chấm điểm bước lỗi (slide 16–20)

### Điểm ban đầu từ MLP (Eq. 6, slide 16)

ℓ_t = W₂·GELU(W₁·h_t + b₁) + b₂, đi từ 128 → 64 → 1. GELU là một hàm kích hoạt mượt, gần giống ReLU.

Trong ví dụ, MLP cho **bước 6 điểm cao nhất (1,1)**, vì báo cáo cuối ghi rõ con số sai. Nếu chỉ dùng MLP sẽ chọn sai. Đây là lý do cần hai thành phần tiếp theo.

### Sai phân đa thang (Multi-scale differencing, Eq. 7–8, slide 17–18)

**Công thức:** D_t^(s) = ‖h_t − s·h_{t−1} + (s−1)·h_{t−s}‖₂, với S = {1, 2}.
- **s = 1:** ‖h_t − h_{t−1}‖, là **sai phân bậc một**: trạng thái đổi bao nhiêu so với bước trước.
- **s = 2:** ‖h_t − 2h_{t−1} + h_{t−2}‖ = ‖(h_t − h_{t−1}) − (h_{t−1} − h_{t−2})‖, là **sai phân bậc hai**: tốc độ thay đổi có đột ngột đổi không, giống "gia tốc".
- Các bước t < s không đủ lịch sử nên được gán 0.
- **Chuẩn hoá:** chia mỗi D^(s) cho trung bình của nó trên trajectory, để không phụ thuộc độ lớn tuyệt đối. Sau đó Δ_t = trung bình theo s.

Ví dụ với dãy 1, 2, 6, 7, 8, 9:

| | B1 | B2 | B3 | B4 | B5 | B6 |
|---|---|---|---|---|---|---|
| Bậc một | 0 | 1 | **4** | 1 | 1 | 1 |
| Bậc hai | 0 | 0 | **3** | 3 | 0 | 0 |
| Δ = (bậc một ÷ (8/6) + bậc hai ÷ 1) / 2 | 0 | 0,375 | **3** | 1,875 | 0,375 | 0,375 |

Trực giác: **bước gây lỗi là nơi biểu diễn "rẽ hướng" đột ngột**.

### Ưu tiên vị trí (Position bias, Eq. 9, slide 19)

- **b_t = −(t − 1)/(T − 1)**: bước 1 có b = 0, bước cuối có b = −1.
- Lý do: định nghĩa nhãn chọn bước **sớm nhất**, và lỗi sớm lan sang nhiều bước sau.
- Với T = 6 và γ = 0,4: bước 3 bị trừ 0,16, bước 6 bị trừ 0,40.

### Điểm cuối (Eq. 10, slide 20)

**ℓ_final = ℓ + β·Δ + γ·b**. Với cấu hình Alg β = 0,9, γ = 0,4:

| Bước | MLP | 0,9·Δ | 0,4·b | Điểm cuối |
|---|---|---|---|---|
| 1 | 0,1 | 0 | 0 | 0,1000 |
| 2 | 0,2 | 0,3375 | −0,08 | 0,4575 |
| **3** | 0,6 | **2,7000** | −0,16 | **3,1400** |
| 4 | 0,8 | 1,6875 | −0,24 | 2,2475 |
| 5 | 0,5 | 0,3375 | −0,32 | 0,5175 |
| 6 | 1,1 | 0,3375 | −0,40 | 1,0375 |

Thứ hạng là 3 > 4 > 6 > 5 > 2 > 1, nên bước 3 được kiểm tra trước (slide 22).

> Các số MLP và dãy trạng thái là **giả lập để minh hoạ**. Script [`kiem_tra_vi_du.py`](kiem_tra_vi_du.py) tính lại toàn bộ bảng này, và mọi số trên slide đều khớp.

## 3.5 Hai mục tiêu huấn luyện (slide 21)

- **Nhiệm vụ chính, cross-entropy (Eq. 11):** softmax trên T điểm, mất mát = −ln p(bước đúng).
  - Trong ví dụ: p(bước 3) = 0,581, nên CE = 0,54.
  - Các bước padding bị che (mask) khi tính.
- **Nhiệm vụ phụ, temporal consistency (Eq. 12):** một đầu nhỏ f_θ dự đoán ĥ_{t+1} từ h_t. Mất mát = trung bình ‖ĥ_t − h_t‖² trên T − 1 cặp liên tiếp.
  - Ví dụ: 9,10 / 5 = 1,82.
  - Ý tưởng: buộc biểu diễn biến đổi "mượt" và dự đoán được. Bước khó dự đoán từ bước trước chính là bước bất thường.
  - **Chỉ dùng khi huấn luyện**, không dùng khi suy luận.
- **Tổng:** L = L_CE + λ·L_temporal. Ví dụ: 0,54 + 0,9 × 1,82 = 2,18.

**Chi tiết huấn luyện (Bảng 1):** AdamW, weight decay 1e-5, batch 16, tối đa 50 epoch, gradient clipping 1,0, early stopping sau 10 epoch không cải thiện.

| | lr | α | β | γ | λ |
|---|---|---|---|---|---|
| Alg | 1e-3 | 0,1 | 0,9 | 0,4 | 0,9 |
| HC | 1e-5 | 0,3 | 0,1 | 0,75 | 0,02 |

Lý do HC dùng λ rất nhỏ: nhật ký HC dài (tới 130 bước). L_temporal cộng bình phương trên 128 chiều nên rất lớn (cỡ 10–100), lấn át CE (cỡ 2–4). Repo đã đo: trên HC, mọi λ ≥ 0,1 làm accuracy rơi xuống còn 2–12% (`experiments/tables/s42_full.md`, Hình 5).

## 3.6 Suy luận (slide 22)

Mã hoá các bước → chạy mạng → **xếp hạng** các bước theo điểm. Người kiểm tra xem lần lượt từ bước có điểm cao nhất. Vì cho ra thứ hạng nên đo được Acc@3 và MRR@3, đúng với cách dùng thực tế là "gợi ý vài chỗ cần kiểm tra".

---

## Điểm khác giữa paper và code gốc (nên biết, có thể bị hỏi)

| Mã | Điểm khác | Ảnh hưởng đã đo trong repo |
|---|---|---|
| M1 | Code có thêm `out_proj` sau attention | Bắt buộc để khớp chiều |
| **M2** | Code tính position bias theo **T_max của batch**, paper (Eq. 9) theo **T của từng trajectory** | Không đáng kể trên Alg. Trên HC, cách của code cao hơn **+5,75 điểm** (6 seed, t = 3,37) |
| M4 | Code chia trung bình của sai phân tính cả các số 0 ở đầu | Nhỏ. Slide làm **giống code** (chia 8/6 tính cả bước 1) |
| M6 | L_temporal không chia theo số chiều, nên rất lớn | Giải thích vì sao λ phải nhỏ trên HC |
| T1 | **Code chọn checkpoint theo test accuracy** | Con số của paper lạc quan (phase 5) |

## Câu hỏi thầy có thể hỏi

<details><summary><b>Q1. Sao không fine-tune Qwen3 mà lại đóng băng?</b></summary>

Có ba lý do:
- Rẻ và nhanh: embedding tính một lần rồi lưu lại, sau đó train mạng nhỏ hàng chục lần chỉ mất vài phút.
- Dữ liệu train chỉ có vài nghìn nhật ký, nên fine-tune 0,6B tham số dễ overfit.
- Thời gian suy luận thấp hơn vì không cần chạy backward.

Đánh đổi là embedding không được tối ưu riêng cho bài toán.
</details>

<details><summary><b>Q2. Cắt 1024 chiều xuống 128 có mất thông tin không?</b></summary>

Có mất, nhưng ít, vì Qwen3-Embedding được huấn luyện theo Matryoshka: các chiều đầu đã chứa phần lớn thông tin. Lợi ích là mạng phía sau nhỏ hơn và ít overfit hơn trên dữ liệu nhỏ. Tên tác tử chỉ cần 32 chiều vì số tác tử ít và tên ngắn.
</details>

<details><summary><b>Q3. Tại sao dùng BiLSTM mà không dùng Transformer cho TFE?</b></summary>

- Trong ablation của paper, đổi sang Transformer cho 26,45 so với 29,63 trên Alg.
- Trên tập nhỏ, LSTM có sẵn "định kiến thứ tự" (inductive bias) nên không cần positional encoding và ít overfit hơn.
- Repo cũng thấy Transformer + λ = 0,9 trên Alg không học được (11,90%), vì loss phụ lấn át.
- Còn ASI đã là một tầng attention đặt **sau** BiLSTM, nên mô hình có cả hai loại thông tin: thứ tự và liên kết xa.
</details>

<details><summary><b>Q4. Vì sao cần cả attention khi BiLSTM đã có ngữ cảnh hai chiều?</b></summary>

BiLSTM truyền thông tin **tuần tự**, nên với nhật ký dài, thông tin từ bước xa bị mờ đi. Attention nối **trực tiếp** hai bước bất kỳ, ví dụ bước 3 với bước 6 cách xa. Ngoài ra, bias tác tử chỉ đưa vào được qua attention.
</details>

<details><summary><b>Q5. Cosine giữa hai vector tên tác tử bằng 1 nghĩa là gì? Nếu hai tác tử tên gần giống nhau thì sao?</b></summary>

Cos = 1 khi hai vector cùng hướng, ví dụ cùng một tên. Hai tên khác nhưng gần nghĩa (như "SQL_Agent" và "Database_Agent") có cos cao nhưng nhỏ hơn 1. Đây vừa là ưu điểm (chia sẻ thông tin giữa các vai tương tự) vừa là điểm yếu (có thể nhập nhầm hai tác tử khác nhau).
</details>

<details><summary><b>Q6. Vì sao chia √d_k trong attention?</b></summary>

Tích vô hướng của hai vector d_k chiều có phương sai tăng theo d_k. Giá trị lớn làm softmax gần one-hot và gradient gần 0. Chia √d_k giữ phương sai khoảng 1.
</details>

<details><summary><b>Q7. Sai phân bậc hai có ý nghĩa gì trực quan?</b></summary>

Sai phân bậc một là "vận tốc", tức trạng thái đổi bao nhiêu. Sai phân bậc hai là "gia tốc", tức thay đổi có đột ngột tăng hay giảm không. Một bước lỗi thường làm câu chuyện **rẽ hướng**: vận tốc nhảy vọt (bậc một lớn) và gia tốc lớn. Trong ví dụ, bước 3 và 4 có cùng bậc hai (= 3), nhưng bước 3 có bậc một lớn hơn (4 so với 1) nên Δ cao hơn (3 so với 1,875).
</details>

<details><summary><b>Q8. Position bias có làm mô hình luôn chọn bước 1 không?</b></summary>

Không, vì γ·b chỉ là một số hạng cộng thêm, tối đa là γ (0,4 trên Alg), trong khi điểm MLP và Δ có thể chênh nhiều hơn. Nhưng bias này có lợi khi dữ liệu test thực sự lệch về đầu: trên Alg test, chỉ số bước lỗi trung bình là 3,0 (đếm từ 0, tức khoảng bước thứ 4), trong khi trên train là 8,0. Riêng bước thứ 2 (chỉ số 1) đã chiếm 34/126 nhật ký test (27%).
</details>

<details><summary><b>Q9. Temporal consistency loss giúp gì? Có chứng minh được không?</b></summary>

Paper báo rằng bỏ nó làm giảm 4,5 điểm trên Alg và 6,3 điểm trên HC. Repo chạy lại 5 seed trên Alg **không thấy** mức giảm này (29,68 so với 29,52). Lý do có thể là L_temporal quá lớn và lấn át CE (M6). Đây là một kết luận **chưa tái lập được**, nên trả lời trung thực.
</details>

<details><summary><b>Q10. Tại sao HC dùng lr 1e-5 còn Alg 1e-3?</b></summary>

Paper chọn bằng grid search nhưng không giải thích. HC có ít nhật ký test (58), nhật ký dài, và phân phối train khác test, nên lr nhỏ giúp không overfit nhanh. Lưu ý quan trọng: paper không nói grid search chạy trên tập nào. Nếu chạy trên test thì đó là một dạng rò rỉ.
</details>

<details><summary><b>Q11. Cổng g dùng trung bình tác tử của cả nhật ký thì có ý nghĩa gì?</b></summary>

g giống nhau ở mọi bước, nên nó không giúp phân biệt bước này với bước khác. Nó chỉ co giãn các chiều đặc trưng theo "loại đội tác tử" (ví dụ đội có tác tử SQL thì nhấn mạnh chiều liên quan đến dữ liệu). Ablation "w/o AI" (bỏ cả bias lẫn cổng) của paper chỉ giảm 1,6 điểm trên Alg, và repo không thấy giảm.
</details>
