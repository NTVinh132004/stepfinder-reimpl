# Ngân hàng câu hỏi tổng hợp

Câu hỏi được sắp từ dễ đến khó. Cách dùng: một người đọc câu hỏi, người kia trả lời **thành lời trong khoảng 30 giây**, rồi mới mở đáp án. Đánh dấu ✗ những câu trả lời chưa trôi chảy để ôn lại.

Ở đây chỉ có đáp án ngắn. Giải thích chi tiết nằm ở file của từng phase (đường dẫn ở cuối mỗi đáp án).

## A. Cơ bản: phải trả lời được ngay

<details><summary><b>A1. StepFinder giải bài toán gì? Đầu vào, đầu ra là gì?</b></summary>

Bài toán là tìm bước gây ra thất bại trong nhật ký của một hệ đa tác tử đã chạy hỏng. Đầu vào là T bước, mỗi bước gồm (tên tác tử, nội dung). Đầu ra là một điểm cho mỗi bước; argmax là bước dự đoán. → phase 1
</details>

<details><summary><b>A2. Kể tên 4 khối của mô hình theo thứ tự.</b></summary>

1. Mã hoá bằng Qwen3-Embedding (đóng băng): nội dung 128 chiều, tác tử 32 chiều.
2. TFE: BiLSTM 2 tầng.
3. ASI: attention 2 đầu, cộng bias cosine giữa tác tử, cộng cổng tác tử.
4. Chấm điểm: MLP + β·biến động + γ·vị trí.

→ phase 3
</details>

<details><summary><b>A3. Loss gồm những gì?</b></summary>

L = CE(softmax trên T bước, nhãn) + λ·L_temporal. L_temporal là sai số bình phương khi dự đoán trạng thái ẩn bước kế tiếp từ bước hiện tại. → phase 3.5
</details>

<details><summary><b>A4. Dataset là gì? Alg và HC khác nhau thế nào?</b></summary>

Dataset là Who&When, gồm 184 nhật ký thất bại.
- Alg: 126 nhật ký, hệ tác tử do CaptainAgent tự sinh, nhật ký ngắn (tối đa 10 bước).
- HC: 58 nhật ký, hệ Magentic-One do người thiết kế, nhật ký dài (tối đa 130 bước).

Dữ liệu train (1.564 và 2.604 nhật ký) do LLM sinh lại. → phase 4
</details>

<details><summary><b>A5. Kết quả chính là bao nhiêu? So với ai?</b></summary>

29,63% (Alg) và 22,99% (HC). Mô hình chuỗi tốt nhất đạt 24,87 / 12,64; GPT-4o tốt nhất đạt 20,11 / 7,47; chọn ngẫu nhiên đạt 15,08 / 4,60. → phase 4
</details>

<details><summary><b>A6. Acc@3 và MRR@3 là gì?</b></summary>

- Acc@3 là tỉ lệ nhật ký có bước đúng nằm trong 3 bước điểm cao nhất.
- MRR@3 là trung bình của 1/hạng nếu bước đúng ở hạng ≤ 3, ngược lại tính 0.

→ phase 4
</details>

## B. Hiểu cơ chế: thầy hỏi "tại sao"

<details><summary><b>B1. Tại sao dùng BiLSTM hai chiều?</b></summary>

Bước lỗi thường trông đúng khi đứng riêng. Phải nhìn cả kế hoạch phía trước và hệ quả phía sau mới thấy nó sai. Nhật ký đã kết thúc nên đọc ngược được. Ablation cho thấy LSTM một chiều trên HC chỉ đạt 9,20% so với 22,99%. → phase 3.2
</details>

<details><summary><b>B2. Cơ chế cổng của LSTM hoạt động thế nào?</b></summary>

- Cổng quên f quyết định giữ bao nhiêu ô nhớ cũ.
- Cổng vào i quyết định ghi bao nhiêu nội dung mới c̃.
- c_t = f ⊙ c_{t−1} + i ⊙ c̃.
- Cổng ra o quyết định h_t = o ⊙ tanh(c_t).

Ô nhớ được cập nhật bằng phép cộng nên tránh được vanishing gradient. → phase 3.2
</details>

<details><summary><b>B3. Thông tin tác tử vào mô hình ở đâu?</b></summary>

Ở hai chỗ, cùng dùng hệ số α:
- Bias α·cos(r_i, r_j) cộng vào điểm attention trước softmax.
- Cổng H_final = H_attn ⊙ (1 + α·σ(W·r̄)), với r̄ là trung bình vector tác tử của cả nhật ký.

→ phase 3.3
</details>

<details><summary><b>B4. Multi-scale differencing tính gì? Vì sao S = {1, 2}?</b></summary>

- s = 1: ‖h_t − h_{t−1}‖, mức thay đổi.
- s = 2: ‖h_t − 2h_{t−1} + h_{t−2}‖, mức đổi hướng.

Chuẩn hoá theo trung bình của nhật ký rồi lấy trung bình hai thang. Bước lỗi là nơi biểu diễn rẽ hướng đột ngột. Paper không giải thích vì sao chọn {1, 2}: đó là một hyperparameter. → phase 3.4
</details>

<details><summary><b>B5. Position bias là gì, có hợp lý không?</b></summary>

b_t = −(t−1)/(T−1), cộng γ·b_t vào điểm. Lý do: nhãn được định nghĩa là bước lỗi **sớm nhất**, và lỗi sớm lan sang các bước sau. Rủi ro là mô hình học "đoán sớm" thay vì hiểu nội dung. Repo đo được: tắt PB trên Alg không làm giảm accuracy. → phase 3.4, 5
</details>

<details><summary><b>B6. Tính lại điểm cuối của bước 3 trong ví dụ.</b></summary>

0,6 + 0,9 × 3 + 0,4 × (−0,4) = 0,6 + 2,7 − 0,16 = **3,14**. Δ của bước 3 bằng (4 ÷ (8/6) + 3 ÷ 1)/2 = (3 + 3)/2 = 3. Chạy `kiem_tra_vi_du.py` để xem chi tiết. → phase 3.4
</details>

<details><summary><b>B7. Tại sao softmax cho bước 3 xác suất 58,1%?</b></summary>

p₃ = e^{3,14} / Σ e^{điểm} = 23,10 / 39,75 ≈ 0,581. Khi đó CE = −ln 0,581 ≈ 0,54. → phase 3.5
</details>

<details><summary><b>B8. Vì sao HC dùng λ = 0,02 còn Alg dùng 0,9?</b></summary>

L_temporal cộng bình phương trên 128 chiều nên rất lớn, nhất là với nhật ký dài, và lấn át CE. Repo đo được: trên HC, mọi λ ≥ 0,1 làm accuracy rơi xuống còn 2–12%. → phase 3.5
</details>

## C. Phản biện: thầy thử độ hiểu sâu

<details><summary><b>C1. Kết quả của paper có tin được không?</b></summary>

Con số tái lập được (repo đạt 29,52 so với 29,63 trên Alg), nhưng code gốc chọn checkpoint và early-stop **trên tập test**. Nếu chọn trên validation, kết quả còn 22–25% (Alg) và khoảng 11% (HC), ngang các baseline. → phase 5
</details>

<details><summary><b>C2. Nhóm có dám nói StepFinder tốt hơn baseline không?</b></summary>

Theo paper thì có. Khi nhóm cài lại baseline và train cùng điều kiện, chúng ngang StepFinder: 28–30% trên Alg dưới paper protocol. Paper không công bố code baseline, nên kết luận "vượt baseline" chưa được xác nhận độc lập. → phase 5
</details>

<details><summary><b>C3. Train và test có thực sự tách biệt?</b></summary>

Không hoàn toàn. Sau khi bỏ đường dẫn file đính kèm, 15/126 câu hỏi test Alg trùng câu hỏi train (HC: 2 khớp hoàn toàn, 4 nếu tính cả gần khớp). Bỏ các file này thì accuracy đổi dưới 1 điểm. → phase 5
</details>

<details><summary><b>C4. Vì sao số nhiệm vụ trong kho (87, 145) ít hơn paper ghi (92, 186)?</b></summary>

Chưa giải thích được. Có thể paper đếm nhiệm vụ theo cách khác (ví dụ tính cả biến thể câu hỏi), hoặc kho công khai thiếu một phần dữ liệu. Nhóm ghi lại như một điểm chưa khớp.
</details>

<details><summary><b>C5. Code gốc khác paper ở đâu quan trọng nhất?</b></summary>

Có hai điểm:
1. Chọn checkpoint trên test (paper không nói).
2. Position bias theo T_max của batch thay vì T của nhật ký (M2). Trên HC, điểm này tạo khác biệt +5,75 điểm (6 seed, có ý nghĩa thống kê), và làm dự đoán phụ thuộc vào việc nhật ký nằm cùng batch với nhật ký nào.

→ phase 3, 5
</details>

<details><summary><b>C6. StepFinder có tổng quát sang hệ tác tử khác không?</b></summary>

Chưa chứng minh được. Hai mô hình được train riêng cho Alg và HC, với hyperparameter rất khác nhau (lr chênh 100 lần). Với hệ tác tử mới, nhiều khả năng phải sinh dữ liệu và train lại.
</details>

<details><summary><b>C7. Nếu được làm tiếp, nhóm sẽ làm gì?</b></summary>

1. Chọn checkpoint trên validation và báo nhiều seed.
2. Tách train/test theo mã câu hỏi **trước khi** sinh dữ liệu.
3. Chuẩn hoá L_temporal theo số chiều để λ ổn định giữa hai tập.
4. Thử nghiệm nhân quả: sửa bước được dự đoán, chạy lại hệ tác tử, xem phiên có thành công không.
5. So sánh với LLM nhỏ được fine-tune.
</details>

<details><summary><b>C8. Thời gian của StepFinder có so sánh công bằng với LLM không?</b></summary>

Chỉ một phần. StepFinder tính cả mã hoá, nhưng không tính chi phí sinh khoảng 4.168 nhật ký train bằng LLM và chi phí huấn luyện. Trên HC chỉ nhanh hơn đọc toàn bộ 9%. Repo đo trên T4 còn chậm hơn paper khoảng 2,5 lần, do khác GPU. → phase 4
</details>

<details><summary><b>C9. Ví dụ doanh thu lấy từ đâu?</b></summary>

Nhóm tự dựng để minh hoạ, không có trong paper. Các điểm MLP và trạng thái ẩn đều là số giả lập. Mọi phép tính trên đó đã được kiểm tra lại bằng script.
</details>

<details><summary><b>C10. Số trên slide 5.2 chạy bao nhiêu seed, protocol nào?</b></summary>

**Người phụ trách slide 5.2 phải tự trả lời được câu này.** Repo chỉ xác nhận "môi trường B = 28,41% trên Alg": code gốc, Kaggle 2×T4, fp16, 5 seed (0–4), chọn checkpoint trên test. Các số khác trên slide 5.2 không có trong log của repo (xem bảng nguồn ở phase 5).
</details>

## D. Thuật ngữ cần nói được bằng lời của mình

| Thuật ngữ | Giải thích ngắn |
|---|---|
| Embedding | Vector số biểu diễn nghĩa của một đoạn văn bản |
| Last-token pooling | Lấy vector của token cuối làm đại diện cho cả câu |
| Matryoshka embedding | Embedding được huấn luyện để các chiều đầu đã đủ nghĩa, nên cắt ngắn được |
| LayerNorm | Chuẩn hoá từng vector về trung bình 0, phương sai 1, không phụ thuộc batch |
| Attention | Mỗi bước tính trọng số "nên nhìn bước nào", rồi lấy trung bình có trọng số |
| Residual | Cộng đầu vào vào đầu ra (x + f(x)) để giữ thông tin và giúp gradient |
| GELU | Hàm kích hoạt mượt, gần giống ReLU |
| Cross-entropy | −ln xác suất mô hình gán cho đáp án đúng |
| AdamW | Adam có weight decay tách riêng |
| Gradient clipping | Giới hạn độ lớn gradient (1,0) để tránh bùng nổ |
| Early stopping | Dừng train khi metric chọn không cải thiện sau 10 epoch |
| Ablation | Bỏ từng thành phần để đo đóng góp của nó |
| Seed | Số khởi tạo ngẫu nhiên; nhiều seed giúp đo độ dao động |
| Data leakage | Thông tin của test lọt vào quá trình train hoặc chọn mô hình |
