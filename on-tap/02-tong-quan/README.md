# Phase 2: Tổng quan nghiên cứu (slide 5–6)

## Nắm ý chính

Có ba nhóm cách tiếp cận được so sánh trong paper:

| Nhóm | Cách làm | Ưu | Nhược |
|---|---|---|---|
| **LLM với lời nhắc** (GPT-4o) | Cho LLM đọc nhật ký rồi trả lời bước lỗi | Không cần huấn luyện | Chậm, tốn token, kém trên nhật ký dài |
| **Mô hình chuỗi** (BiGRU, TCN, Transformer) | Học từ dữ liệu có nhãn | Nhanh | Không dùng thông tin tác tử và biến động |
| **StepFinder** | Mô hình chuỗi + tác tử + biến động + vị trí | Nhanh, chính xác hơn (theo paper) | Cần dữ liệu huấn luyện |

**Thông điệp chính:** dùng LLM **chỉ để mã hoá** (embedding) từng bước, rồi để một mạng nhỏ học quy luật theo thời gian. Mạng chỉ chấm điểm, không sinh văn bản, nên rẻ và nhanh.

## Hiểu sâu

### Ba cách hỏi LLM (từ benchmark Who&When)

| Cách | Làm gì | Hạn chế (slide 5) |
|---|---|---|
| **All-at-Once** (đọc toàn bộ) | Đưa cả nhật ký vào một prompt, hỏi bước nào lỗi | Nhật ký dài → thông tin dư thừa gây nhiễu; HC trung bình 17 nghìn token |
| **Step-by-Step** (đọc từng bước) | Đọc lần lượt, hỏi "bước này có lỗi không?", dừng ở bước đầu tiên được cho là lỗi | Nhiều lần gọi LLM nên chậm nhất; có thể dừng sớm ở một lỗi nhỏ không quyết định |
| **Binary Search** (tìm nhị phân) | Hỏi lỗi nằm nửa đầu hay nửa sau, rồi chia tiếp | Chọn sai một lần là loại luôn bước đúng |

- Biến thể **(G)** cho LLM xem thêm đáp án đúng (ground truth) của câu hỏi.
- Kết quả tốt nhất của GPT-4o theo Bảng 2 paper: **20,11%** trên Alg (Step-by-Step có G) và **7,47%** trên HC (Step-by-Step). Thấp hơn hoặc ngang chọn ngẫu nhiên trên một số cấu hình (Random: 15,08 / 4,60).

### Mô hình chuỗi (baseline học máy)

Paper §5.4 thay khối TFE + ASI bằng một encoder chuỗi, giữ cùng MLP chấm điểm:
- **BiGRU:** giống BiLSTM nhưng có 2 cổng thay vì 3, ít tham số hơn.
- **TCN** (Temporal Convolutional Network): tích chập 1 chiều có dilation (giãn), chỉ nhìn quá khứ (causal).
- **Transformer:** self-attention + positional encoding.

Paper không công bố code baseline. Repo này tự cài theo mô tả (xem `docs/deviations.md`, S4).

### StepFinder khác gì (slide 6)

Ba thông tin mà baseline chuỗi không có:
1. **Tác tử thực hiện:** dùng làm bias cho attention và làm cổng (gating).
2. **Biến động của trạng thái:** multi-scale differencing. Bước làm biểu diễn "đổi hướng" mạnh thì đáng nghi.
3. **Vị trí bước:** ưu tiên bước sớm.

Cộng thêm một **mục tiêu phụ** khi huấn luyện: dự đoán trạng thái kế tiếp (temporal consistency).

**Đánh đổi (slide 6):** giảm thời gian suy luận, đổi lại phải **tạo dữ liệu huấn luyện**. Who&When chỉ có 184 nhật ký test, nên tác giả dùng LLM sinh thêm khoảng 4.168 nhật ký train (phase 4).

### Các nghiên cứu cùng thời (slide 30, Bảng 7 paper)

- **AgenTracer** và **CDC-MAS** đạt cao hơn StepFinder trên Alg (36–43%) nhưng thấp hơn trên HC.
- Số liệu này **tác giả trích lại từ paper khác**, không chạy cùng điều kiện, nên chỉ để tham khảo. Repo này **không chạy** các phương pháp đó.

## Câu hỏi thầy có thể hỏi

<details><summary><b>Q1. Sao không fine-tune luôn một LLM để trả lời bước lỗi?</b></summary>

Có thể làm, nhưng rất tốn kém: LLM phải đọc cả nhật ký (HC trung bình khoảng 17–19 nghìn token) cho mỗi lần huấn luyện và suy luận. StepFinder đóng băng mô hình embedding 0,6B tham số, chỉ huấn luyện một mạng nhỏ khoảng vài trăm nghìn tham số, nên chạy được cả trên CPU. Paper không so sánh với LLM fine-tune.
</details>

<details><summary><b>Q2. Sao LLM mạnh như GPT-4o lại kém, thậm chí ngang ngẫu nhiên?</b></summary>

Có ba lý do chính:
- Nhật ký dài làm LLM mất chú ý ("lost in the middle").
- Bước lỗi quyết định thường **trông hợp lệ khi đứng riêng**, như bước 3 trong ví dụ doanh thu.
- LLM có xu hướng chỉ vào nơi lỗi **lộ ra** chứ không phải nơi lỗi **bắt đầu**.

Ngoài ra, nhãn của Who&When tự nó cũng khó: người gán nhãn cũng có độ bất đồng.
</details>

<details><summary><b>Q3. Vì sao so với BiGRU, TCN, Transformer là công bằng?</b></summary>

Paper dùng chung embedding, chung MLP chấm điểm và chung dữ liệu, chỉ đổi encoder. Tuy vậy paper không công bố hyperparameter của baseline. Khi repo này cài lại và train với cùng lịch như StepFinder, các baseline đạt 28–30% trên Alg, ngang StepFinder (xem phase 5). Đây là điểm nên nói thật nếu thầy hỏi sâu.
</details>

<details><summary><b>Q4. TCN khác RNN thế nào?</b></summary>

TCN dùng tích chập 1 chiều theo trục thời gian. Có hai điểm chính:
- **Causal padding:** chỉ đệm bên trái, để bước t chỉ thấy các bước ≤ t.
- **Dilation 2^i:** tầng sau "nhìn" xa hơn theo cấp số nhân.

So với RNN, TCN tính song song được và gradient ổn định hơn, nhưng vùng nhìn (receptive field) bị giới hạn bởi số tầng và kích thước kernel.
</details>
