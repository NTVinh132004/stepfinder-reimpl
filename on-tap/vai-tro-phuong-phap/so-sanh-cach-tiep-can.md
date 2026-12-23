# Slide 2.1: StepFinder khác gì các cách tiếp cận khác

## Một câu để nhớ

> **LLM với lời nhắc** *đọc và trả lời*. **Mô hình chuỗi** *học chấm điểm từng bước*. **StepFinder** cũng học chấm điểm như mô hình chuỗi, nhưng **nạp thêm ba nguồn thông tin mà mô hình chuỗi không có**: ai làm bước đó (tác tử), bước đó làm câu chuyện "rẽ hướng" mạnh đến đâu (biến động), và bước đó nằm sớm hay muộn (vị trí).

## So sánh theo từng khía cạnh

| Khía cạnh | LLM với lời nhắc (GPT-4o) | Mô hình chuỗi (BiGRU, TCN, Transformer) | StepFinder |
|---|---|---|---|
| **Cách ra quyết định** | *Sinh văn bản*: đọc nhật ký rồi viết câu trả lời "bước X lỗi" | *Chấm điểm*: mỗi bước một con số, lấy bước có điểm cao nhất | *Chấm điểm*, như mô hình chuỗi |
| **Có huấn luyện không** | Không: dùng nguyên GPT-4o, chỉ viết prompt | Có, từ nhật ký có nhãn | Có, từ nhật ký có nhãn |
| **Đầu vào** | Toàn bộ văn bản thô (hàng nghìn đến hàng chục nghìn token) | Embedding nội dung của từng bước (128 chiều) | Embedding **nội dung** (128) **và tên tác tử** (32) |
| **Thông tin tác tử** | Có, nhưng ngầm, do LLM tự đọc tên trong văn bản | **Không dùng** | **Dùng tường minh**: bias α·cos trong attention và cổng tác tử |
| **Quan hệ giữa các bước** | LLM tự suy luận khi đọc | Một encoder: BiGRU, TCN hoặc Transformer | BiLSTM **và** thêm một tầng attention phía sau |
| **Biến động trạng thái** | Không | Không | **Có**: β·Δ, sai phân bậc một và bậc hai giữa các bước liền kề |
| **Vị trí bước** | Không (trừ tìm nhị phân, chia theo vị trí) | Chỉ ngầm qua encoder | **Có, tường minh**: γ·b, ưu tiên bước sớm |
| **Mục tiêu huấn luyện** | — | Chỉ cross-entropy | Cross-entropy + λ·**L_temporal** (đoán trạng thái bước kế tiếp) |
| **Đầu ra** | Một bước (thường không có thứ hạng) | Điểm cho mọi bước, nên có thứ hạng (Acc@3, MRR) | Như mô hình chuỗi |
| **Chi phí mỗi nhật ký** | Cao: gọi LLM lớn, tốn token vào và ra; đọc từng bước còn gọi nhiều lần | Thấp: mã hoá + một mạng nhỏ | Thấp: mã hoá + mạng khoảng 278 nghìn tham số; không sinh token |
| **Chi phí phải trả trước** | Không | Cần dữ liệu có nhãn để train | Như mô hình chuỗi: **cần sinh khoảng 4.168 nhật ký train bằng LLM** |
| **Kết quả theo paper (Alg / HC)** | Tốt nhất 20,11 / 7,47 | 23,28–24,87 / 9,19–12,64 | 29,63 / 22,99 |

## Điểm mấu chốt: StepFinder = mô hình chuỗi + 4 thứ

Trong cả paper lẫn code, **baseline mô hình chuỗi và StepFinder dùng chung** embedding, MLP chấm điểm và dữ liệu (paper §5.4). Khác biệt nằm ở đúng bốn thứ được *cộng thêm*:

```
Mô hình chuỗi:  embedding nội dung ─► encoder (BiGRU / TCN / Transformer) ─► MLP ─► điểm          loss = CE

StepFinder:     embedding nội dung ─► BiLSTM ─► attention + tác tử ─► MLP ─► điểm + β·Δ + γ·b    loss = CE + λ·L_temporal
                embedding tác tử  ────────────────┘   ①                          ②      ③                   ④
```

| Thêm gì | Để giải quyết điều gì | Paper: bỏ thì Alg / HC còn |
|---|---|---|
| ① Attention có xét tác tử (ASI) | Nối trực tiếp các bước xa và các bước cùng tác tử | 27,51 / 18,97 |
| ② Biến động Δ (MsDiff) | Bước lỗi là nơi biểu diễn "rẽ hướng" đột ngột | 29,37 / 19,54 |
| ③ Vị trí b (PB) | Nhãn là bước lỗi **sớm nhất**; lỗi sớm lan sang các bước sau | 26,98 / 20,11 |
| ④ L_temporal (TCLoss) | Buộc biểu diễn biến đổi "mượt", nên bước bất thường nổi bật | 25,13 / 16,67 |

Bản đầy đủ đạt 29,63 / 22,99. Trong code bản viết lại, baseline chính là StepFinder với `seq_baseline=true`: tắt ①②③, đặt λ = 0 cho ④, và đổi encoder (`src/stepfinder_reimpl/model.py:213–214`).

## Ví dụ doanh thu: mỗi cách xử lý ra sao

| Cách | Điều có thể xảy ra |
|---|---|
| **Đọc toàn bộ** | GPT-4o thấy báo cáo ở bước 6 ghi "tăng 50%" sai rõ ràng, nên dễ chỉ vào **bước 6**, tức nơi lỗi lộ ra chứ không phải nơi lỗi bắt đầu |
| **Đọc từng bước** | Đến bước 3, "doanh thu quý II/2025 là 150 tỷ" là một sự thật đúng, nên LLM có thể cho qua. Đến bước 4, phép tính cũng đúng về số học |
| **Tìm nhị phân** | Nếu hỏi "lỗi ở bước 1–3 hay 4–6" mà LLM chọn nửa sau (vì lỗi lộ ra ở đó), bước 3 bị loại ngay |
| **Mô hình chuỗi** | Có ngữ cảnh hai chiều nên có thể nhận ra bước 3 bất thường, nhưng không biết bước 2 và 3 cùng do tác tử SQL thực hiện, và không có tín hiệu "rẽ hướng" hay ưu tiên bước sớm |
| **StepFinder** | MLP một mình vẫn chấm bước 6 cao nhất (1,1). Nhưng Δ của bước 3 rất lớn (trạng thái nhảy từ 2 lên 6) và vị trí sớm, nên điểm cuối bước 3 = **3,14**, vượt bước 4 (2,25) và bước 6 (1,04) |

> Ví dụ và các con số là giả lập do nhóm dựng để minh hoạ, không có trong paper.

## Câu cuối slide: "lợi ích là giảm thời gian suy luận, chi phí bổ sung là tạo dữ liệu huấn luyện"

- **Lợi ích:**
  - LLM phải *sinh* câu trả lời, nên tốn token đầu ra và có độ trễ. Đọc từng bước còn gọi LLM nhiều lần (26–35 giây mỗi nhật ký).
  - StepFinder chỉ *mã hoá* (một lần cho mỗi bước) rồi chạy một mạng nhỏ: 0,61 s trên Alg.
- **Chi phí:**
  - Cách LLM không cần dữ liệu train. StepFinder cần nhật ký có nhãn, mà Who&When chỉ có 184 nhật ký (để làm test), nên tác giả phải **dùng LLM sinh thêm khoảng 4.168 nhật ký** cho cùng các câu hỏi.
  - Chi phí sinh dữ liệu này **không** được tính trong Bảng 6.
  - Với một hệ tác tử mới, nhiều khả năng phải sinh dữ liệu và train lại.
- **Trên HC**, lợi ích về thời gian chỉ còn 9% (3,56 s so với 3,92 s), vì mã hoá nhật ký dài (khoảng 19 nghìn token) chiếm phần lớn thời gian.

## Nếu thầy hỏi sâu: "Vậy StepFinder có thật sự hơn mô hình chuỗi không?"

Trả lời trung thực, vì đây đúng là vai trò rà soát:

- **Theo paper thì hơn:** 29,63 so với 24,87 trên Alg; 22,99 so với 12,64 trên HC.
- **Khi nhóm cài lại baseline** đúng như §5.4 và train cùng lịch, cùng feature:
  - Trên Alg, baseline đạt 28,6–30,2% (chọn checkpoint trên test), **ngang StepFinder** (29,37).
  - Khi chọn trên validation, baseline đạt 20,6–26,2%, so với StepFinder 21,4%.
  - Chỉ chạy 1 seed, nguồn `experiments/tables/s42_full.md`.
- **Paper không công bố code hay hyperparameter của baseline**, nên không biết họ train baseline thế nào. Kết luận "StepFinder vượt mô hình chuỗi" vì vậy **chưa được xác nhận độc lập**.
- **Trong bốn thứ cộng thêm**, ablation 5 seed của repo trên Alg chỉ thấy BiLSTM (TFE) và ASI (dưới paper protocol) có đóng góp. Bỏ vị trí, tác tử hay L_temporal không làm giảm accuracy.

## Ba câu hỏi luyện nhanh

<details><summary><b>1. Điểm giống nhau lớn nhất giữa StepFinder và mô hình chuỗi?</b></summary>

Cả hai đều *chấm điểm từng bước* dựa trên embedding, có huấn luyện, dùng chung MLP và dữ liệu. StepFinder là mô hình chuỗi được cộng thêm tác tử, biến động, vị trí và loss phụ.
</details>

<details><summary><b>2. Tại sao không dùng GPT-4o mà lại dùng Qwen3-Embedding?</b></summary>

StepFinder không cần mô hình *sinh* văn bản, chỉ cần *biểu diễn* văn bản thành vector. Mô hình embedding 0,6B rẻ hơn nhiều, chạy được cục bộ, không tốn token đầu ra. Phần "suy luận" được giao cho mạng nhỏ học từ dữ liệu.
</details>

<details><summary><b>3. LLM có thông tin tác tử, vậy StepFinder "xét thêm tác tử" nghĩa là gì?</b></summary>

"Thêm" là so với **mô hình chuỗi**, vốn chỉ nhận embedding nội dung. LLM thấy tên tác tử trong văn bản nhưng không có cơ chế tường minh nào. StepFinder mã hoá tên tác tử thành vector riêng, rồi dùng vector đó để tăng attention giữa các bước cùng tác tử (α·cos) và để co giãn đặc trưng (cổng).
</details>
