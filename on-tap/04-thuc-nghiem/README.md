# Phase 4: Thực nghiệm trên Who&When (slide 23–30)

## Nắm ý chính

- **Who&When** (Zhang và cộng sự, ICML 2025) là benchmark failure attribution, gồm **184 nhật ký thất bại** có nhãn tác tử và bước lỗi quyết định. Câu hỏi lấy từ **GAIA** và **AssistantBench**.
- Hai tập con:

| | Alg (Algorithm-Generated) | HC (Hand-Crafted) |
|---|---|---|
| Hệ tác tử | Do **CaptainAgent** tự sinh, nhiều đội khác nhau | Con người thiết kế: **Magentic-One** |
| Số nhật ký test | 126 | 58 |
| Độ dài test (TB / max) | 8,7 / 10 bước | 51,6 / 130 bước |
| Dữ liệu train (LLM sinh) | 92 nhiệm vụ × 17 = **1.564** | 186 nhiệm vụ × 14 = **2.604** |

- **Kết quả chính theo paper:** StepFinder đạt **29,63% (Alg)** và **22,99% (HC)**, hơn mô hình chuỗi tốt nhất 4,76 và 10,35 điểm, và nhanh hơn cách đọc toàn bộ bằng LLM.

## Hiểu sâu

### Dữ liệu huấn luyện được tạo ra sao (slide 24)

- Who&When chỉ có 184 nhật ký, không đủ để huấn luyện. Tác giả cho LLM **sinh lại** những phiên thất bại mới cho **cùng câu hỏi**: giữ nguyên đáp án và đội tác tử, nhưng thay đổi đường suy luận và nguyên nhân lỗi. LLM đồng thời gán nhãn tác tử và bước lỗi cho phiên mới.
- Paper khẳng định train và test **tách biệt ở mức nhiệm vụ**. Phase 5 cho thấy điều này không hoàn toàn đúng.
- **Rủi ro:** nhãn train do LLM tạo nên có thể nhiễu, và phân phối train khác test. Ví dụ, trên Alg, chỉ số bước lỗi trung bình ở train là 8,0 nhưng ở test chỉ 3,0.

### Các metric (slide 25)

Ký hiệu: r là thứ hạng của bước đúng trong danh sách xếp theo điểm (1 là cao nhất), t̂ là bước dự đoán, t\* là nhãn.

| Metric | Định nghĩa | Ý nghĩa thực tế |
|---|---|---|
| **Accuracy** (= Acc@1) | tỉ lệ t̂ = t\* | Kiểm tra đúng 1 bước là trúng |
| **Tolerance ±δ** | tỉ lệ \|t̂ − t\*\| ≤ δ, với δ = 1…5 | Trúng trong vùng lân cận |
| **Acc@K** | tỉ lệ r ≤ K | Kiểm tra K gợi ý đầu là trúng |
| **MRR@3** | trung bình của 1/r nếu r ≤ 3, ngược lại 0 | Thưởng nhiều hơn khi đúng ở hạng cao: 1, 1/2, 1/3 |
| **Thời gian / token** | mỗi nhật ký, tính cả mã hoá | Chi phí khi triển khai |

Ví dụ MRR@3: ba nhật ký có bước đúng ở hạng 1, 3 và 5 cho MRR@3 = (1 + 1/3 + 0)/3 = 0,444.

### Bảng 2: Accuracy (slide 26)

| Phương pháp | Alg (%) | HC (%) |
|---|---|---|
| Chọn ngẫu nhiên | 15,08 | 4,60 |
| GPT-4o tốt nhất | 20,11 (Step-by-Step, G) | 7,47 (Step-by-Step) |
| BiGRU | 23,28 | 12,64 |
| TCN | 24,34 | 10,35 |
| Transformer | 24,87 | 9,19 |
| **StepFinder** | **29,63 ± 1,50** | **22,99 ± 2,15** |

- 29,63 − 24,87 = 4,76 và 22,99 − 12,64 = 10,35. Phép trừ trên slide đúng.
- HC khó hơn nhiều: nhật ký dài, nên số ứng viên nhiều. Chọn ngẫu nhiên chỉ đạt 4,6%.
- Số lẻ như 22,99% × 58 = 13,33 cho thấy kết quả là **trung bình 3 lần chạy**. Paper không ghi số seed.

### Bảng 3 và Bảng 4: khi kiểm tra 3 bước (slide 27)

| Phương pháp | Alg Acc@3 | HC Acc@3 |
|---|---|---|
| Đọc toàn bộ (All-at-Once) | 28,57 | 18,97 |
| BiGRU | 54,76 | 17,24 |
| TCN | 52,38 | 18,97 |
| Transformer | 56,35 | 22,41 |
| **StepFinder** | **60,31** | **30,46** |

- Bảng 3 dùng cấu hình **"cân bằng nhất trên mọi metric"**, nên Acc@1 ở đây là 28,84 chứ không phải 29,63.
- **Bảng 4:** nếu chọn checkpoint tối ưu riêng cho Acc@3 thì đạt **64,81% (Alg)** và **35,06% (HC)**. Bảng này cho thấy chọn checkpoint theo metric nào thì metric đó cao nhất. Điều này chỉ làm được khi mỗi epoch đều được đánh giá trên test (phase 5).

### Bảng 5: Ablation (slide 28)

| Phiên bản | Alg | HC |
|---|---|---|
| Đầy đủ | 29,63 | 22,99 |
| Bỏ TFE (khối thời gian) | 25,13 | **12,64** |
| Bỏ ASI | 27,51 | 18,97 |
| Bỏ AI (bias + cổng tác tử) | 28,04 | 19,54 |
| Bỏ MsDiff | 29,37 | 19,54 |
| Bỏ PB (vị trí) | 26,98 | 20,11 |
| Bỏ TCLoss | 25,13 | 16,67 |
| Đổi encoder → LSTM / BiGRU / Transformer | 25,93 / 26,19 / 26,45 | 9,20 / 17,82 / 16,67 |

Đọc bảng:
- TFE quan trọng nhất trên HC: bỏ nó làm giảm 10,35 điểm.
- MsDiff gần như không giúp trên Alg: chỉ giảm 0,26 điểm, nhỏ hơn nhiều so với std 1,50.
- LSTM **một chiều** rất kém trên HC (9,20), cho thấy ngữ cảnh **hai chiều** là then chốt.
- **Cảnh giác:** nhiều mức chênh (0,3–2,6 điểm) nhỏ hơn hoặc ngang std. Với 3 seed thì không đủ để kết luận chắc.

### Bảng 6: Thời gian mỗi nhật ký (slide 29)

| Phương pháp | Alg (s) | HC (s) |
|---|---|---|
| Đọc toàn bộ | 2,92 | 3,92 |
| Đọc từng bước | 26,18 | 35,49 |
| Tìm nhị phân | 5,41 | 6,92 |
| **StepFinder** | **0,61** | **3,56** |

- So với đọc toàn bộ: 1 − 0,61/2,92 = 79% và 1 − 3,56/3,92 = 9%. Phép tính trên slide đúng.
- Trên HC chỉ nhanh hơn 9%, vì thời gian chủ yếu nằm ở **mã hoá** nhật ký dài (khoảng 19 nghìn token mỗi nhật ký). StepFinder không sinh token đầu ra nào.
- Các số của LLM là số trên slide, lấy từ Bảng 6 paper. Repo chỉ đo lại phần StepFinder: trên T4 được 1,53 s (Alg) và 9,59 s (HC), chậm hơn khoảng 2,5 lần vì GPU yếu hơn RTX 3080 Ti.

### Bảng 7: So sánh với công trình cùng thời (slide 30)

AgenTracer đạt 37,30 / 20,68, CDC-MAS đạt 36,20 / 18,20, so với StepFinder 29,63 / 22,99. **Tác giả trích số từ paper khác** nên không cùng điều kiện chạy. StepFinder chỉ dẫn đầu trên HC. **[chưa đối chiếu]** các con số này với PDF gốc của từng công trình.

## Câu hỏi thầy có thể hỏi

<details><summary><b>Q1. Vì sao HC khó hơn Alg nhiều như vậy?</b></summary>

Có ba lý do:
- Nhật ký HC dài hơn nhiều (trung bình 52 bước, tối đa 130, so với tối đa 10 của Alg), nên có nhiều ứng viên hơn.
- Magentic-One có các tác tử như WebSurfer sinh ra nội dung dài và nhiều nhiễu.
- Dữ liệu train HC khác phân phối test: nhật ký train trung bình 21 bước, test trung bình 52 bước.
</details>

<details><summary><b>Q2. Vì sao dùng Acc@3 và MRR@3 chứ không chỉ Accuracy?</b></summary>

Trong thực tế, người vận hành sẵn sàng kiểm tra vài bước. Acc@3 đo khả năng "nằm trong top 3". MRR@3 còn thưởng nhiều hơn nếu đúng ở hạng cao. Hai metric này phản ánh giá trị của một **công cụ xếp hạng**, không chỉ một bộ phân loại.
</details>

<details><summary><b>Q3. Random 15,08% trên Alg tính thế nào?</b></summary>

Kỳ vọng của việc chọn đều ngẫu nhiên là trung bình của 1/T trên các nhật ký. Repo tính ra **12,00%**, thấp hơn 15,08 của paper. Paper không nói cách tính (có thể lấy mẫu vài lần với std 1,71), nên chênh lệch này chưa giải thích được.
</details>

<details><summary><b>Q4. Train do LLM sinh thì nhãn có tin được không?</b></summary>

Đây là một hạn chế. Nhãn do LLM tự gán khi sinh dữ liệu, nên có thể sai. Phân phối cũng khác test: train dài hơn và lỗi nằm muộn hơn. Bù lại, test là nhãn người gán của Who&When, nên đánh giá vẫn đáng tin, chỉ là mô hình học từ nhãn nhiễu.
</details>

<details><summary><b>Q5. StepFinder có thật sự rẻ hơn LLM không?</b></summary>

Về suy luận thì có: không có token đầu ra, và chỉ cần một mô hình 0,6B tham số để mã hoá. Nhưng chi phí **tạo dữ liệu train** bằng LLM (khoảng 4.168 nhật ký) không được tính vào Bảng 6. Ngoài ra, mỗi hệ tác tử mới có thể cần dữ liệu và huấn luyện lại.
</details>

<details><summary><b>Q6. Chênh 0,26 điểm (bỏ MsDiff trên Alg) có ý nghĩa không?</b></summary>

Không. Trên 126 nhật ký test, 1 nhật ký = 0,79 điểm, nên 0,26 điểm chưa bằng một nhật ký, và nhỏ hơn nhiều so với std 1,50. Muốn kết luận cần nhiều seed và kiểm định thống kê.
</details>
