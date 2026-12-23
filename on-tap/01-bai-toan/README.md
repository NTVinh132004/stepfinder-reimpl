# Phase 1: Bài toán (slide 1–4)

## Nắm ý chính

- **Hệ đa tác tử (multi-agent system, MAS):** nhiều tác tử LLM, mỗi tác tử một vai (lập kế hoạch, truy vấn, phân tích, viết báo cáo). Đầu ra của tác tử này là đầu vào của tác tử khác, nên **lỗi ở một bước lan sang các bước sau** (cascading failure).
- **Failure attribution:** cho một phiên chạy **đã thất bại**, tìm *tác tử nào* (agent-level) và *ở bước nào* (step-level) gây ra thất bại. **StepFinder chỉ làm step-level.**
- **Đầu vào:** nhật ký T bước, mỗi bước gồm (tên tác tử, nội dung hành động). **Đầu ra:** một điểm cho mỗi bước; bước có điểm cao nhất là dự đoán. Bài toán được coi là **chọn 1 trong T ứng viên**.
- Ba việc cần phân biệt (slide 2): *phát hiện* phiên lỗi → *xác định* bước gây lỗi → *khắc phục*. Paper chỉ làm việc **thứ hai**, và giả định đã biết phiên này thất bại.

## Hiểu sâu

### Định nghĩa "bước lỗi quyết định" (decisive error)

Định nghĩa lấy từ benchmark Who&When (Zhang và cộng sự, ICML 2025) và dùng lập luận **phản thực tế** (counterfactual): bước lỗi t\* là **bước sớm nhất** mà nếu chỉ sửa hành động tại bước đó (giữ nguyên mọi thứ trước nó) thì nhiệm vụ sẽ thành công (Eq. 2 trong paper).

Hệ quả của định nghĩa này:
- Có thể có nhiều bước "sai", nhưng nhãn chỉ là **một** bước, và là bước **sớm nhất** có tính quyết định.
- Vì thế mô hình có lý do để **ưu tiên bước sớm** (position bias, phase 3).

### Ví dụ doanh thu (slide 3): vì sao khó

| Bước | Tác tử | Nội dung | Có vẻ đúng không? |
|---|---|---|---|
| 1 | Lập kế hoạch | So sánh quý I/2024 với quý I/2025 | Đúng |
| 2 | SQL | Quý I/2024 = 100 tỷ | Đúng |
| **3** | **SQL** | **Lấy quý II/2025 = 150 tỷ** | **Sai quý: bước lỗi** |
| 4 | Phân tích | (150 − 100)/100 = 50% | Phép tính đúng, nhưng đầu vào sai |
| 5 | Phân tích | Nhận xét tăng mạnh | Hệ quả |
| 6 | Viết báo cáo | Ghi quý I/2025 = 150 tỷ, tăng 50% | Lỗi lộ ra rõ nhất ở đây |

Bài học từ ví dụ:
- **Nơi lỗi lộ ra rõ nhất (bước 6) không phải nơi lỗi bắt đầu (bước 3).** Đây là lý do một bộ phân loại chỉ nhìn từng bước riêng lẻ dễ chọn sai.
- **Bước 3 đứng riêng có thể trông hợp lệ**, vì "doanh thu quý II/2025 là 150 tỷ" là một sự thật. Phải đối chiếu với kế hoạch ở bước 1 mới thấy sai. Đây là lý do cần **ngữ cảnh hai chiều** (BiLSTM) và **liên hệ giữa các bước** (attention).
- Đáp án đúng: quý I/2025 = 120 tỷ, nên mức tăng đúng là 20%.

> Ví dụ doanh thu là **ví dụ minh hoạ do nhóm tự dựng**, không có trong paper. Nếu thầy hỏi, nói rõ điều này.

### Ba câu hỏi nghiên cứu (slide 4)

Đây là cách nhóm diễn giải mục tiêu của paper, không phải RQ paper ghi nguyên văn:

1. **Độ chính xác:** mô hình chuỗi có tìm đúng bước lỗi thường hơn cách hỏi LLM trực tiếp không? → Bảng 2, 3.
2. **Đóng góp từng thành phần:** thông tin thời gian và danh tính tác tử giúp đến đâu? → Bảng 5 (ablation).
3. **Chi phí:** chỉ mã hoá rồi chấm điểm thì tiết kiệm được bao nhiêu thời gian? → Bảng 6.

## Câu hỏi thầy có thể hỏi

<details><summary><b>Q1. Failure attribution khác gì phát hiện lỗi (error detection)?</b></summary>

Phát hiện lỗi trả lời câu hỏi *"phiên này có sai không?"*. Failure attribution trả lời *"sai ở đâu, do ai?"*. StepFinder giả định đã biết phiên thất bại, và chỉ đi tìm bước gây ra thất bại.
</details>

<details><summary><b>Q2. Tại sao nhãn là bước "sớm nhất", không phải bước sai rõ nhất?</b></summary>

Vì định nghĩa phản thực tế: sửa bước sớm nhất có tính quyết định là đủ để cứu cả phiên, còn các bước sai sau đó chỉ là hệ quả. Về mặt thực tế, người vận hành cũng cần biết **gốc** của lỗi để sửa đúng chỗ.
</details>

<details><summary><b>Q3. Tại sao lại coi đây là bài toán chọn 1 trong T, mà không phải phân loại nhị phân từng bước?</b></summary>

Mỗi nhật ký có đúng một nhãn, nên dùng softmax trên T bước và cross-entropy là tự nhiên: các bước cạnh tranh với nhau. Cách này còn cho ra thứ hạng, dùng được cho Acc@K và MRR. Nếu phân loại nhị phân từng bước, mô hình có thể cho nhiều bước cùng "lỗi" hoặc không bước nào, và dữ liệu sẽ mất cân bằng nặng (1 dương / T−1 âm).
</details>

<details><summary><b>Q4. StepFinder có tìm được tác tử gây lỗi không?</b></summary>

Không trực tiếp: paper chỉ làm step-level. Nhưng mỗi bước có tên tác tử, nên đoán đúng bước thì suy ra được tác tử. Ngược lại thì không đúng: đoán đúng tác tử chưa chắc đúng bước, vì một tác tử có thể chạy nhiều bước (như bước 2 và 3 trong ví dụ).
</details>

<details><summary><b>Q5. Giả định "đã biết phiên thất bại" có hợp lý không?</b></summary>

Hợp lý khi dùng để gỡ lỗi sau sự cố: người dùng đã báo sai, hoặc kết quả đã được so với đáp án. Đây cũng là giới hạn: StepFinder không tự phát hiện phiên lỗi, và mọi nhật ký trong Who&When đều là phiên thất bại.
</details>
