# Phase 6: Kết luận (slide 39–41)

## Nắm ý chính: kết luận trong 30 giây

> StepFinder dùng một mô hình embedding đóng băng để mã hoá từng bước, rồi dùng một mạng nhỏ (BiLSTM + attention có xét tác tử) chấm điểm. Điểm cuối cộng thêm mức biến động và ưu tiên bước sớm. Theo paper, mô hình đạt 29,63% (Alg) và 22,99% (HC), cao hơn GPT-4o và các mô hình chuỗi, và nhanh hơn cách đọc toàn bộ bằng LLM (giảm 79% thời gian trên Alg). Khi chạy lại, nhóm tái lập được con số này nếu làm đúng như code gốc. Tuy nhiên, code gốc chọn checkpoint trên tập test. Dưới protocol sạch, kết quả thấp hơn và ngang các baseline.

## Ba ý trên slide Kết luận và cách nói chính xác hơn

| Slide ghi | Nên bổ sung khi thầy hỏi |
|---|---|
| **Phương pháp:** BiLSTM học diễn biến, attention liên hệ các bước và xét tác tử | Ablation cho thấy BiLSTM (TFE) là thành phần đóng góp rõ nhất. Phần tác tử đóng góp ít (paper: −1,6 điểm trên Alg) |
| **Độ chính xác:** 29,63% (Alg), 22,99% (HC) | Đây là con số khi **chọn checkpoint trên test**. Protocol sạch cho khoảng 22–25% (Alg) và khoảng 11% (HC) |
| **Hiệu quả:** giảm 79% thời gian trên Alg, 9% trên HC | Chưa tính chi phí sinh dữ liệu train bằng LLM. Trên HC, thời gian chủ yếu là mã hoá nhật ký dài |

## Bài học rút ra (nếu thầy hỏi "nhóm học được gì?")

1. **Đọc vòng train/eval của code trước khi tin bảng số.** Cách chọn checkpoint làm thay đổi cách hiểu cả bảng kết quả.
2. **Tái lập được con số chưa có nghĩa là xác nhận được kết luận.** Nên báo song song hai protocol.
3. **Kiểm tra dữ liệu, kể cả khi paper đã khẳng định.** Ví dụ ở đây là câu hỏi trùng sau khi chuẩn hoá.
4. **Baseline đơn giản đặt con số vào bối cảnh.** "Luôn đoán bước thứ 2" đã cho 27% trên Alg test, nhưng muốn biết điều đó thì phải nhìn test, nên đây không phải một baseline hợp lệ. Dù vậy nó cho thấy dữ liệu test rất lệch về đầu.
5. **Với test nhỏ (58 nhật ký), cần nhiều seed và kiểm định thống kê.** Không kết luận từ chênh lệch nhỏ hơn std.

## Tài liệu tham khảo (slide 40)

- Zhu và cộng sự, *StepFinder*, KDD 2026, arXiv:2606.03467.
- Zhang và cộng sự, *Which Agent Causes Task Failures and When?*, ICML 2025, arXiv:2505.00212. Đây là bài giới thiệu benchmark Who&When và ba baseline LLM.
- Code: github.com/taiyu-zhu/StepFinder và github.com/ag2ai/Agents_Failure_Attribution.

Ngân hàng câu hỏi tổng hợp: [`ngan-hang-cau-hoi.md`](ngan-hang-cau-hoi.md).
