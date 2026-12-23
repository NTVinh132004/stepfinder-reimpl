# Tài liệu ôn tập: thuyết trình StepFinder (KDD 2026)

Tài liệu này giúp nhóm hiểu chắc mọi kiến thức trên bộ slide `StepFinder_UIT` (41 slide) và trả lời được câu hỏi của thầy. Mỗi thư mục ứng với một phần của slide. Mỗi file có ba lớp:

1. **Nắm ý chính:** đọc trong 2–3 phút trước khi thuyết trình.
2. **Hiểu sâu:** công thức, lý do thiết kế, số liệu gốc.
3. **Câu hỏi thầy có thể hỏi:** kèm câu trả lời gợi ý. Nên tự trả lời trước rồi mới mở phần đáp án.

## Bản đồ slide → thư mục

| Slide | Nội dung slide | Thư mục |
|---|---|---|
| 1–4 | Giới thiệu bài toán, ví dụ doanh thu, mục tiêu và câu hỏi nghiên cứu | [`01-bai-toan/`](01-bai-toan/) |
| 5–6 | Tổng quan: các cách hỏi LLM, mô hình chuỗi, vị trí của StepFinder | [`02-tong-quan/`](02-tong-quan/) |
| 7–22 | Phương pháp: mã hoá, BiLSTM, chú ý theo tác tử, chấm điểm, loss, ví dụ số | [`03-phuong-phap/`](03-phuong-phap/) |
| 23–30 | Thực nghiệm: Who&When, dữ liệu train, metric, Bảng 2–7 | [`04-thuc-nghiem/`](04-thuc-nghiem/) |
| 31–38 | Đối chiếu dữ liệu, hạn chế, kết quả chạy lại của nhóm | [`05-tai-lap-va-doi-chieu/`](05-tai-lap-va-doi-chieu/) |
| 39–41 | Kết luận, tài liệu tham khảo, ngân hàng câu hỏi tổng hợp | [`06-ket-luan-va-hoi-dap/`](06-ket-luan-va-hoi-dap/) |

Tài liệu theo vai trò: [`vai-tro-phuong-phap/`](vai-tro-phuong-phap/) dành cho người phụ trách rà soát phương pháp, kiến trúc và đối chiếu paper với code.

Bảng từ khoá và viết tắt trên slide: [`tu-khoa-viet-tat.md`](tu-khoa-viet-tat.md).

## Cách ôn hiệu quả

- **Bản web:** https://claude.ai/artifact/H5CUQWgTethaUMC5Aq9nkF (nguồn: `trang-on-tap.html`), có ví dụ 6 bước chỉnh được và 44 thẻ hỏi đáp lọc theo phần và mức độ.
- **Lần 1:** đọc phần "Nắm ý chính" của cả 6 thư mục để thấy mạch câu chuyện.
- **Lần 2:** mỗi người phụ trách phần mình trình bày, đọc kỹ "Hiểu sâu". Chạy `python on-tap/03-phuong-phap/kiem_tra_vi_du.py` để tự thấy từng con số của ví dụ 6 bước được tính ra thế nào.
- **Lần 3:** dùng [`06-ket-luan-va-hoi-dap/ngan-hang-cau-hoi.md`](06-ket-luan-va-hoi-dap/ngan-hang-cau-hoi.md) để hỏi chéo nhau. Che đáp án, tự nói thành lời, rồi mới mở ra.

## Nguồn

- Paper: Zhu và cộng sự, *StepFinder*, KDD 2026, arXiv:2606.03467.
- Code gốc: github.com/taiyu-zhu/StepFinder @ `48d71c7` (MIT).
- Kết quả chạy lại: các file trong `experiments/tables/` và báo cáo `reports/bao-cao.md` của repo này.

Mọi con số ở đây đều lấy từ paper hoặc từ log chạy trong repo, và đều ghi rõ nguồn. Số nào chỉ có trên slide mà chưa đối chiếu được với nguồn thì được đánh dấu **[chưa đối chiếu]**.
