# Kế hoạch tái lập (chốt ngày 2026-12-06)

- **Subset:** Who&When **Algorithm-Generated** (train 1.564 trajectory từ repo StepFinder, test 126 trajectory từ repo Who&When).
- **Sản phẩm:**
  - (c) Bản reimplement tự viết từ paper, ở `src/`. Đây là sản phẩm chính.
  - (b) Kết quả chạy code chính thức (MIT) trên cùng bộ feature, dùng để đối chiếu.
  - (a) Số liệu paper, trích nguyên văn.
  - Ba nguồn số không bao giờ trộn lẫn trong cùng một cột.
- **Protocol đánh giá:**
  - *paper-protocol*: chọn checkpoint theo test accuracy, giống `main.py` gốc.
  - *clean-protocol*: tách validation từ train **theo câu hỏi**, chọn checkpoint trên validation, đánh giá test đúng một lần.
  - Mỗi protocol chạy 5 seed, báo mean ± std. Code đánh giá và split được cố định trước khi tune.
- **Hạ tầng:** encode Qwen3-Embedding-0.6B một lần trên Kaggle GPU, sau đó train/eval trên CPU (Python 3.12, torch 2.3.0).
- **Dữ liệu:** không commit vào repo; dùng script tải từ GitHub ở commit cố định.
