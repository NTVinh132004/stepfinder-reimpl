# Từ khoá và viết tắt trên slide

Mỗi mục gồm: **viết đầy đủ**, **nghĩa trong đề tài này**, và nơi nó xuất hiện trên slide. Mục nào có dấu ★ là chỗ thầy dễ hỏi sâu.

## 1. Bài toán và bối cảnh

| Từ khoá | Viết đầy đủ | Nghĩa trong đề tài | Slide |
|---|---|---|---|
| **MAS** | Multi-Agent System, hệ đa tác tử | Nhiều tác tử LLM, mỗi tác tử một vai, phối hợp giải một nhiệm vụ. Đầu ra bước này là đầu vào bước sau | 1–2 |
| **Tác tử (agent)** | — | Một thành phần dùng LLM có vai trò riêng: lập kế hoạch, truy vấn, phân tích, viết báo cáo | 2–3 |
| **LLM** | Large Language Model, mô hình ngôn ngữ lớn | Ví dụ GPT-4o. Vừa là "bộ não" của tác tử, vừa là baseline để tìm lỗi | 5–6 |
| **Failure attribution** ★ | Quy kết thất bại | Cho một phiên đã thất bại, tìm **tác tử** và **bước** gây lỗi. StepFinder chỉ làm mức **bước** | 1–4 |
| **Decisive error** ★ | Lỗi quyết định | Bước **sớm nhất** mà nếu chỉ sửa nó thì nhiệm vụ thành công (định nghĩa phản thực tế của Who&When) | 4 |
| **Nhật ký (log, trajectory)** | — | Chuỗi T bước của một phiên chạy; mỗi bước gồm (tên tác tử, nội dung) | khắp nơi |
| **T, t** | — | T là số bước của nhật ký; t là số thứ tự của bước (đếm từ 1 trong công thức) | 4, 19 |
| **SQL** | Structured Query Language | Ngôn ngữ truy vấn cơ sở dữ liệu. Trong ví dụ, tác tử SQL lấy nhầm quý | 3 |
| **Cascading failure** | Lỗi lan truyền | Lỗi ở một bước làm hỏng các bước phía sau | 3 |

## 2. Dữ liệu và benchmark

| Từ khoá | Viết đầy đủ | Nghĩa | Slide |
|---|---|---|---|
| **Who&When** ★ | — | Benchmark failure attribution (Zhang và cộng sự, ICML 2025): 184 nhật ký thất bại có nhãn tác tử và bước lỗi | 23 |
| **Alg / AG** | Algorithm-Generated | Tập con 126 nhật ký; hệ tác tử do **CaptainAgent** tự sinh; nhật ký ngắn (tối đa 10 bước) | 23 |
| **HC** | Hand-Crafted | Tập con 58 nhật ký; hệ tác tử do người thiết kế (**Magentic-One**); nhật ký dài (tối đa 130 bước) | 23 |
| **CaptainAgent** | — | Hệ của AG2/AutoGen, **tự lập đội chuyên gia riêng** cho từng câu hỏi (Excel_Expert, Verification_Expert…) | 23 |
| **Magentic-One** | — | Hệ đa tác tử của Microsoft, đội cố định: Orchestrator, WebSurfer, FileSurfer, Coder/Assistant, ComputerTerminal | 23 |
| **GAIA** | General AI Assistants benchmark | Bộ câu hỏi đòi hỏi tra cứu và suy luận nhiều bước; nguồn câu hỏi của Who&When | 23 |
| **AssistantBench** | — | Bộ nhiệm vụ trên web thực tế; nguồn câu hỏi thứ hai của Who&When | 23 |
| **Dữ liệu train do LLM sinh** ★ | — | 92 × 17 = 1.564 (Alg), 186 × 14 = 2.604 (HC) nhật ký mới cho cùng câu hỏi, LLM tự gán nhãn | 24 |
| **Test không trùng (test_disjoint)** | — | Phần test sau khi bỏ các câu hỏi trùng với train (Alg còn 111/126) | 31, 36 |

## 3. Các cách tiếp cận so sánh

| Từ khoá | Nghĩa | Slide |
|---|---|---|
| **All-at-Once** (đọc toàn bộ) | Đưa cả nhật ký vào một prompt, hỏi LLM bước nào lỗi | 5 |
| **Step-by-Step** (đọc từng bước) | Hỏi LLM lần lượt từng bước, dừng ở bước đầu bị cho là lỗi | 5 |
| **Binary Search** (tìm nhị phân) | Hỏi lỗi ở nửa đầu hay nửa sau, rồi chia tiếp | 5 |
| **(G)** | Biến thể cho LLM xem **đáp án đúng** (ground truth) của câu hỏi | 26 |
| **GPT-4o** | LLM của OpenAI, dùng cho các baseline trên | 6, 26 |
| **Prompt / lời nhắc** | Câu lệnh văn bản đưa cho LLM | 6 |
| **Baseline** | Phương pháp đối chứng để so sánh | 26 |
| **AgenTracer, CDC-MAS** | Hai phương pháp failure attribution cùng thời; số liệu trích từ paper của họ, không chạy cùng điều kiện | 30 |

## 4. Kiến trúc mô hình

| Từ khoá | Viết đầy đủ | Nghĩa trong StepFinder | Slide |
|---|---|---|---|
| **Embedding** | Vector biểu diễn | Biến một đoạn văn bản thành vector số mang nghĩa | 9 |
| **Qwen3-Embedding-0.6B** ★ | — | Mô hình embedding của Alibaba, **0,6B = khoảng 600 triệu tham số**, 28 tầng, **đóng băng** (không train) | 8–9 |
| **c_t / content embedding** | — | Vector nội dung của bước t, lấy **128 chiều** đầu | 9 |
| **r_t / agent embedding** | — | Vector **tên tác tử** của bước t, lấy **32 chiều** đầu | 9 |
| **Last-token pooling** | — | Lấy trạng thái của token cuối làm vector đại diện cả câu | 9 |
| **MRL / Matryoshka** | Matryoshka Representation Learning | Cách huấn luyện giúp các chiều đầu đã đủ nghĩa, nên cắt 128 / 32 chiều được | 9 |
| **TFE** ★ | Temporal Feature Extraction | Khối trích đặc trưng theo thời gian: LayerNorm → BiLSTM → LayerNorm | 8, 10–12 |
| **RNN** | Recurrent Neural Network | Mạng hồi quy, đọc chuỗi từng bước, mang trạng thái ẩn sang bước sau | 10 |
| **LSTM** ★ | Long Short-Term Memory | RNN có ô nhớ và 3 cổng (quên, vào, ra), tránh mất gradient | 10 |
| **BiLSTM** ★ | Bidirectional LSTM | Hai LSTM đọc xuôi và ngược, ghép lại: 64 + 64 = **128 chiều** | 11–12 |
| **GRU / BiGRU** | Gated Recurrent Unit | Giống LSTM nhưng 2 cổng, gọn hơn; dùng làm baseline | 6, 26 |
| **TCN** | Temporal Convolutional Network | Tích chập 1 chiều theo thời gian, causal, có dilation; baseline | 6, 26 |
| **Transformer** | — | Kiến trúc dựa hoàn toàn vào attention; baseline | 6, 26 |
| **h_t, H_out, H_final** | — | h_t: vector của bước t; H_out: đầu ra TFE; H_final: đầu ra ASI (cả hai đều T × 128) | 12–16 |
| **ASI** ★ | Agent-Aware Step Interaction | Khối liên hệ giữa các bước có xét tác tử: attention + bias α·cos + cổng tác tử | 13–15 |
| **Attention / chú ý** | — | Mỗi bước tính trọng số "nên nhìn bước nào" rồi lấy trung bình có trọng số | 13–14 |
| **Q, K, V** | Query, Key, Value | Ba phép chiếu của h; điểm tương tác E = QKᵀ/√d_k | 14 |
| **Multi-head** | Nhiều đầu chú ý | StepFinder dùng **2 đầu × 32 chiều** | 14 |
| **Cosine (cos)** | Độ tương đồng cosine | Từ −1 đến 1; cùng tác tử thì cos = 1 | 15 |
| **AI** (trong ablation) | Agent Information | Phần thông tin tác tử: bias α·cos + cổng. **Không phải** "trí tuệ nhân tạo" | 28 |
| **Gating / cổng** | — | g = σ(W·r̄), nhân H với (1 + α·g) | 15 |
| **LayerNorm** | Layer Normalization | Chuẩn hoá mỗi vector về trung bình 0, phương sai 1 | 10 |
| **Residual** | Kết nối tắt | Cộng đầu vào vào đầu ra (x + f(x)) | 13 |
| **MLP** | Multi-Layer Perceptron | Mạng nơ-ron vài tầng; ở đây 128 → 64 → 1, cho **điểm nghi ngờ** | 16 |
| **GELU** | Gaussian Error Linear Unit | Hàm kích hoạt mượt, gần giống ReLU | 16 |
| **Logit** | — | Điểm thô trước softmax, không giới hạn, có thể âm | 16, 20 |
| **MsDiff** ★ | Multi-scale Differencing | Sai phân đa thang: đo bước nào làm trạng thái "rẽ hướng" (bậc một và bậc hai) | 17–18 |
| **Δ (delta)** | Điểm biến động | Sai phân đã chuẩn hoá theo nhật ký, trung bình khoảng 1 | 18 |
| **PB** ★ | Position Bias | Ưu tiên vị trí: b(t) = −(t−1)/(T−1), ưu tiên bước sớm | 19 |

## 5. Huấn luyện

| Từ khoá | Viết đầy đủ | Nghĩa | Slide |
|---|---|---|---|
| **Softmax** | — | Biến T điểm thành T xác suất có tổng 100% | 21 |
| **CE** | Cross-Entropy | Loss chính: −ln(xác suất gán cho bước đúng). Ví dụ −ln 0,581 = 0,54 | 21 |
| **TCLoss / L_temporal** ★ | Temporal Consistency Loss | Loss phụ: đoán trạng thái bước kế tiếp; đo bằng sai số bình phương | 21 |
| **MSE** | Mean Squared Error | Sai số bình phương trung bình; dạng của L_temporal | 21 |
| **α, β, γ, λ** ★ | — | α: độ mạnh của thông tin tác tử; β: trọng số biến động Δ; γ: trọng số vị trí; λ: trọng số loss phụ. Alg: 0,1 / 0,9 / 0,4 / 0,9; HC: 0,3 / 0,1 / 0,75 / 0,02 | 15–21 |
| **lr** | learning rate, tốc độ học | Alg 1e-3, HC 1e-5 | 25 |
| **AdamW** | Adam với weight decay tách riêng | Thuật toán tối ưu dùng để train | 25 |
| **Batch** | Lô | Số nhật ký mỗi lần cập nhật: 16 | 25 |
| **Epoch** | Vòng huấn luyện | Một lượt đi hết dữ liệu train; tối đa 50 | 25 |
| **Early stopping** | Dừng sớm | Dừng khi 10 epoch liên tiếp không cải thiện | 25 |
| **Checkpoint** ★ | — | Bản lưu trọng số tại một epoch. Code gốc **chọn checkpoint theo test accuracy** | 33 |
| **Grid search** | Tìm lưới | Thử nhiều tổ hợp hyperparameter để chọn | — |
| **Hyperparameter** | Siêu tham số | Thông số đặt tay (α, β, γ, λ, lr…), không học bằng gradient | 25 |

## 6. Độ đo

| Từ khoá | Viết đầy đủ | Nghĩa | Slide |
|---|---|---|---|
| **Acc / Acc@1** ★ | Accuracy | Tỉ lệ nhật ký có **bước đứng đầu trùng nhãn** | 25–26 |
| **Acc@K** (Acc@2, Acc@3) | Accuracy at K | Tỉ lệ nhật ký có **bước lỗi trong K bước điểm cao nhất** | 27 |
| **MRR@3** | Mean Reciprocal Rank at 3 | Trung bình của 1/hạng nếu hạng ≤ 3, ngược lại 0: hạng 1 được 1, hạng 2 được 0,5, hạng 3 được 0,33 | 25 |
| **Tolerance ±δ** | Chính xác có dung sai | Bước dự đoán lệch nhãn **không quá δ bước** (δ = 1…5) | 25 |
| **Thời gian suy luận** | Inference time | Thời gian xử lý một nhật ký, **tính cả mã hoá** | 29 |
| **Token** | — | Đơn vị văn bản mà LLM xử lý; StepFinder có **0 token đầu ra** | 29 |
| **Mean ± std** | Trung bình ± độ lệch chuẩn | Báo kết quả qua nhiều lần chạy (seed) | 26 |

## 7. Thực nghiệm và tái lập

| Từ khoá | Viết đầy đủ | Nghĩa | Slide |
|---|---|---|---|
| **Ablation** ★ | Thí nghiệm loại bỏ | Bỏ từng thành phần để đo đóng góp của nó ("w/o X" = without X, bỏ X) | 28, 35 |
| **w/o** | without | "Không có", ví dụ w/o TFE là bỏ BiLSTM | 28 |
| **Seed** | Hạt giống ngẫu nhiên | Số khởi tạo ngẫu nhiên; chạy nhiều seed để đo dao động | 33–37 |
| **Môi trường A, B** | — | Hai môi trường chạy lại của nhóm (khác phần cứng, độ chính xác số). B = 28,41% trên Alg trùng với lần chạy code gốc trên Kaggle | 33–34 |
| **fp16 / fp32** | Số thực 16 bit / 32 bit | Độ chính xác số khi tính. Paper mã hoá ở fp16 trên GPU | 33 |
| **GPU** | Graphics Processing Unit | Bộ xử lý đồ hoạ dùng để tăng tốc. Paper: RTX 3080 Ti; nhóm: Tesla T4 (Kaggle) | 29 |
| **Kaggle** | — | Nền tảng cung cấp GPU miễn phí theo quota; nhóm dùng để chạy lại | 33 |
| **Data leakage / rò rỉ** ★ | — | Thông tin của test lọt vào train hoặc vào việc chọn mô hình (câu hỏi trùng; chọn checkpoint trên test) | 31, 36 |
| **Paper protocol / clean protocol** ★ | — | Paper protocol: chọn checkpoint trên test như code gốc. Clean protocol: chọn trên validation | — |
| **Validation** | Tập kiểm định | Phần tách từ train để chọn epoch, hyperparameter; không dùng test | — |
| **Deviation (M1–M9)** | Điểm lệch | Chỗ code gốc hoặc bản tái lập khác paper (ví dụ M2: position bias theo batch) | — |

## 8. Hội nghị và nguồn

| Từ khoá | Viết đầy đủ | Nghĩa |
|---|---|---|
| **KDD** | ACM SIGKDD Conference on Knowledge Discovery and Data Mining | Hội nghị khai phá dữ liệu hàng đầu; StepFinder đăng ở KDD 2026, Research Track |
| **ICML** | International Conference on Machine Learning | Hội nghị học máy hàng đầu; Who&When đăng ở ICML 2025 |
| **arXiv** | — | Kho bản thảo công khai; StepFinder là arXiv:2606.03467 |
| **MIT License** | — | Giấy phép mã nguồn mở cho phép dùng lại; code StepFinder và Who&When đều theo MIT |

## Ba nhóm viết tắt dễ nhầm nhất

1. **AI trong bảng ablation = Agent Information**, không phải trí tuệ nhân tạo.
2. **TFE, ASI, MsDiff, PB, TCLoss** là tên **5 thành phần** của StepFinder, theo đúng thứ tự trong pipeline: đặc trưng thời gian → liên hệ có tác tử → biến động → vị trí → loss phụ.
3. **Acc@1 và Accuracy** là cùng một thứ. Nhưng **Acc@1 ở Bảng 3 (28,84)** khác **Accuracy ở Bảng 2 (29,63)** vì Bảng 3 dùng checkpoint khác.
