# Content embedding và agent embedding

Mỗi bước t trong nhật ký được biến thành **hai vector riêng**:

| | Content embedding c_t | Agent embedding r_t |
|---|---|---|
| Văn bản đem đi mã hoá | Trường `content` của bước: nội dung hành động hoặc tin nhắn | **Chỉ tên tác tử**: trường `name` (Alg) hoặc `role` (HC) |
| Ví dụ thật | "You are given: (1) a task and advises from your manager…" (bước đầu của nhật ký Alg 1.json) | `Computer_terminal`, `Verification_Expert` (Alg); `Orchestrator (thought)`, `WebSurfer` (HC) |
| Số chiều giữ lại | **128** (d_c) | **32** (d_r) |
| Ma trận cả nhật ký | C ∈ R^{T×128} | R ∈ R^{T×32} |
| Dùng ở đâu | Đầu vào của BiLSTM (TFE), từ đó đi qua mọi khối phía sau | Chỉ ở **ASI**: bias α·cos(r_i, r_j) và cổng tác tử |

Cả hai đều do **cùng một mô hình** Qwen3-Embedding-0.6B (revision `97b0c614`, đóng băng) tạo ra, nhưng **mã hoá riêng từng chuỗi**. Tên tác tử **không** được ghép vào nội dung trước khi mã hoá.

Code gốc: `feature_construction.py:124–154` (`process_log`).

```python
content = step.get("content", "")
agent   = (step.get("name") or step.get("role") or "").strip()
content_features.append(self._encode(content, 128))
agent_features.append(self._encode(agent, 32))
```

## 1. Một chuỗi văn bản thành một vector như thế nào

Các bước bên trong `Q3Emb.py` (`encode`, `_last_token_pool`):

1. **Tách token** chuỗi văn bản, cắt tối đa **8192 token** (`max_length`).
2. Cho qua Qwen3-Embedding-0.6B (28 tầng Transformer, **causal**: mỗi token chỉ nhìn các token trước nó), chạy fp16, không tính gradient.
3. **Last-token pooling:** lấy trạng thái ẩn **của token cuối cùng**, một vector 1024 chiều. Vì mô hình là causal, chỉ token cuối "đã đọc" toàn bộ chuỗi, nên nó đại diện được cho cả câu. Qwen3-Embedding được huấn luyện để dùng đúng cách này.
4. **Cắt lấy d chiều đầu** (`output[:, :dim]`): 128 chiều cho nội dung, 32 chiều cho tên.
5. **Không** chuẩn hoá L2, **không** thêm câu lệnh hướng dẫn (instruction prompt). Model card của Qwen3-Embedding khuyến nghị dùng instruction, và cho biết thường được lợi 1–5% trên các bài toán khác. Đây là một hướng cải tiến mà paper không thử.
6. Chuỗi rỗng cho ra vector 0. Trên tập test Alg có 2 bước có nội dung rỗng.

### Vì sao cắt được "d chiều đầu"? (Matryoshka)

Qwen3-Embedding được huấn luyện theo **Matryoshka Representation Learning (MRL)**. Khi huấn luyện, loss được tính cả trên các tiền tố 32, 64, 128… chiều, nên **các chiều đầu đã chứa phần thông tin quan trọng nhất**, giống búp bê Matryoshka lồng nhau. Mô hình hỗ trợ kích thước đầu ra tuỳ chọn từ 32 đến 1024 chiều.

Nhờ vậy:
- 128 chiều vẫn giữ được phần lớn nghĩa của nội dung, trong khi mạng phía sau nhỏ hơn 8 lần ở đầu vào và ít overfit hơn.
- 32 chiều (mức nhỏ nhất MRL hỗ trợ) là đủ cho **tên tác tử**: một chuỗi rất ngắn, và số tên phân biệt ít.

> Nếu thầy hỏi "cắt bừa 128 chiều có hợp lý không": cắt **tiền tố** chỉ hợp lý vì mô hình được huấn luyện theo MRL. Với một mô hình embedding thường thì phải dùng PCA hoặc chiếu tuyến tính.

## 2. Số liệu thật trên tập test

Script: `thong_ke_embedding.py` trong thư mục này.

| | Alg | HC |
|---|---|---|
| Số bước | 1.099 | 2.993 |
| Trường dùng làm tên tác tử | `name` (100%) | `role` (100%) |
| **Số tên tác tử phân biệt** | **191** (CaptainAgent tự sinh đội cho từng câu hỏi) | **11** (Magentic-One cố định) |
| Tên phổ biến nhất | `Computer_terminal` (303), `Verification_Expert` (125) | `Orchestrator (thought)` (1.563), `Orchestrator (-> WebSurfer)` (602), `WebSurfer` (568) |
| Độ dài nội dung (ký tự): trung vị / p90 / max | 786 / 2.800 / 46.339 | 478 / 3.262 / 88.054 |
| Độ dài vector (1024 chiều) / 32 chiều đầu | khoảng 83 / khoảng 21 | khoảng 82 / khoảng 22 |

Ghi chú:
- Nội dung dài nhất (88 nghìn ký tự) có thể vượt 8192 token và bị cắt.
- Ở HC, "tên" của Orchestrator còn mang **loại hành động** ("thought", "-> WebSurfer"), nên agent embedding ở HC mã hoá cả vai trò lẫn hướng giao tiếp.

## 3. Phát hiện khi rà soát: tên khác nhau vẫn có cosine rất cao

Cosine (trên 32 chiều) giữa các tên phổ biến của Alg:

| | Computer_terminal | Verification_Expert | Validation_Expert | DataVerification_Expert |
|---|---|---|---|---|
| Computer_terminal | 1 | 0,64 | 0,58 | 0,57 |
| Verification_Expert | 0,64 | 1 | **0,97** | **0,95** |
| Validation_Expert | 0,58 | **0,97** | 1 | 0,92 |

- Cosine trung bình giữa **hai tên khác nhau** là khoảng **0,72 (Alg)** và **0,63 (HC)**, chứ không gần 0. Embedding chưa chuẩn hoá có một thành phần chung lớn (hiện tượng "bất đẳng hướng", anisotropy).
- Hai tên gần nghĩa (`Verification_Expert` và `Validation_Expert`) có cos 0,97: mô hình **gần như coi là cùng một tác tử**. Đây vừa là ưu điểm (chia sẻ thông tin giữa các vai tương tự) vừa là rủi ro (nhập hai tác tử khác nhau làm một).

### Hệ quả: bias tác tử trong attention rất yếu

**Softmax không đổi khi cộng cùng một hằng số vào cả hàng**, nên chỉ *độ chênh* của α·cos giữa các bước trong một hàng mới có tác dụng.

Ví dụ nhật ký Alg `1.json` có 6 bước, các tác tử lần lượt là Excel_Expert, Computer_terminal, BusinessLogic_Expert, Computer_terminal, DataVerification_Expert, DataVerification_Expert:

| α | Chênh lớn nhất của α·cos trong một hàng | Tức là trọng số attention tăng tối đa khoảng |
|---|---|---|
| 0,1 (Alg) | khoảng 0,045 | e^0,045 ≈ **+4,6%** |
| 0,3 (HC) | khoảng 0,13 | e^0,13 ≈ **+14%** |

Với ví dụ trên slide (1,50 + 0,1 × 1 = 1,60):
- Bước khác tác tử cũng được cộng 0,1 × (khoảng 0,6) = 0,06.
- Vậy lợi thế thật của bước cùng tác tử chỉ khoảng **0,04**, không phải 0,1.

Điều này khớp với ablation:
- Paper: bỏ thông tin tác tử chỉ giảm 1,6 điểm trên Alg.
- Repo (5 seed): không thấy giảm.

**Câu nói tóm tắt khi trình bày:**

> Agent embedding được dùng tường minh trong attention, nhưng vì embedding tên chưa chuẩn hoá có cosine nền khoảng 0,6–0,7, nên bias α·cos chỉ tạo khác biệt rất nhỏ: tối đa khoảng 5% trọng số attention trên Alg.

## 4. Vì sao tách hai embedding thay vì ghép "tên: nội dung" thành một?

| Lý do | Giải thích |
|---|---|
| Dùng ở hai chỗ khác nhau | Nội dung đi qua BiLSTM để học diễn biến; tên chỉ dùng để so khớp "cùng tác tử hay không" trong attention và cho cổng |
| Tên ngắn, ít loại | 32 chiều là đủ; ghép vào nội dung dài thì tên bị "chìm" trong hàng nghìn token |
| Đo tương đồng tác tử được | cos(r_i, r_j) chỉ có nghĩa khi r là embedding **của riêng tên** |
| Tiết kiệm | Tên lặp lại nhiều (Alg chỉ 191 tên cho 1.099 bước), nên có thể cache. Bản viết lại cache tên trùng nhau |

Nhược điểm của cách tách:
- Nội dung không biết **ai** nói. BiLSTM không có thông tin tác tử; thông tin này chỉ vào ở ASI.
- Mô hình mất cơ hội học tương tác "tác tử X thường nói câu kiểu Y".

## 5. Cổng tác tử dùng agent embedding thế nào

- r̄ = **trung bình có mask** của các r_t trong nhật ký (32 chiều, chưa chuẩn hoá).
- g = σ(W_g·r̄ + b_g) ∈ (0,1)^128.
- H_final = H_attn ⊙ (1 + α·g), với hệ số mỗi chiều nằm trong khoảng (1, 1 + α).

Như vậy, với α = 0,1, mỗi chiều đặc trưng được nhân với một số **từ 1,0 đến 1,1**, giống nhau ở mọi bước. Cổng chỉ "chỉnh âm lượng" từng chiều theo thành phần đội tác tử, không giúp phân biệt bước nào lỗi.

## 6. Chỗ code gốc và bản viết lại khác nhau ở phần mã hoá

| Điểm | Code gốc | Bản viết lại | Ảnh hưởng |
|---|---|---|---|
| Lưu bao nhiêu chiều | Cắt ngay còn 128 / 32 rồi lưu | Lưu đủ 1024 chiều fp16, cắt lúc nạp | Không ảnh hưởng, nhưng thử d khác được mà không cần mã hoá lại |
| Đệm khi mã hoá | Tokenizer đệm trái, mỗi lần một chuỗi | Mỗi lần một chuỗi, không đệm | Như nhau |
| Tên trùng | Mã hoá lại mỗi lần | Cache theo tên | Nhanh hơn, kết quả như nhau |
| Kết quả | — | **Giống hệt**: chênh tối đa 0.0 trên 1.690 file (kiểm trên Kaggle T4) | — |

Paper chạy fp16 trên GPU. Bản CPU fp32 của repo so với fp16 có cosine ≥ 0,99999.

## 7. Câu hỏi thầy có thể hỏi

<details><summary><b>Agent embedding mã hoá cái gì? Có mã hoá vai trò hay năng lực của tác tử không?</b></summary>

Chỉ mã hoá **chuỗi tên** (`name` hoặc `role`). Không có mô tả vai trò hay system prompt của tác tử. Mọi hiểu biết về "vai trò" chỉ đến từ việc mô hình embedding hiểu nghĩa của tên, ví dụ "Verification_Expert" gần nghĩa với "Validation_Expert".
</details>

<details><summary><b>Vì sao last-token pooling mà không lấy trung bình các token?</b></summary>

Qwen3-Embedding là mô hình causal: chỉ token cuối "nhìn" được cả chuỗi. Mô hình cũng được huấn luyện để lấy token cuối làm embedding (model card ghi `pooling_mode_lasttoken: true`), nên dùng đúng cách nó được huấn luyện cho kết quả tốt nhất. Lấy trung bình sẽ trộn cả các token đầu, vốn chỉ thấy một phần câu.
</details>

<details><summary><b>Nội dung dài hơn 8192 token thì sao?</b></summary>

Bị cắt (`truncation=True`), nên phần cuối nội dung bị mất. Nội dung dài nhất là 46 nghìn ký tự (Alg) và 88 nghìn ký tự (HC), có thể vượt giới hạn. Với last-token pooling, vector khi đó đại diện cho 8192 token đầu.
</details>

<details><summary><b>Tại sao không chuẩn hoá L2 embedding nội dung?</b></summary>

Code gốc không làm, và bản viết lại giữ nguyên để khớp. TFE đã có LayerNorm ở đầu vào nên độ lớn vector không ảnh hưởng nhiều. Riêng cosine cho bias tác tử thì code có chuẩn hoá (`F.normalize`).
</details>

<details><summary><b>Hai bước của cùng một tác tử có cùng agent embedding không?</b></summary>

Có, giống hệt, vì cùng chuỗi tên và mô hình là tất định, nên cos = 1. Đó là lý do bước 2 và 3 (cùng tác tử SQL) trong ví dụ có cùng vector tác tử, còn vector nội dung thì khác nhau.
</details>

<details><summary><b>Đổi tên tác tử (ví dụ "SQL_Agent" thành "Agent_7") có làm đổi dự đoán không?</b></summary>

Có thể. Agent embedding phụ thuộc chuỗi tên, nên cos giữa các tác tử thay đổi, kéo theo bias và cổng thay đổi. Mô hình vì thế phụ thuộc cách đặt tên của từng hệ tác tử. Đây là một giới hạn về khả năng tổng quát.
</details>

<details><summary><b>Tại sao HC có 11 tên mà Alg có tới 191?</b></summary>

- HC dùng Magentic-One với đội cố định (Orchestrator, WebSurfer, FileSurfer, Assistant, ComputerTerminal). Riêng Orchestrator có nhiều "role" theo hành động.
- Alg dùng CaptainAgent, hệ này **tự sinh đội chuyên gia khác nhau cho từng câu hỏi** (Excel_Expert, BusinessLogic_Expert, …), nên có rất nhiều tên, phần lớn chỉ xuất hiện vài lần.
</details>
