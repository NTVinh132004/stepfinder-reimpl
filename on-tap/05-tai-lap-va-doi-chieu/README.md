# Phase 5: Đối chiếu dữ liệu, hạn chế và kết quả chạy lại (slide 31–38)

Đây là phần **thầy dễ hỏi sâu nhất**, vì là đóng góp riêng của nhóm. Cần nắm hai thứ:
1. Từng con số trên slide 5.x đến từ đâu.
2. Những phát hiện mạnh của repo tái lập, có thể dùng để trả lời khi thầy hỏi "kết quả có tin được không?".

## Nắm ý chính

- **Dữ liệu công khai không khớp hoàn toàn với mô tả của paper:**
  - Số câu hỏi phân biệt ít hơn số nhiệm vụ paper ghi (87 so với 92 ở Alg, 145 so với 186 ở HC).
  - Có câu hỏi test trùng với câu hỏi train sau khi chuẩn hoá.
- **Tái lập được con số của paper:** khoảng 28–29,5% trên Alg, và khoảng 21% trên HC khi làm theo code gốc.
- **Phát hiện quan trọng nhất của repo:** code gốc **chọn checkpoint trên tập test**. Nếu chọn trên validation tách theo nhiệm vụ, accuracy giảm còn **22–25% trên Alg** và **9–12% trên HC**, tức ngang các baseline.

## 5.0 Đối chiếu dữ liệu (slide 31)

| Đại lượng | Alg | HC | Nguồn |
|---|---|---|---|
| Nhiệm vụ train theo paper | 92 | 186 | Paper §5 |
| Câu hỏi train phân biệt trong kho | 87 | 145 | Đếm từ dữ liệu (`docs/paper-notes.md` §6) |
| Nhật ký test | 126 | 58 | Who&When |
| Câu hỏi test trùng train sau chuẩn hoá | **15** | **2** (khớp hoàn toàn) / **4** (cả gần khớp) | `experiments/splits/*_overlap.json` |

- **Cách chuẩn hoá:** bỏ dòng đường dẫn file đính kèm (`[Attachment File]: /Data2/...`), đưa về chữ thường và gộp khoảng trắng. Khi so chuỗi thô, các câu hỏi này không trùng vì chỉ khác nhau đường dẫn file.
- **HC có 2 hay 4 câu trùng?** Repo tìm thấy 4 file test HC (14, 45, 49, 51) có câu hỏi trùng **và cùng đáp án** với train. Hai file khớp hoàn toàn (tỉ lệ giống 1,0), hai file gần khớp (0,958 và 0,668). Slide ghi 2, tức chỉ đếm khớp hoàn toàn. **Nếu bị hỏi, giải thích được cả hai cách đếm.**
- Không có nhật ký nào bị **chép nguyên văn**. Train là bản LLM sinh lại cho cùng câu hỏi, giống nội dung khoảng 0,6–0,9. Nhưng có trường hợp bước lỗi trùng nhãn test, ví dụ 6/18 nhật ký train của nhiệm vụ test số 30.
- **Ảnh hưởng (repo đo trên Alg, 5 seed):** bỏ 15 file trùng ra khỏi test (còn 111 file, gọi là `test_disjoint`) chỉ làm accuracy đổi dưới 1 điểm. Rò rỉ có thật nhưng **không phải** nguyên nhân chính làm con số cao.

## 5.1 Hạn chế và hướng kiểm chứng (slide 32)

Ba phép thử nhóm đề xuất, và repo đã làm được đến đâu:

| Phép thử | Ý tưởng | Repo đã làm? |
|---|---|---|
| Câu hỏi trùng nhau | Tách tập theo mã câu hỏi rồi đo lại | Một phần: đo trên `test_disjoint` (bỏ file trùng khỏi test), chưa sinh lại dữ liệu train |
| Lỗi ở cuối chuỗi | So kết quả theo vị trí lỗi khi bật và tắt position bias | Có ablation `w/o PB` (5 seed). Tắt PB **không** làm giảm accuracy trên Alg |
| Quan hệ nhân quả | Sửa riêng bước 3 rồi chạy lại xem báo cáo có đúng không | Chưa làm. Cần chạy lại hệ tác tử thật, tức là kiểm tra định nghĩa phản thực tế |

## 5.2 Kết quả thực nghiệm trên slide (slide 33–38): nguồn của từng con số

> **Quan trọng:** đối chiếu với log trong repo cho thấy chỉ **một** con số trên slide 5.2 khớp trực tiếp. Các số còn lại có lẽ đến từ lần chạy riêng của nhóm (môi trường A/B). Trước buổi thuyết trình, **người phụ trách slide 5.2 phải biết rõ mỗi số lấy từ log nào, bao nhiêu seed, và protocol nào**, vì thầy rất dễ hỏi "con số này chạy bao nhiêu lần?".

| Câu trên slide | Khớp với repo? |
|---|---|
| "Môi trường B đạt 28,41% trên Alg" | **Khớp:** code gốc chạy trên Kaggle 2×T4, fp16, 5 seed, chọn checkpoint trên test (`experiments/runs/kaggle_gpu/official/`) |
| "B thấp hơn paper 1,22 điểm" | Đúng phép trừ: 29,63 − 28,41 |
| "B cao hơn paper 3,65 ở Acc@2, thấp hơn 0,21 ở Acc@3" | **Không khớp:** repo cho Acc@2 46,83 và Acc@3 63,65, tức +1,59 và +3,34 so với paper |
| "Bỏ TFE: −8,10 (Alg), −6,55 (HC)" | **Không khớp:** repo 5 seed trên Alg cho −4,4 điểm; seed 42 cho −6,35 (Alg) và −5,17 (HC) |
| "Bỏ TCLoss: +0,32 (Alg), −3,45 (HC)" | Hướng trên Alg khớp với repo (5 seed: +0,16). HC chưa đối chiếu được |
| "Lọc trùng: Alg 27,75→26,67, Acc@3 57,66→58,38" | **[chưa đối chiếu]**, không có trong repo |
| "HC: lỗi nửa cuối 38,33% so với nửa đầu 11,18%" | **[chưa đối chiếu]**, không có trong repo |

## Phát hiện của repo nên nắm để trả lời câu hỏi khó

### (1) Chọn checkpoint trên test (vấn đề lớn nhất)

Code gốc (`main.py`) đánh giá **trên tập test sau mỗi epoch**, giữ epoch có test accuracy cao nhất, và dừng sớm theo test accuracy. Paper không nhắc điều này. Đây là một dạng **rò rỉ test**: con số báo cáo là "giá trị tốt nhất trên test", nên lạc quan.

Repo chạy hai protocol:
- **Paper protocol:** giống code gốc.
- **Clean protocol:** tách train theo nhiệm vụ thành train và validation, chọn epoch trên validation, chỉ đánh giá test một lần.

| Accuracy (%) | Paper protocol | Clean protocol |
|---|---|---|
| Alg, code gốc (5 seed) | 29,37 ± 2,63 | 24,92 ± 3,25 |
| Alg, bản viết lại (5 seed) | 29,52 ± 2,34 | 22,86 ± 2,34 |
| HC, code gốc (6 seed) | 21,55 ± 4,19 | 11,21 ± 3,74 |

Nguồn: `experiments/tables/alg_main.md` và `experiments/tables/hc_m2.md`.

### (2) Baseline thực ra ngang StepFinder

Cài BiGRU, TCN và Transformer theo §5.4, train cùng điều kiện (seed 42):
- **Alg:** baseline đạt 28,6–30,2% dưới paper protocol và 20,6–26,2% dưới clean protocol. StepFinder đạt 29,37 / 21,43.
- **HC:** BiGRU đạt 22,41% dưới paper protocol, cao hơn bản viết lại của StepFinder (17,24).

Nguồn: `experiments/tables/s42_full.md`. Lưu ý chỉ có 1 seed.

### (3) Ablation không tái lập được phần lớn

Chạy 5 seed trên Alg:
- **Khớp paper:** bỏ TFE làm giảm khoảng 4,4 điểm; bỏ ASI giảm khoảng 2,5 điểm (chỉ dưới paper protocol).
- **Không khớp paper:** bỏ TCLoss, PB hoặc AI **không** làm giảm accuracy.

### (4) Deviation M2 giải thích khoảng chênh trên HC

- Paper (Eq. 9) tính position bias theo T của **từng nhật ký**. Code gốc tính theo **T_max của cả batch**.
- Trên HC (6 seed, paper protocol), cách của code cao hơn **+5,75 điểm** (t = 3,37, thắng 6/6 seed). Khi bản viết lại bật cách tính này, kết quả không phân biệt được với code gốc.
- Hệ quả: **con số 22,99% trên HC dựa vào hành vi này của code**. Làm đúng Eq. 9 chỉ đạt khoảng 15%.
- Cách của code cũng làm dự đoán của một nhật ký **phụ thuộc vào việc nó nằm cùng batch với nhật ký nào**.

### (5) Cảm nhận chung

Bản tái lập đạt chuẩn về phương pháp:
- Lõi mô hình khớp code gốc đến sai số 1e-5.
- Embedding giống hệt code gốc.

Con số của paper tái lập được, nhưng chỉ khi dùng đúng cách chọn checkpoint của code. **Các kết luận khoa học** ("vượt baseline", "mọi thành phần đều đóng góp") không đứng vững dưới protocol sạch.

## Câu hỏi thầy có thể hỏi

<details><summary><b>Q1. "Chọn checkpoint trên test" sai ở đâu? Ai cũng early stopping mà?</b></summary>

Early stopping phải dựa trên **validation**, tức dữ liệu mô hình chưa từng dùng để ra quyết định. Nếu dừng và chọn theo test, test đã bị dùng để tối ưu, nên không còn là ước lượng không thiên lệch của hiệu năng thật. Với 50 epoch và chỉ 126 nhật ký test, lấy max qua các epoch là chọn đúng epoch "may mắn". Repo đo được mức lạc quan này là khoảng 4,5–6,7 điểm trên Alg.
</details>

<details><summary><b>Q2. Clean protocol giảm điểm có phải chỉ vì ít dữ liệu train hơn không?</b></summary>

Một phần. Clean protocol bớt 15% dữ liệu train để làm validation. Ngoài ra validation lấy từ train nên có phân phối **giống train** (lỗi muộn), trong khi test lệch hẳn về đầu. Vì vậy mức giảm gồm cả tác động của việc lệch phân phối, không thuần tuý do "chọn trên test". Đây là hạn chế đã ghi trong báo cáo (`reports/bao-cao.md` §7).
</details>

<details><summary><b>Q3. Rò rỉ 15/126 câu hỏi có làm kết quả vô giá trị không?</b></summary>

Không. Bỏ 15 file đó, accuracy chỉ đổi dưới 1 điểm. Nhưng nó cho thấy câu "tách biệt hoàn toàn ở mức nhiệm vụ" của paper không chính xác, nên cần báo cáo.
</details>

<details><summary><b>Q4. Sao biết bản viết lại của nhóm đúng, chứ không phải nhóm cài sai?</b></summary>

Có ba bằng chứng:
- Unit test chép trọng số của model gốc sang bản viết lại, đầu ra trùng đến 1e-5 (`tests/test_model.py::test_matches_official_core`).
- Embedding sinh bởi script của repo giống hệt script gốc: chênh lệch tối đa 0.0 trên 1.690 file.
- Chạy code gốc trên cùng feature cho kết quả gần như trùng bản viết lại: 29,37 so với 29,52.
</details>

<details><summary><b>Q5. Kết quả có phụ thuộc GPU, fp16 hay fp32 không?</b></summary>

Rất ít. Feature fp16 (GPU) so với fp32 (CPU) có cosine ≥ 0,99999. Accuracy chênh trong khoảng 1 std (CPU 29,37 so với GPU 28,41 với code gốc).
</details>

<details><summary><b>Q6. Vì sao HC chỉ 58 nhật ký mà kết luận được?</b></summary>

Với 58 nhật ký, 1 nhật ký bằng 1,72 điểm, nên phải dùng nhiều seed và kiểm định cặp. Kết luận về M2 dùng 6 seed và t-test cặp (t = 3,37 > 2,571, ngưỡng α = 0,05 với 5 bậc tự do). Các kết luận HC chỉ dựa trên 1 seed thì nên coi là định tính.
</details>
