# ABSA Hackathon 2026: giải pháp hạng 1 bảng công khai

Phân tích cảm xúc theo khía cạnh cho đánh giá khách sạn tiếng Việt. Nhóm KPW2.11 (KPW2-NHOM11), học phần Khai phá dữ liệu web.

**ABSA-F1 công khai 0,9604, hạng 1** (220 mẫu). OOF lồng 5 fold trên train: 0,9324 (CI95 0,9276–0,9365).

![Bảng xếp hạng công khai](assets/bang_xep_hang.webp)

Ảnh chụp bảng điểm công khai sau khi hết hạn nộp. Điểm riêng tư (512 mẫu) không có trong ảnh này.

## Bài toán

- **Đầu vào:** một đánh giá khách sạn tiếng Việt.
- **Đầu ra:** 21 nhãn 0/1, gồm 7 khía cạnh × {nhắc, khen, chê}. Bảy khía cạnh: nhân viên, sạch sẽ, vị trí, phòng, giá trị, ăn uống, tiện nghi.
- **ABSA-F1:** trung bình F1 của 14 nhãn khen/chê. Nhãn nhắc không tính điểm.
- **Dữ liệu:** 4.688 mẫu train (lời chê được lấy dư), 732 mẫu test (220 công khai, 512 riêng tư).

Ví dụ: "Nhân viên rất nhiệt tình, phòng rộng nhưng cách âm kém. Bữa sáng bình thường." → nhân viên: khen; phòng: vừa khen vừa chê; ăn uống: chê.

## Luật cuộc thi

**Được phép**

- Dùng mọi công cụ, kể cả LLM, để làm sạch, chuẩn hoá, làm giàu dữ liệu **train** hoặc viết code. Dữ liệu thêm phải nộp kèm công cụ và prompt.
- Dùng mô hình mã nguồn mở cỡ 8B–9B tham số, với điều kiện nhóm tự fine-tune trên dữ liệu của bài.

**Vi phạm là bị loại ngay lập tức (cả nhóm)**

- Gọi API hay LLM để sinh nhãn cho tập test rồi nộp.
- Nộp file dự đoán không do mô hình nhóm tự huấn luyện tạo ra.
- Tìm lại đánh giá gốc trên Internet, dùng điểm sao, hoặc chép bài giữa các nhóm.

**Bài nộp không tái lập được cũng bị loại ngay lập tức**

- Sai định dạng, notebook không chạy được, hoặc kết quả chạy lại không khớp `submission.csv`.
- Pipeline phải chạy được từ `train.csv` đến `submission.csv`. Suy luận phải vừa phần cứng cỡ Colab miễn phí (T4 16 GB).

**Lưu ý thêm**

- ABSA-F1 riêng tư tối thiểu là 0,80.
- Xếp hạng: điểm cao hơn, rồi ít lần nộp hơn, rồi nộp sớm hơn.
- Không đưa dữ liệu của đề lên Internet, nên repo này không chứa dữ liệu.

## Giải pháp

```mermaid
flowchart TD
    A[train.csv<br/>4.688 đánh giá] --> C[Chuẩn hoá văn bản và nhãn]
    B[Dữ liệu thêm<br/>1.155 ô sửa nhãn<br/>7.518 câu viết lại<br/>3.780 câu đối chứng] --> C
    C --> G[Gemma-2-9B-it<br/>QLoRA · 0,9297]
    C --> Q[Qwen3.5-9B-Base<br/>QLoRA · 0,9238]
    C --> E[CafeBERT<br/>attention theo khía cạnh · 0,9155]
    G -. nhãn mềm 0,65 .-> P[CafeBERT-Pro · 0,9137]
    Q -. nhãn mềm 0,35 .-> P
    C --> P
    G --> H[Hiệu chỉnh xác suất]
    Q --> H
    E --> H
    P --> H
    T[test_blind.csv] -. chỉ suy luận .-> H
    H --> R[Định tuyến câu khó]
    R --> W[Ensemble và ngưỡng riêng từng nhãn]
    W --> N[Khen hoặc chê = 1 thì nhắc = 1]
    N --> S[submission.csv · 0,9604]
```

### 1. Dữ liệu

- **Sửa nhãn:** 1.155 ô trên 590 đánh giá, theo bảng quy ước của đề, có LLM hỗ trợ.
- **Câu viết lại:** 7.518 câu do LLM viết lại từ train. Nhãn chép từ câu gốc bằng code, LLM không gán nhãn.
- **Câu đối chứng:** 3.780 câu sinh từ mẫu cố định, để tách các khía cạnh dễ nhầm.
- **Chống rò rỉ:** khi train fold *k*, câu viết lại có nguồn thuộc fold *k* bị loại. Câu thêm có trọng số loss 0,25.

### 2. Bốn mô hình, mỗi mô hình 5 fold

| Mô hình | Tham số | Cách học | OOF lồng |
|---|---|---|---|
| Gemma-2-9B-it | 9,24B | QLoRA r16, 2 epoch, trung bình trọng số 3 mốc cuối | 0,9297 |
| Qwen3.5-9B-Base | 8,95B | QLoRA r16, 2 epoch | 0,9238 |
| CafeBERT | 0,56B | Attention theo khía cạnh, EMA, AWP, multi-sample dropout | 0,9155 |
| CafeBERT-Pro | 0,56B | 384 token, trộn 4 lớp cuối, học nhãn mềm từ hai LLM | 0,9137 |

- **Hai LLM không sinh chữ.** Prompt kết thúc bằng tên 7 khía cạnh. Hidden state tại 7 dấu hai chấm đi qua 7 lớp tuyến tính, cho ra 21 logit.
- **CafeBERT** có 7 vector truy vấn, mỗi khía cạnh tự chọn token cần chú ý. Một đầu ra phụ phân 5 trạng thái: không nhắc, trung tính, khen, chê, cả hai.

### 3. Hậu xử lý

1. **Hiệu chỉnh:** `p = sigmoid(z / T + b)`, khớp trên OOF.
2. **Định tuyến câu khó:** câu dài hoặc viết không dấu được tăng trọng số cho Gemma.
3. **Công thức riêng:** 12 nhãn khen/chê có trọng số và ngưỡng riêng. 9 nhãn còn lại dùng công thức nền.
4. **Ràng buộc:** khen hoặc chê bằng 1 thì nhắc bằng 1.

Toàn bộ hằng số nằm ở `code/cau_hinh_nop.json`.

### 4. Từng bước đóng góp bao nhiêu

| Cấu hình | OOF lồng |
|---|---|
| Gemma riêng | 0,9297 |
| Ensemble 3 mô hình | 0,9312 |
| + định tuyến câu khó | 0,9316 |
| + chặn khen/chê theo nhắc | 0,9318 |
| + công thức riêng từng nhãn (bản nộp) | **0,9324** |

**Nên đọc điểm 0,9604 thế nào:** công thức từng nhãn được chọn có xét F1 từng nhãn ở các lần nộp công khai, nên điểm công khai cao hơn mức kỳ vọng trên dữ liệu mới. OOF lồng 0,9324 là ước lượng thận trọng hơn.

## Chi phí

- **Tổng tiền thuê GPU trên VastAI: 55 USD** cho cả quá trình, gồm các thí nghiệm không dùng tới.
- Riêng một lượt train 4 mô hình của bản nộp: khoảng 8–9 giờ RTX 4090, ước tính 3,9 USD.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `KPW2.11.py` | **Suy luận:** từ CSV ra 21 nhãn |
| `train/chay_train.sh`, `train/code/` | **Huấn luyện:** lệnh và mã của 4 mô hình, mã tạo dữ liệu thêm |
| `submission.ipynb` | Notebook toàn pipeline |
| `code/` | Hiệu chỉnh, ensemble, ngưỡng, chỉ số |
| `ket_qua/` | Logits OOF |
| `submission.csv` | File đạt 0,9604 |

## Chạy lại

Suy luận, cần GPU từ 16 GB và khoảng 55 GB ổ đĩa. Trọng số 13,1 GB tự tải khi chạy.

```bash
pip install -r requirements.txt
python KPW2.11.py test_blind.csv ket_qua.csv --doi-chieu submission.csv
```

Huấn luyện, cần GPU 24 GB. Tự đặt `train.csv` vào `train/data/` và `du_lieu_them.csv` vào thư mục gốc.

```bash
pip install -r train/requirements_train.txt
bash train/chay_train.sh tat_ca
```

Notebook cần thêm file `KPW2.11.zip` nén từ repo này cùng `du_lieu_them.csv`. Lần chạy lại trên Colab ngày 04/12/2026 khớp 15.372/15.372 ô với file đã nộp. Train lại trên GPU khác không cho trọng số trùng từng bit.

## Không có trong repo

`train.csv`, `test_blind.csv`, `du_lieu_them.csv`, prompt và bảng quy ước có trích dẫn đánh giá đều không được đưa lên, vì chứa nội dung dữ liệu của đề.
