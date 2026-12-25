# Aspect-Based Sentiment Analysis cho dữ liệu khách sạn - ABSA Hackathon 2026

Team mình là KPW2.11 và đã rất may mắn đạt được **Top 1 ABSA Hackathon 2026 với ABSA-F1 0,9604**. Đây là những thứ tụi mình làm.

![Bảng xếp hạng công khai khi hết hạn nộp](assets/bang_xep_hang.webp)

## Bài toán là gì?

Ví dụ như khi một khách người ta viết: *"Nhân viên rất nhiệt tình, phòng rộng nhưng cách âm kém. Bữa sáng bình thường."*

Người bình thường đọc sẽ hiểu ngay là khách khen nhân viên, vừa khen vừa chê phòng, và không hài lòng lắm với bữa sáng. Nhiệm vụ của cuộc thi là làm cho các models hiểu được như vậy.

Cụ thể, với mỗi đánh giá, mô hình phải xét 7 khía cạnh: nhân viên, sạch sẽ, vị trí, phòng, giá trị so với giá, ăn uống và tiện nghi. Ở mỗi khía cạnh, models phải trả lời ba câu hỏi là khách có nhắc tới không, có khen không, có chê không. Tổng cộng là 21 câu trả lời có/không cho mỗi đánh giá.

Có hai điểm làm bài này khó là như sau:

- **Khen và chê có thể đi cùng nhau.** Phòng rộng nhưng cách âm kém thì cả hai đều đúng. Xử lý cái này rất khó
- **"Bình thường", "tạm được" được tính là chê** theo quy ước của đề, dù nghe khá trung tính. Cái này phải xem thêm phân phối của data.

Điểm ABSA-F1 là trung bình F1 của 14 nhãn khen và chê. Vì các nhãn có trọng số bằng nhau, một nhãn hiếm chẳng hạn như "chê vị trí" quan trọng ngang với nhãn rất phổ biến như "khen nhân viên". Đề cho 4.688 đánh giá có nhãn để huấn luyện và 732 đánh giá để chấm, trong đó 220 cái tính điểm công khai và 512 cái tính điểm riêng tư.

## Luật

Điều quan trọng nhất là kết quả phải do **mô hình nhóm tự huấn luyện** dự đoán. Những việc sau sẽ khiến cả nhóm out ngay lập tức:

- Nhờ ChatGPT, Gemini, Claude hay LLM nào khác gán nhãn cho tập test rồi đem nộp.
- Tìm lại đánh giá gốc trên Internet, dùng điểm sao, hoặc chép bài của nhóm khác.
- Nộp một kết quả mà giảng viên chạy lại không ra.

Ngược lại, nhóm được dùng LLM để làm sạch và bổ sung dữ liệu **huấn luyện**, miễn là công khai công cụ và prompt trong bài nộp. Nhóm cũng được dùng mô hình mã nguồn mở cỡ 8–9 tỷ tham số nếu tự fine-tune, và phần dự đoán phải chạy được trên máy cỡ Colab miễn phí.

Khi xếp hạng, điểm cao hơn đứng trước. Nếu bằng điểm thì nhóm nộp ít lần hơn thắng, rồi mới xét ai nộp sớm hơn.

## Thế tụi mình làm gì?

Nói ngắn gọn thì vẫn phải đi đầy đủ tất cả các bước tiêu chuẩn là làm sạch dữ liệu, huấn luyện bốn mô hình có cách đọc khác nhau, rồi kết hợp ý kiến của chúng theo cách riêng cho từng nhãn.

![Sơ đồ toàn bộ pipeline](assets/pipeline.png)

### Bước 1: Làm sạch và bổ sung dữ liệu

Khi đọc kỹ tập train, nhóm mình thấy nhiều câu gần giống nhau lại được gán nhãn khác nhau. Đây là bài toán khá là tricky khi mà phải phân vân xem liệu phân phối các nhãn nhiễu này có đồng xuất hiện cả ở file test public lẫn private hay không. Nếu đánh cược chuẩn hoá train theo yêu cầu của đề thì có thể phân phối sẽ lệch so với test và điểm rớt như là rụng mùa thu, nhưng sau cùng nhóm vẫn quyết định chuẩn hoá nhãn của chỉ file train lại và kết quả rất là tốt. Nhóm xử lý bằng ba cách:

1. **Sửa nhãn chưa nhất quán.** Với sự hỗ trợ của LLM, nhóm đối chiếu tập train với bảng quy ước của đề và sửa 1.155 ô nhãn trên 590 đánh giá. Mỗi ô đều ghi lại lý do sửa.
2. **Viết lại câu có sẵn.** LLM diễn đạt lại các đánh giá train thành 7.518 câu mới, còn nhãn được chép nguyên từ câu gốc. Trước đó nhóm từng để LLM tự nghĩ câu rồi tự gán nhãn, nhưng điểm không tăng vì cách gán của nó lệch với người gán thật.
3. **Tạo câu đối chứng.** Đây là 3.780 câu ghép từ mẫu có sẵn, dành cho những chỗ dễ nhầm. Chẳng hạn, cảnh vịnh nhìn từ phòng là khen phòng, nhưng nhìn từ bể bơi lại là khen tiện nghi.

Câu bổ sung chỉ có trọng số bằng 1/4 câu thật, để mô hình vẫn ưu tiên học từ dữ liệu gốc. Nhóm cũng chú ý tránh rò rỉ dữ liệu là nếu một đánh giá đang được dùng để kiểm tra mô hình thì mọi câu viết lại từ nó đều bị bỏ khỏi phần huấn luyện.

Phần dữ liệu này tỏ ra rất là đáng. Riêng CafeBERT tăng từ 0,9062 lên 0,9155. Với Qwen thì mức tăng nhỏ hơn nhiều, từ 0,9225 lên 0,9238.

### Bước 2: Huấn luyện bốn mô hình

| Mô hình | Kích thước | Điểm khi đứng một mình |
|---|---|---|
| Gemma-2-9B-it | 9,24 tỷ tham số | 0,9297 |
| Qwen3.5-9B-Base | 8,95 tỷ | 0,9238 |
| CafeBERT | 0,56 tỷ | 0,9155 |
| CafeBERT-Pro | 0,56 tỷ | 0,9137 |

**Gemma và Qwen** là hai mô hình ngôn ngữ lớn, nhưng nhóm không cho chúng sinh ra câu trả lời. Sau phần đánh giá, nhóm nối thêm tên của 7 khía cạnh:

```text
Đánh giá khách sạn:
<nội dung đánh giá>

Đánh giá theo từng khía cạnh:
Nhân viên:
Sạch sẽ:
Vị trí:
...
```

Khi đọc tới dấu hai chấm sau "Nhân viên", mô hình đã xem hết đánh giá và biết mình đang được hỏi về nhân viên. Nhóm mới lấy trạng thái bên trong của nó tại đúng vị trí đó, rồi cho qua một lớp phân loại nhỏ để ra ba xác suất nhắc, khen, chê. Cách này thì mình đánh giá là nhanh, ổn định và không bao giờ trả lời sai định dạng. Để vừa một GPU, cả hai được fine-tune bằng QLoRA, mô hình gốc nén còn 4 bit và giữ nguyên, chỉ huấn luyện một phần bổ sung nhỏ mà thôi.

**CafeBERT** nhỏ hơn nhiều và được huấn luyện sẵn cho tiếng Việt. Thay vì tóm cả đánh giá thành một vector chung, nhóm cho mỗi khía cạnh một cơ chế chú ý riêng. Khi xét ăn uống, mô hình có thể tập trung vào "bữa sáng" còn khi xét vị trí, nó nhìn vào "gần biển".

**CafeBERT-Pro** là bản đọc được câu dài hơn và quen với chữ không dấu hơn. Ngoài nhãn thật, nó còn học thêm từ xác suất mà Gemma và Qwen đưa ra, giống một dạng chưng cất như cách học trò được hai người thầy chỉ thêm.

Mỗi mô hình được huấn luyện 5 lần trên 5 cách chia dữ liệu, nên tổng cộng có 20 bộ trọng số. Đó là lý do mà con số $55 tiền thuê GPU trên Vast.ai xuất hiện, rất là tốn kém. Lúc dự đoán, nhóm lấy trung bình 5 bộ của từng mô hình.

### Bước 3: Kết hợp bốn mô hình

Nếu như đứng riêng thì Gemma mạnh nhất. Dù vậy, các mô hình không sai ở cùng một chỗ nên kết hợp lại vẫn tốt hơn. Phần này chạy trên CPU của con MacBook Air M1 của mình thì nó xong trong vài giây. Mấy thứ cần xử lý cũng đơn giản như sau:

1. **Chỉnh lại độ tự tin.** Có mô hình nói "chắc 95%" nhưng thực tế không đúng nhiều đến thế. Nhóm hiệu chỉnh để xác suất của cả bốn so sánh được với nhau.
2. **Tách riêng câu khó.** Với đánh giá dài hoặc viết không dấu, tỷ lệ có ít nhất một lỗi là 33,9%, so với 21,2% ở câu thường. Gặp những câu này, phần lớn công thức tăng trọng số của Gemma lên 0,70.
3. **Dùng công thức riêng cho từng nhãn.** Không mô hình nào giỏi đều ở mọi nhãn, nên 12 nhãn khen/chê có trọng số và ngưỡng quyết định riêng. Đây chính là ý tưởng về việc định tuyến đó.
4. **Sửa kết quả vô lý.** Đã khen hoặc chê thì chắc chắn là có nhắc tới.

<details>
<summary>Xem công thức của 12 nhãn</summary>

| Nhãn | Gemma | Qwen | CafeBERT-Pro | Ngưỡng |
|---|---|---|---|---|
| Khen nhân viên | 0,70 | 0,20 | 0,10 | 0,455 |
| Chê nhân viên | 0,50 | 0,10 | 0,40 | 0,410 |
| Khen sạch sẽ | 0,35 | 0,25 | 0,40 | 0,355 |
| Chê sạch sẽ | 0,70 | 0,30 | 0 | 0,680 |
| Khen vị trí | 0,30 | 0,40 | 0,30 | 0,380 |
| Chê vị trí | 0,50 | 0,10 | 0,40 | 0,405 |
| Khen phòng | 0,40 | 0,25 | 0,35 | 0,580 |
| Chê phòng | 0,50 | 0,20 | 0,30 | 0,480 |
| Khen giá trị | 0,60 | 0,40 | 0 | 0,550 |
| Khen ăn uống | 1,00 | 0 | 0 | 0,340 |
| Khen tiện nghi | 0,30 | 0,45 | 0,25 | 0,430 |
| Chê tiện nghi | 0,60 | 0,40 | 0 | 0,390 |

Đây là trọng số cho câu thường. Chê giá trị, chê ăn uống và 7 nhãn "nhắc" dùng công thức chung: 0,55 Gemma + 0,30 Qwen + 0,15 CafeBERT. Cấu hình đầy đủ nằm trong `code/cau_hinh_nop.json`.

</details>

## Kết quả

Ngoài điểm công khai, nhóm tự kiểm tra trên 4.688 đánh giá train. Mỗi đánh giá chỉ được chấm bằng mô hình chưa từng học nó, và ngưỡng cũng được chọn mà không nhìn vào phần đang chấm.

| Cách làm | Điểm tự kiểm tra |
|---|---|
| Chỉ dùng Gemma | 0,9297 |
| Kết hợp 3 mô hình | 0,9312 |
| Thêm cách xử lý câu khó | 0,9316 |
| Thêm ràng buộc khen/chê không vượt quá nhắc | 0,9318 |
| Thêm công thức riêng từng nhãn (bản nộp) | **0,9324** |

Phần lớn sức mạnh đến từ Gemma và dữ liệu. Các bước kết hợp phía sau chỉ thêm từng chút một mà thôi nên trên bảng xếp hạng thực sự sau mỗi lần nộp chỉ nhích 0.1% (con số này rất là lớn nha, trong cái context này), và riêng mức tăng ở bước cuối nhỏ đến mức chưa thể khẳng định chắc chắn.

**Mô hình còn sai ở đâu?** Khó nhất là chê vị trí (F1 0,856), khen tiện nghi (0,878) và chê tiện nghi (0,880). Nhiều lỗi nằm ở ranh giới mà chính con người cũng khó thống nhất. Ví dụ, xe đưa đón miễn phí là khen tiện nghi hay khen đáng tiền?

## Tốn bao nhiêu?

Nhóm thuê GPU trên VastAI hết tổng cộng **55 USD**, tính cả những thí nghiệm không dùng tới. Nếu đã biết trước công thức và chỉ huấn luyện lại bốn mô hình cuối thì ước tính chỉ mất 8–9 giờ train lẫn infer trên RTX 4090, khoảng 4 USD mà thôi. Nhưng tri thức thì không đến từ hư vô được, phải nhúng tay vào và tiền lòi ra thì mới học được.

## Chạy thử

**Dự đoán.** Cần GPU từ 16 GB và khoảng 55 GB ổ đĩa trống. Lần chạy đầu sẽ tự tải 13,1 GB trọng số cùng hai mô hình gốc. File đầu vào chỉ cần hai cột `id` và `text`.

```bash
pip install -r requirements.txt
python KPW2.11.py dau_vao.csv ket_qua.csv
```

Có `test_blind.csv` của cuộc thi thì bạn có thể so với bài đã nộp. Khi nhóm chạy lại trên Colab, cả 15.372 ô đều khớp.

```bash
python KPW2.11.py test_blind.csv ket_qua.csv --doi-chieu submission.csv
```

**Huấn luyện lại.** Nhóm dùng một RTX 4090 24 GB. Đặt `train.csv` vào `train/data/`, `du_lieu_them.csv` vào thư mục gốc, rồi chạy:

```bash
pip install -r train/requirements_train.txt
bash train/chay_train.sh tat_ca
```

Kết quả huấn luyện lại sẽ gần giống chứ không trùng tuyệt đối, vì phép tính trên GPU có sai khác rất nhỏ giữa các lần chạy.

## Cách xem mấy cái file

- `KPW2.11.py`: toàn bộ phần dự đoán, gói trong một file.
- `train/`: lệnh, mã huấn luyện và mã tạo dữ liệu bổ sung. Nên bắt đầu từ `train/chay_train.sh`.
- `code/`: phần kết hợp mô hình, chọn ngưỡng và tính điểm.
- `submission.ipynb`: notebook đi qua cả quy trình từ đầu đến cuối. Notebook được viết để chạy với gói nộp bài đầy đủ trên Colab.
- `ket_qua/`: dự đoán thô của các mô hình trên tập train, dùng để thử lại bước kết hợp mà không cần GPU.
- `submission.csv`: bài nộp đạt 0,9604.

Repo không có `train.csv`, `test_blind.csv` và `du_lieu_them.csv` vì đề yêu cầu không đưa dữ liệu lên Internet. Các prompt và bảng quy ước có trích đánh giá gốc cũng được bỏ ra vì lý do này.
