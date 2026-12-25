# Chi phí và thời gian – file nộp

Phần cứng train: Vast.ai 1× RTX 4090 24 GB, đơn giá thuê 0,40–0,47 USD/giờ. Train dùng bf16; suy luận dùng base 4-bit NF4 với compute fp32 (LLM) hoặc fp32 (CafeBERT).
Chi phí bên dưới chỉ tính tiền giờ GPU trong lúc train, theo thời gian ghi trong log, với đơn giá 0,45 USD/giờ. Chưa gồm băng thông, lưu trữ, thời gian chờ và các thí nghiệm bị loại.

| Model | Tham số | ABSA-F1 riêng (OOF lồng) | Train 5 fold (4090) | Chi phí train ≈ | Suy luận test 5 fold (4090) | VRAM suy luận đỉnh |
|---|---|---|---|---|---|---|
| Gemma-2-9B-it + LoRA r16 | 9,24 B (+ LoRA 54 M) | 0,9297 | chưa ghi trong log (ước tính 4–4,5 giờ) | ≈ 2,0 USD (ước tính) | 5 × 67 s ≈ 6 phút | 8,45 GB |
| Qwen3.5-9B-Base + LoRA r16 | 8,95 B text | 0,9238 | ~26 phút/fold ≈ 2,2 giờ | ≈ 1,0 USD | 5 × 38 s ≈ 3 phút | 8,09 GB |
| CafeBERT (aspect-attention) | ~0,56 B | 0,9155 | 64,6 phút | ≈ 0,48 USD | < 1 phút | < 3 GB |
| CafeBERT-Pro | ~0,56 B | 0,9137 | 53,5 phút | ≈ 0,40 USD | < 1 phút | < 3 GB |
| **Ensemble bản nộp** (hậu xử lý trên CPU, công thức riêng từng nhãn) | | **0,9324** | ≈ 8–9 giờ GPU | **≈ 3,9 USD** | ≈ 10 phút + vài giây CPU | 8,45 GB (nạp tuần tự) |

**Suy luận (Colab):** thời gian từng model và VRAM đỉnh khi chạy `KPW2.11.py` in ở mục 8 của `submission.ipynb`.

**Đánh đổi:** Gemma riêng đã đạt 0,9297. Ensemble 4 model tăng thêm 0,0027 (P bootstrap 0,994) nhưng tốn thêm khoảng 1,9 USD train và gấp đôi thời gian suy luận. CafeBERT suy luận dưới 1 phút nên gần như không tốn thêm. Hai CafeBERT được giữ vì lỗi của chúng ít tương quan với lỗi của hai LLM (hệ số φ lỗi ~0,58, so với ~0,65–0,69 giữa các LLM, đo ở vòng trước).
