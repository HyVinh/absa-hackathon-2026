# Hiệu quả dữ liệu thêm

| Model | Dữ liệu train | ABSA-F1 | F1 khen | F1 chê | Δ so với chỉ train.csv | P(Δ > 0) |
|---|---|---|---|---|---|---|
| CafeBERT | Chỉ train.csv | 0.9062 | 0.9430 | 0.8695 | — | — |
| CafeBERT | + 8.282 câu viết lại | 0.9122 | 0.9469 | 0.8776 | +0.0060 | 0.999 |
| CafeBERT | + chuẩn hoá nhãn + 11.298 câu (bản nộp) | 0.9155 | 0.9497 | 0.8812 | +0.0092 | 1.000 |
| Qwen3.5-9B | Chỉ train.csv | 0.9225 | 0.9507 | 0.8944 | — | — |
| Qwen3.5-9B | + 8.282 câu viết lại | 0.9275 | 0.9510 | 0.9039 | +0.0050 | 0.999 |
| Qwen3.5-9B | + chuẩn hoá nhãn + 11.298 câu (bản nộp) | 0.9238 | 0.9508 | 0.8968 | +0.0013 | 0.751 |
