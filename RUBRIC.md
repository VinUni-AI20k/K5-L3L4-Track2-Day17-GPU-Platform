# Rubric · 100 điểm + bonus 10

**D** là điểm script chấm (`python run.py grade` cho bản ước tính công khai). Lượt chấm chính thức chạy thêm seed ẩn trên máy sạch. **J** là điểm TA chấm, có kèm vấn đáp 2 phút về một con số trong bài nộp.

| Phần | D | J | D chấm gì | J chấm gì |
|---|---:|---:|---|---|
| ① Một GPU | 25 | 10 | baseline hợp lệ trên GPU · ≥ 3 lượt tối ưu giữ đúng dự đoán · speed-up inference ≥ ngưỡng theo loại GPU · speed-up train và loss không tệ hơn · timing nhất quán · `s1.json` | `STACK.md` đúng tầng · `OPTIMISE.md` gọi tên nút thắt **trước** khi sửa · giải thích một bước không giúp gì |
| ② Một cụm | 30 | 10 | dự đoán lưu trước khi đo · matrix 12/12 ô chạy được · `demo_spawn` chạy dưới spawn · shard đúng và cân bằng · chi phí `policy_queue` so với policy tham chiếu trên seed ẩn · đường scaling W1 | dự đoán vs đo, có giải thích các ô sai · Amdahl `s` · A vs B bằng số của chính mình |
| ③ Scale ứng dụng của bạn | 12 | 13 | `s3 check`: sizing, Little, dẫn chiếu `s1/s2.json`, manifest, failure mode, chi phí | giả định · nút thắt · đánh đổi · hỏng hóc cụ thể · trình bày · **sáng tạo có lý do** |

Làm hết Mức 1 của cả ba phần được khoảng 60 điểm.

## Bonus (tối đa +10)

| Mục | Điểm |
|---|---:|
| YOLOX: setup tái lập được / tối ưu có số đo / ONNX hoặc TensorRT | +2 / +2 / +2 |
| gloo all-reduce so với công thức ring | +2 |
| Ray hoặc Python 3.14t, có số so sánh | +1 |
| Tự cài driver, CUDA và PyTorch trên GPU local, có verification ladder | +1 |

## Điểm 0 toàn bài

- Sửa file FROZEN (xem `FROZEN.sha256`).
- Bịa hoặc sửa tay số đo.
- Nộp kết quả của máy người khác.
- Hard-code theo seed công khai.
