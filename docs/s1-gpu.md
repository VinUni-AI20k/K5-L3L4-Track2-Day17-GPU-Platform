# ① Một GPU: thời gian thực sự đi đâu?

**40 phút · Colab / Kaggle / GPU local · bắt buộc GPU**

`lab/s1/pipeline.py` train ResNet-18 một epoch trên 10k ảnh 64×64, sau đó phục vụ dự đoán theo batch. Code chạy **đúng**, nhưng **chậm có chủ đích ở nhiều chỗ**. Bài này không cho bạn danh sách những chỗ đó.

```mermaid
flowchart LR
  M[đo] --> N{nút thắt là gì?}
  N -->|data| D[CPU chuẩn bị ảnh không kịp]
  N -->|transfer| T[CPU↔GPU chờ nhau]
  N -->|compute| C[GPU tính chưa hiệu quả]
  D & T & C --> F[sửa ĐÚNG MỘT thứ] --> M
```

## Luật chơi

1. **Đo trước, sửa sau.** Chạy `python run.py s1 profile --tag baseline` rồi đọc hai dòng cuối: *chờ dữ liệu* so với *tính*. Mở trace trong [Perfetto](https://ui.perfetto.dev).
2. **Mỗi lần chỉ sửa một thứ**, rồi chạy `python run.py s1 bench --tag <tên-ngắn>`. Đặt tên tag theo thứ bạn đã sửa.
3. **Dự đoán không được đổi.** Bench so dự đoán của bạn với một bản tham chiếu fp32 cố định. Nếu khớp dưới 98% thì lần chạy đó bị loại.
4. `python run.py s1 report` vẽ bảng so sánh mọi tag. Khi xong, chạy `python run.py s1 export --tag <tốt-nhất>`.

Bench không phải file của bạn: nó `FROZEN`. Bạn chỉ được thay đổi những gì nằm trong `pipeline.py`, và phải giữ đúng tên các hàm trong docstring.

## Đọc stack trước khi chạy (5′)

`python run.py check env` in ra driver, CUDA runtime, torch, cuDNN và compute capability. Trong `submission/s1/STACK.md`, vẽ chuỗi từ phần cứng đến framework của **máy bạn** và trả lời hai câu:

- Một wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ sẽ báo lỗi gì, và lỗi đó nằm ở tầng nào?
- Một image chỉ build cho `sm_90` chạy trên GPU của bạn sẽ ra sao?

## Gợi ý

Mở từng lớp một. Nếu lớp 1 đã đủ thì đừng mở lớp 2.

<details><summary>Lớp 1 · nhìn vào đâu</summary>

- Ba con số cho biết bạn đang bị chặn ở đâu: thời gian chờ batch tiếp theo, thời gian GPU bận (`nvidia-smi dmon -s u` ở một terminal khác), và số CPU core của máy. Colab free có rất ít core.
- Một ảnh 32×32 được phóng lên 64×64 **ở đâu**, và việc đó do **ai** làm?
- Batch 16 trên một GPU 16 GB là bao nhiêu phần trăm sức chứa?

</details>

<details><summary>Lớp 2 · những câu hỏi đúng</summary>

- Mỗi lần gọi `.item()` buộc CPU phải chờ GPU. Trong một vòng lặp, điều đó xảy ra bao nhiêu lần?
- T4 có tensor core cho fp16. PyTorch dùng chúng khi nào? Còn bf16 trên T4 thì sao?
- `pin_memory` và `non_blocking` giúp được việc gì, và chỉ giúp được khi nào?
- Tăng `num_workers` lên 8 trên một máy 2 vCPU thì nhanh hay chậm hơn? Hãy đo trước khi tin.

</details>

<details><summary>Lớp 3 · nếu vẫn kẹt</summary>

- Tiền xử lý không bắt buộc phải nằm trong `Dataset`. Một tensor `uint8` qua PCIe nhỏ hơn 4 lần so với `float32`.
- `torch.autocast` + `GradScaler` cho train. `model.half()` hoặc autocast cho inference. `channels_last` chỉ có lợi khi đã dùng fp16.
- `torch.compile` có thể nhanh hơn ở trạng thái ổn định, nhưng xem cột `cold` trong report. Con số đó chính là **cold start** mà ② và ③ sẽ dùng.

</details>

## Nộp

- `submission/s1/STACK.md`: chuỗi stack và 2 câu trả lời.
- `submission/s1/OPTIMISE.md`: với **mỗi** tag, ghi theo dạng *nút thắt mình thấy → mình đổi gì → số trước/sau → vì sao*. Bắt buộc có **ít nhất một thay đổi không giúp gì** kèm lời giải thích.
- `results/s1/bench_*.json` và `results/s1.json`. Không cần nộp checkpoint.

## Câu hỏi để tự kiểm

- Nếu chỉ được sửa một thứ duy nhất, bạn chọn thứ gì, và profile nào cho bạn biết điều đó?
- Throughput tăng thì p95 latency tăng hay giảm? Trong ③, bạn sẽ chọn batch nào cho một dịch vụ có SLO 200 ms?
- Cold start của bạn là bao nhiêu giây, và gồm những phần nào?
