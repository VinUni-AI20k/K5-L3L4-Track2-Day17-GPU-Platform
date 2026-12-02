# S1 · GPU Pipeline Optimisation

## 1. Chẩn đoán nút thắt trước khi sửa (`baseline`)

Dữ liệu từ `results/s1/profile_baseline_summary.json` và bảng profiler `run.py s1 profile --tag baseline`:
- **Waiting for data:** `6.06 ms/step` (~27.2% thời gian mỗi step) — `NUM_WORKERS=0` ép main thread dùng PIL `Image.fromarray().resize()` trên CPU rồi truyền tensor `float32` (nặng gấp 4× `uint8`) qua PCIe.
- **Move + Compute:** `16.24 ms/step` (~72.8% thời gian mỗi step).
- **CPU-bound & Sync overhead:** `Self CPU time total = 1.026s` lớn hơn **2×** `Self CUDA time total = 473.092ms`. Với `BATCH_SIZE=16` (625 step/epoch), phần lớn thời gian GPU phải chờ CPU launch kernel, cộng thêm `loss.item()` chặn đồng bộ CPU↔GPU ở mỗi bước và toàn bộ tính toán chỉ chạy FP32 trên Tesla T4 (chưa dùng FP16 Tensor Cores).

---

## 2. Bảng tổng hợp kết quả đo (`results/s1/bench_*.json`)

| Tag | Train img/s | Epoch (s) | Loss tail | Infer img/s | p50 (ms) | p95 (ms) | Cold (s) | Agreement | Valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `baseline` | 710.4 | 14.08 | 1.8781 | 1698.9 | 4.09 | 4.43 | 0.18 | 1.0000 | True |
| `batch128` | 1562.1 | 6.40 | 1.7415 | 2569.6 | 10.94 | 11.08 | 0.21 | 1.0000 | True |
| `workers8_bad` *(không giúp ích)* | 2165.7 | 4.62 | 1.8098 | 2547.6 | 11.62 | 26.04 | 0.53 | 1.0000 | True |
| `gpu_preproc` | 1720.5 | 5.81 | 1.7663 | 5775.4 | 20.47 | 21.64 | 0.25 | 0.9965 | True |
| **`amp_fp16`** *(exported)* | **3979.9** | **2.51** | **1.7554** | **22178.3** | **4.31** | **6.24** | **0.29** | **0.9980** | **True** |

---

## 3. Phân tích từng lượt thay đổi

### Tag 1 · `batch128`
- **Nút thắt thấy được:** `BATCH_SIZE=16` và `INFER_BATCH=16` quá nhỏ so với 15,360 MiB VRAM của Tesla T4, gây 625 lần launch kernel/epoch và không bão hòa được các SM.
- **Thay đổi:** Chỉ tăng `BATCH_SIZE = 128`, `INFER_BATCH = 128` (giữ nguyên preprocessing CPU, `NUM_WORKERS = 0`, FP32).
- **Số trước → sau:** Train `710.4 → 1562.1 img/s` (**2.20×**), Epoch `14.08 → 6.40 s`; Infer `1698.9 → 2569.6 img/s` (**1.51×**), p95 `4.43 → 11.08 ms`, agreement `1.0000`.
- **Vì sao:** Giảm số batch/epoch xuống 8× (625 → 79 step), cắt mạnh Python/CUDA launch overhead và tận dụng tốt hơn song song trên GPU. `p95` mỗi batch tăng từ 4.43 ms lên 11.08 ms vì mỗi batch xử lý nhiều ảnh gấp 8 lần, nhưng throughput phục vụ vẫn tăng 1.51×.

### Tag 2 · `workers8_bad` *(Thay đổi không giúp ích — Negative Experiment)*
- **Nút thắt thấy được:** Dù đã tăng batch, `DataLoader` vẫn chạy `NUM_WORKERS = 0` (đồng bộ trên main thread). Thử tăng mạnh lên `NUM_WORKERS = 8` với kỳ vọng đọc/resize ảnh song song nhanh hơn.
- **Thay đổi:** Đặt `NUM_WORKERS = 8` trên container Kaggle chỉ có `cpu_count = 4`.
- **Số trước → sau (so với `batch128`):** Train `1562.1 → 2165.7 img/s`, nhưng phục vụ (infer) **tụt chất lượng**: Infer `2569.6 → 2547.6 img/s`, p95 nhảy **+135%** (`11.08 → 26.04 ms`), Cold start nhảy **+152%** (`0.21 → 0.53 s`). PyTorch phát `UserWarning` giới hạn worker khuyến nghị là `4`.
- **Vì sao:** Tạo 8 worker process trên máy 4 vCPU gây **oversubscription** (tranh chấp CPU, context-switch), tăng overhead `spawn`/IPC cho cả train và test loader. Đặc biệt ở inference có tổng cộng 2,000 ảnh (~16 batch), chi phí khởi tạo 8 worker làm `cold_start_s` đội gấp 2.5× và đẩy tail latency `p95` lên 26.04 ms mà throughput không tăng.

### Tag 3 · `gpu_preproc`
- **Nút thắt thấy được:** Resize PIL trên CPU và truyền tensor `float32` qua PCIe ngốn băng thông CPU–GPU; mỗi step train còn gọi `loss.item()` ép GPU đồng bộ với CPU.
- **Thay đổi:** Đặt `NUM_WORKERS = 2` (vừa với 4 vCPU), bật `pin_memory=True`, `persistent_workers=True`, `non_blocking=True`; gửi raw `uint8` (nhỏ hơn 4× so với `float32`) sang GPU rồi mới `F.interpolate(..., mode="bilinear")` + chuẩn hóa; dùng `opt.zero_grad(set_to_none=True)` và bỏ `.item()` trong vòng lặp train (gom bằng `torch.stack(loss_ts).cpu()` ở cuối epoch).
- **Số trước → sau (so với `batch128`):** Train `1562.1 → 1720.5 img/s` (**2.42×** baseline); Infer `2569.6 → 5775.4 img/s` (**2.25×** `batch128`, **3.40×** baseline), agreement `0.9965` (đạt chuẩn ≥ 0.98).
- **Vì sao:** Giảm 4× lưu lượng PCIe và loại bỏ nút thắt PIL/CPU. Lưu ý chỉ số `infer p95` đo được là `21.64 ms` (cao hơn `11.08 ms` của `batch128`) là do `bench.py` bấm đồng hồ quanh hàm `infer_step(model, x)`: ở `gpu_preproc`, phần resize + normalize được đưa vào thực thi trên GPU bên trong `infer_step` thay vì nằm ẩn ngoài vòng đo trong CPU `DataLoader`, trong khi tổng throughput đầu-cuối (end-to-end) lại tăng hơn gấp đôi (`2569.6 → 5775.4 img/s`).

### Tag 4 · `amp_fp16` *(Lượt xuất kết quả — `results/s1.json`)*
- **Nút thắt thấy được:** Toàn bộ phép nhân chập và linear vẫn chạy ở FP32 thuần trong khi Tesla T4 (`sm_75`) có **FP16 Tensor Cores** với thông lượng lý thuyết cao hơn nhiều so với FP32 CUDA cores.
- **Thay đổi:** Kích hoạt `torch.autocast("cuda", dtype=torch.float16)` + `torch.amp.GradScaler("cuda")` + `channels_last` khi train; chuyển `model.half()` + `channels_last` khi inference.
- **Số trước → sau (so với `gpu_preproc` và `baseline`):**
  - Train: `1720.5 → 3979.9 img/s` (**2.31×** `gpu_preproc`, **5.60×** `baseline`), Epoch `14.08 → 2.51 s`.
  - Infer: `5775.4 → 22178.3 img/s` (**3.84×** `gpu_preproc`, **13.05×** `baseline`).
  - Latency & Cold start: `p50 = 4.31 ms`, `p95 = 6.24 ms`, `cold = 0.29 s`, `agreement = 0.9980`.
- **Vì sao:** `float16` + định dạng bộ nhớ `channels_last` kích hoạt trực tiếp Tensor Cores trên T4 và giảm một nửa băng thông đọc/ghi activation/weights trong VRAM, vừa đẩy throughput lên > 22k img/s vừa kéo `p95` batch 128 xuống chỉ còn `6.24 ms`.

---

## 4. Tự kiểm (Questions from `docs/s1-gpu.md`)

1. **Nếu chỉ được sửa một thứ duy nhất, chọn thứ gì và profile nào cho biết điều đó?**
   - Chọn **tăng `BATCH_SIZE` (`16 → 128`)** (hoặc bật FP16 Tensor Cores nếu batch đã đủ lớn). Bảng profiler `baseline` chỉ ra `Self CPU time = 1.026s` > 2× `Self CUDA time = 473.092ms`: CPU tốn quá nhiều thời gian cho kernel launch/dispatch trên 625 step nhỏ; gộp batch lên 128 giải quyết trực tiếp CPU launch overhead và lập tức tăng train 2.20×, infer 1.51×.
2. **Throughput tăng thì p95 latency tăng hay giảm? Chọn batch nào cho dịch vụ có SLO 200 ms ở S3?**
   - Tùy nguyên nhân tăng throughput: nếu tăng bằng **batching lớn hơn** (`16 → 128`), throughput tăng nhưng `p95` per-batch **tăng** (`4.43 → 11.08 ms`). Nếu tăng bằng **tối ưu compute/precision** (`gpu_preproc → amp_fp16` ở cùng batch 128), cả throughput đều tăng (`5775 → 22178 img/s`) và `p95` per-batch **giảm mạnh** (`21.64 → 6.24 ms`).
   - Với dịch vụ S3 có SLO 200 ms (kể cả sau khi cộng network/queue/cold headroom), `INFER_BATCH = 128` với `amp_fp16` (`p95 = 6.24 ms`) vẫn dư biên độ an toàn rất lớn, hoặc có thể giảm xuống `batch = 32–64` nếu cần ưu tiên tail latency cực thấp khi lượng request đến rải rác.
3. **Cold start của bạn là bao nhiêu giây, và gồm những phần nào?**
   - `T_cold_s = 0.289s` (`~0.29 s` trong `results/s1.json`). Theo `lab/s1/bench.py`, con số này gồm: nạp trọng số mô hình (`build_model` + `load_state_dict`), chuẩn bị thiết bị và ép kiểu `half()`/`channels_last` (`prepare_for_inference`), cộng thêm batch inference đầu tiên (lấy batch đầu từ `DataLoader` gồm spawn/warm-up worker và cuDNN benchmark/kernel warm-up).
