# S2 · Parallelism, Sharding & Autoscaling Findings

Môi trường đo: **Windows 11 (`AMD64`, `cpu_count = 16`, Python `3.14.7`, start method `spawn`)** theo `results/local.json`, sử dụng `n_workers = 8` đã chốt và commit trong `submission/s2/predictions.yaml` trước khi đo.

---

## 1. Dự đoán vs Số đo Matrix (`n = 8`, `results/s2/matrix.json`)

| Workload | Mode | Dự đoán | Số đo (s) | Speed-up đo (`T_seq / T_mode`) | Nhận xét |
|---|---|---:|---:|---:|---|
| **W1** · Route cost (Pure Python, `T_seq = 2.77s`) | `threads` | 1.0× | 4.31s | **0.64×** | Chậm hơn tuần tự |
| | `processes` | 5.5× | 6.95s | **0.40×** | Lệch lớn (kỳ vọng tăng, thực tế giảm) |
| | `async` | 1.0× | 4.49s | **0.62×** | Chậm hơn tuần tự |
| **W2** · `sha256` 160 MB (C ext, `T_seq = 2.26s`) | `threads` | 5.5× | 0.29s | **7.70×** | Nhanh vượt dự đoán |
| | `processes` | 4.5× | 4.58s | **0.49×** | Lệch lớn (overhead spawn) |
| | `async` | 1.0× | 2.23s | **1.01×** | Khớp dự đoán (~1×) |
| **W3** · Remote IO 60 ms (`T_seq = 6.52s`) | `threads` | 7.5× | 0.80s | **8.12×** | Khớp sát (gần lý tưởng 8×) |
| | `processes` | 4.5× | 7.65s | **0.85×** | Lệch lớn (overhead spawn) |
| | `async` | 7.8× | 0.83s | **7.90×** | Khớp rất sát |

### Giải thích các ô đoán lệch & cơ chế
1. **Vì sao `processes` chậm ở cả W1 (`0.40×`), W2 (`0.49×`) và W3 (`0.85×`)?**
   - Dự đoán `4.5×–5.5×` đã **đánh giá thấp chi phí `spawn` trên Windows**. Với start method `spawn`, `ProcessPoolExecutor(8)` phải khởi tạo **8 tiến trình Python mới hoàn toàn**, mỗi tiến trình import lại toàn bộ module (`run.py`, `lab.s2.*`, thư viện chuẩn), đồng thời pickle/unpickle danh sách task qua pipe IPC.
   - Tổng thời gian tính thuần của bài W1/W2 chỉ `2.3–2.8s`, nên ~4–5 giây overhead khởi tạo + IPC đã nuốt chửng toàn bộ lợi ích song song, khiến `processes` chậm hơn cả chạy tuần tự.
2. **Vì sao `W1 threads` (`0.64×`) và `W1 async` (`0.62×`) còn chậm hơn `1.0×`?**
   - W1 là code Python thuần, bị **GIL** khóa chỉ cho 1 thread chạy bytecode tại một thời điểm. Khi mở 8 thread cùng tranh GIL, hệ điều hành và Python tốn thêm chi phí context-switch / GIL ping-pong (`0.64×`). Tương tự, `async` không có `await` IO thật trong phép tính thuần nên chỉ tốn thêm chi phí lập lịch coroutine/semaphore (`0.62×`).
3. **Vì sao `W2 threads` đạt tới `7.70×` (cao hơn dự đoán `5.5×`)?**
   - `hashlib.sha256` thực thi trong thư viện C (OpenSSL) và **chủ động nhả GIL** khi băm các buffer lớn. Trên máy 16 luồng phần cứng (`cpu_count = 16`), 8 thread chạy song song thực sự trên 8 core mà **không tốn chi phí `spawn` hay pickle** như `processes`, đạt `0.29s` (~7.70×).
4. **Vì sao `W3 threads` (`8.12×`) và `W3 async` (`7.90×`) đều gần chạm trần `8×`?**
   - W3 chủ yếu chờ IO mạng cục bộ (60 ms/request). Cả `ThreadPoolExecutor(8)` (nhả GIL khi chờ socket) lẫn `asyncio.Semaphore(8)` (event loop đơn luồng chuyển coroutine khi `await`) đều chồng lấp 8 request đồng thời gần như hoàn hảo (`6.52s → 0.80–0.83s`). Giá trị `8.12× > 8` đến từ dao động nhỏ của thời gian đo thực tế (~1–2%).

---

## 2. Scaling & Định luật Amdahl (`w1`, `processes`, `n = 1, 2, 4, 8`)

Số đo từ `results/s2/scale_w1_processes.json`:

| `n` workers | Thời gian đo `T(n)` (s) | Speed-up đo `S(n) = T(1)/T(n)` | Hiệu suất `S(n)/n` |
|---:|---:|---:|---:|
| `1` | 2.658 s | **1.00×** | 100.0% |
| `2` | 2.881 s | **0.92×** | 46.1% |
| `4` | 6.047 s | **0.44×** | 11.0% |
| `8` | 10.534 s | **0.25×** | 3.2% |

- **Fit định luật Amdahl** $S(n) = \frac{1}{s + (1 - s)/n}$ trong miền hợp lệ $s \in [0, 1]$:
  - Điểm fit gần nhất (least-squares) cho **`s = 1.000`** (`SSE = 0.8791`, trần lý thuyết $S_{\max} = 1/s = 1.00\times$).
- **Ý nghĩa của `s` và giới hạn của mô hình Amdahl cổ điển:**
  - Amdahl giả định phần tuần tự $s$ là hằng số và **bỏ qua chi phí giao tiếp/khởi tạo tăng theo $n$**. Trong thực tế chạy `spawn` trên Windows với workload ngắn (`2.66s`), thời gian khởi tạo $n$ tiến trình mới + import module + pickle/IPC tăng gần như tuyến tính theo $n$ ($\sim 1\text{s}$ cho mỗi nhóm worker thêm vào), khiến $T(n)$ phình từ `2.66s` lên `10.53s` ở `n = 8` và `S(n)` giảm đơn điệu (`1.00 → 0.92 → 0.44 → 0.25`).
  - Kết quả `s = 1.00` khẳng định: với bài toán ngắn (~2.7s), **không thể song song hóa có lãi bằng `spawn` pool ngắn hạn**; muốn giảm phần không song song được này cần dùng **pool dài hạn (pre-warmed workers)** hoặc bài toán đủ lớn để khấu hao chi phí `spawn`.

---

## 3. Sharding & So sánh Autoscaling Policy

### 3.1. Chia dữ liệu (`results/s2/shard.json`)
- **Kết quả (`n = 4` worker, `6,000` kiện hàng):**
  - Xử lý đúng 1 lần: **`6,000 / 6,000`**, `duplicates = 0`, `missing = 0`.
  - Phân bố mỗi worker: `1525`, `1447`, `1481`, `1547` kiện → **`imbalance = 1.031`** (đạt chuẩn `≤ 1.25`).
  - Thời gian tổng: `4.880 s`.
- **Hai lỗi đã xử lý trong `lab/s2/shard.py`:** Dùng hash ổn định giữa các process (`blake2b` thay cho `hash()` có `PYTHONHASHSEED` ngẫu nhiên mỗi process) và shard theo khóa phân tán đều (`parcel_id` thay cho khóa kho bị lệch tải).

### 3.2. Đối chiếu Autoscaler: `policy_cpu` vs `policy_queue`

Chạy mô phỏng cùng trace `seed = 1239`, `capacity = 8.0 tasks/s`, `cold_s = 0.289 s` (từ `results/s1.json`), `served = 1,647` tasks:

| Chỉ số | `policy_cpu` (HPA theo CPU) | `policy_queue` (Queue + Cold-start aware) | Chênh lệch |
|---|---:|---:|---|
| **`p95_wait_s`** | **126.0 s** | **1.0 s** | Giảm **126×** (đạt SLO 2.0 s) |
| **`slo_violation_rate`** | **93.75%** | **0.00%** | Giảm từ 93.75% xuống **0%** |
| **`worker_seconds`** | 210.0 | 420.0 | +210.0 (2× tài nguyên) |
| **`late_task_seconds`** | **101,220.0** | **0.0** | Triệt tiêu toàn bộ trễ quá SLO |
| **`cost`** (`worker_s + 0.2 × late`) | **20,454.0** | **420.0** | Giảm **97.95%** (48.7× rẻ hơn) |
| **`scale_changes`** | 0 | 7 | Phản ứng theo tải thực tế |

- **Vì sao `policy_cpu` thất bại hoàn toàn (`scale_changes = 0`, `cost = 20,454`)?**
  - Worker xử lý tác vụ IO-bound ngay cả khi bận 100% cũng chỉ dùng tối đa `CPU_PER_BUSY = 15%` (`cpu = 0.15`), luôn thấp hơn rất nhiều so với ngưỡng mục tiêu `target = 0.60` của HPA.
  - Khi hàng đợi tăng vọt lên tới `1,049` tasks ở `t = 69s`, `cpu` vẫn nằm phẳng ở `15%`, nên `policy_cpu` giữ nguyên `1 worker` từ đầu đến cuối, khiến gần `94%` khách hàng chờ quá SLO 2s (`p95 = 126.0s`).
- **Cách `policy_queue` giải quyết và cân bằng đánh đổi:**
  - `policy_queue` ước lượng arrival rate từ `obs.running + max(0, Δwaiting / dt)` kèm tỷ lệ xả hàng đợi `waiting / DECIDE_EVERY` và ~15% headroom (`target_util = 0.85`).
  - Tính cả `obs.ready + obs.starting` khi quyết định scale-down để **không hủy nhầm worker đang khởi động (`starting`)** khi vẫn còn backlog, kết hợp cửa sổ cooldown (`15–30s` theo `obs.cold_s`) tránh scale-down quá vội gây cold-start lặp lại.
  - Đánh đổi: tốn gấp đôi `worker_seconds` (`420` vs `210`), nhưng giữ `p95_wait = 1.0s`, **0% vi phạm SLO**, và giảm tổng chi phí `cost` từ `20,454.0` xuống còn **`420.0`**.
