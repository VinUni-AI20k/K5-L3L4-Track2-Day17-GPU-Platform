# LogiX-VN Parcel Vision Classifier (100× Scale Design)

> Thiết kế hệ thống phân loại ảnh kiện hàng theo thời gian thực dùng lại mô hình **ResNet-18 FP16** từ S1, mở rộng từ **1 băng chuyền pilot (30 req/s)** lên **100 băng chuyền tại 10 hub (`3,000 req/s` ở đỉnh)**.

---

## 1. Ứng dụng và Tải (Workload & Assumptions)

- **Người dùng & Luồng đi của 1 request:** Camera công nghiệp tại mỗi băng chuyền chụp ảnh kiện hàng (`32×32` đến `64×64` crop) và gửi qua gRPC/HTTP tới `api-ingest` → đẩy vào hàng đợi Redis Streams → `vision-gpu-infer` lấy batch ảnh, tiền xử lý trên GPU và suy luận ResNet-18 FP16 → `routing-worker` ghi nhãn phân loại ra PLC điều khiển cần gạt băng chuyền và lưu log ERP.
- **Giả định tải:**
  - `peak_rps (λ)` = **`3,000 req/s`**: Mỗi băng chuyền pilot chạy tối đa `30 kiện/giây` (tốc độ băng chuyền 1.5 m/s, khoảng cách kiện 5 cm). Mở rộng 100× tương ứng 100 băng chuyền hoạt động đồng thời giờ cao điểm flash-sale (`100 × 30 = 3,000 req/s`).
  - `peak_to_avg` = **`5×`**: Lưu lượng trung bình cả ngày là **`600 req/s`** (~51.84 triệu kiện/ngày), cao điểm gấp 5 lần vào khung giờ chốt đơn (12:00–13:00 và 20:00–22:00).
  - `slo_p95_ms` = **`200 ms`**: Từ lúc camera chụp đến khi PLC nhận lệnh gạt, kiện hàng trôi tối đa ~30 cm trên băng chuyền trước khi chạm cửa chia hướng, nên tổng độ trễ `p95` phải `≤ 200 ms`.
- **Kịch bản thay thế nếu tải thực tế gấp 3× (`9,000 req/s`):** Nếu không giới hạn lưu lượng, Redis queue vượt 200 ms chỉ sau ~0.5s. Hệ thống cho phép `Kueue` thu hồi GPU của job `offline-retrain` để nâng `ClusterQueue` từ 3 lên 6–7 T4 (hoặc bật frame-skipping 1/2 với camera phụ), đồng thời chuyển `api-ingest` sang nén JPEG/uint8 tại edge camera.

---

## 2. Nút thắt nằm ở đâu, và biết bằng cách nào? (Từ S1 & S2)

| Bước trong pipeline | Bản chất nút thắt | Bằng chứng trực tiếp từ S1 & S2 |
|---|---|---|
| 1. `api-ingest` (nhận frame, kiểm tra định dạng, đẩy queue) | **IO-bound** | Tương đồng **W3** ở S2: khi dùng `asyncio.Semaphore` (`w3/async = 0.83s`, speedup **`7.90×`**) hoặc `threads` (`8.12×`), xử lý IO đồng thời rất tốt; không được dùng `processes` ngắn hạn vì `spawn` overhead trên Windows/container làm chậm (`0.85×`). |
| 2. Tiền xử lý ảnh + Inference ResNet-18 | **GPU-bound** (nếu tính trên GPU) & **CPU-bound** (nếu để PIL trên CPU) | Ở **S1**, khi tiền xử lý bằng PIL/CPU + FP32 (`baseline`), `Self CPU time = 1.026s` > 2× `Self CUDA time = 473ms`, chỉ đạt `1,699 img/s`. Sau khi chuyển resize/normalize sang GPU bằng tensor `uint8` (giảm 4× PCIe) và bật `model.half()` + `channels_last` (`amp_fp16`), T4 đạt **`X_gpu = 22,178.26 img/s`**, `p95 = 6.24 ms` (batch 128), `T_cold = 0.289 s`. |
| 3. `routing-worker` (gửi lệnh PLC & ghi ERP DB) | **IO-bound** | Tương tự **W3** (60 ms IO): mô phỏng **S2** chứng minh tác vụ IO-bound chỉ ăn **`15% CPU`** ngay cả khi bão hòa, khiến HPA theo CPU mù hoàn toàn (`cpu_policy p95_wait = 126.0 s`, `93.75%` vi phạm SLO), trong khi `policy_queue` giữ **`p95_wait = 1.0 s`** (`0%` vi phạm). Dùng shard key ổn định (`blake2b(parcel_id)`) đạt **`imbalance = 1.031`** (`0` trùng, `0` mất). |

---

## 3. Sizing (Áp dụng Little's Law & Headroom)

Công thức chuẩn:
- Số replica ở đỉnh: $\text{replicas\_peak} = \lceil \frac{\lambda \cdot \text{share}}{X \cdot \rho} \rceil$
- Little's Law (lượng request đang xử lý đồng thời): $L = \lambda \cdot W$
- Headroom khi cold start: $H_{\text{cold}} = \lambda \cdot T_{\text{cold}}$

| Tầng | Kind | Bound | Share | `X` (req/s/replica) | `ρ` | `replicas_peak` | `replicas_min` | `W` (s) | `L = λW` (in-flight) | `T_cold` (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`api-ingest`** | Deployment | `io` | 1.0 | 1,000 | 0.70 | **5** ($\lceil 3000 / 700 \rceil$) | 2 | 0.015 | **45.0** | 3.0 |
| **`vision-gpu-infer`** | InferenceService | `gpu` | 1.0 | 2,000 *(derated từ 22,178)* | 0.70 | **3** ($\lceil 3000 / 1400 \rceil$) | 1 | 0.025 | **75.0** | 15.0 *(pod)* / 0.289 *(model)* |
| **`routing-worker`** | Deployment | `io` | 1.0 | 800 | 0.75 | **5** ($\lceil 3000 / 600 \rceil$) | 2 | 0.060 | **180.0** | 2.0 |

- **Giải thích vì sao `X` của `vision-gpu-infer` đặt `2,000 req/s` (thấp hơn `22,178 img/s` ở S1):**
  - `22,178 img/s` trong `results/s1.json` đo vòng lặp tensor đã nằm sẵn trên host memory với batch cố định `128`. Trong production online phải gánh thêm gRPC serialization, gom dynamic batching (`max_wait = 8–10 ms`, `batch = 32–64` để tổng `p95` toàn chuỗi `≤ 200 ms`), và giữ biên an toàn tail latency. Derate xuống `2,000 req/s/T4` ở `ρ = 0.70` giúp tổng công suất đỉnh 3 T4 đạt `6,000 req/s` (dư `30%` headroom chống burst), trong khi **tổng thời gian xử lý kỳ vọng** chỉ `15 + 25 + 60 = 100 ms`, còn dư ~100 ms biên an toàn cho network & queue trước ngưỡng SLO `200 ms`.
- **Headroom `λ · T_cold`:**
  - Ở cấp model warmup từ S1 (`T_cold = 0.289 s`): cần buffer `3,000 × 0.289 = 867` request.
  - Ở cấp Pod Kubernetes thực tế (`T_cold = 15.0 s` gồm pull/mount container + khởi tạo PyTorch CUDA context + load weights): một bước nhảy tải 3,000 req/s tạo ra `3,000 × 15 = 45,000` request trong lúc pod mới khởi động. Vì vậy không thể scale từ 0; phải giữ `replicas_min = 1` (tương ứng `2,000 req/s` sẵn sàng cho `avg = 600 req/s`) và kích hoạt scale-out sớm khi `queue_depth > 150` kết hợp `cooldown = 30 s`.
- *(Ghi chú LLM VRAM: Ứng dụng dùng ResNet-18 ~11.7M params ≈ 23 MB FP16, không dùng LLM autoregressive nên không có KV cache; activation batch 128 chiếm < 300 MB trên 15 GB VRAM của T4).*

---

## 4. Kiến trúc Hệ thống

```mermaid
flowchart LR
  CAM["100 Hub Cameras<br/>(600 avg / 3000 peak req/s)"] --> ING["api-ingest (Deployment)<br/>2..5 pods · async IO<br/>signal: concurrency"]
  ING --> RQ["Redis Streams Queue<br/>(sharded by blake2b(parcel_id))"]
  RQ --> GPU["vision-gpu-infer (InferenceService)<br/>1..3 pods · 1x T4 FP16<br/>signal: KEDA queue_depth"]
  GPU --> PQ["Dispatch Stream"]
  PQ --> RT["routing-worker (Deployment)<br/>2..5 pods · async/IO<br/>signal: queue_depth"]
  RT --> PLC["Hub PLC Diverters + ERP DB<br/>(60 ms IO)"]
```

- **Vì sao dùng `queue_depth` / `concurrency` thay vì CPU HPA?**
  - Như đã chứng minh ở S2, `api-ingest` và `routing-worker` là IO-bound (CPU giữ mức ~15% dù hàng đợi tăng lên 1,049 tasks), còn `vision-gpu-infer` chạy kernel trên GPU nên CPU gần như nhàn rỗi. Dùng CPU HPA sẽ khiến hệ thống **không bao giờ scale** (`scale_changes = 0`). Thay vào đó, KEDA đọc `redis_stream_lag` / `queue_depth` để scale chính xác theo backlog.

---

## 5. GPU: Loại nào, bao nhiêu, chia sẻ thế nào?

- **Lựa chọn GPU:** **3× NVIDIA Tesla T4** (kiến trúc Turing `sm_75`, 15,360 MiB VRAM), khớp trực tiếp phần cứng đã benchmark ở S1 (`amp_fp16` chạy Tensor Cores FP16 đạt 22,178 img/s).
- **Chế độ chia sẻ — `dedicated` (1 GPU nguyên vẹn / replica):**
  - Không dùng **MIG** vì Tesla T4 (`sm_75`) không hỗ trợ phần cứng MIG (chỉ có từ Ampere A100/A30 trở lên).
  - Không dùng **time-slicing / MPS** cho production sorting vì chia sẻ SM giữa nhiều pod tạo contention và làm vọt tail latency `p95`, dễ phá vỡ SLO `200 ms` của băng chuyền vật lý.
- **Chia sẻ đa team bằng Kueue (`03-kueue-quota.yaml`):**
  - `ClusterQueue` quản lý tổng `3` Tesla T4.
  - `LocalQueue` `prod-sorting` có **guaranteed quota** (ưu tiên cao nhất, luôn giữ tối thiểu 1 GPU và được quyền đòi lại tới 3 GPU ở giờ cao điểm).
  - `LocalQueue` `offline-retrain` (team ML dùng để fine-tune model ban đêm từ ảnh lỗi) chạy với mức ưu tiên thấp hơn và cơ chế **preemption** (`reclaimWithinCohort: Any`) — tận dụng 2 GPU nhàn rỗi ngoài giờ cao điểm, tự động bị thu hồi khi `prod-sorting` cần scale-out.

---

## 6. Manifests Kubernetes (`submission/s3/manifests/`)

3 file YAML hợp lệ (đã kiểm qua `python run.py s3 check`):
1. [01-vision-gpu-deployment.yaml](manifests/01-vision-gpu-deployment.yaml): `Deployment` + `Service` cho `vision-gpu-infer`, yêu cầu `nvidia.com/gpu: 1` (số nguyên), gắn `startupProbe` + `readinessProbe` (`/readyz` chỉ trả `200 OK` sau khi load xong checkpoint FP16 và chạy warmup batch đầu tiên) + `livenessProbe`.
2. [02-keda-queue-scaler.yaml](manifests/02-keda-queue-scaler.yaml): `ScaledObject` của KEDA kích hoạt theo `queue_depth` (Redis Streams lag/length), giới hạn `minReplicaCount: 1`, `maxReplicaCount: 3`, `cooldownPeriod: 30`, kèm `PodDisruptionBudget` (`minAvailable: 1`).
3. [03-kueue-quota.yaml](manifests/03-kueue-quota.yaml): `ResourceFlavor` (`tesla-t4`), `ClusterQueue` (`nvidia.com/gpu: 3`) và hai `LocalQueue` phân tách quota giữa `prod-sorting` (ưu tiên) và `offline-retrain` (preemptible).

---

## 7. Khi nó hỏng (App-specific Failure Modes)

| Tình huống hỏng riêng của LogiX-VN | Phát hiện (Metric / Alert) | Phản ứng (Tự động & Fallback) |
|---|---|---|
| **1. Bão đơn flash-sale / xả dồn kiện sau kẹt băng chuyền (`> 3,000 req/s`)** | `redis_stream_lag_ms > 80 ms` hoặc `queue_depth > 150` liên tục 10s | KEDA scale-out ngay lên 3 pod GPU (dùng headroom 70%); tăng dynamic batch wait lên 12 ms để tăng thông lượng; tạm tắt lưu snapshot audit ảnh phụ. |
| **2. Pod GPU mới bật bị nghẽn cold-start (`T_cold = 15s` pod / `0.289s` model) gây timeout khi nhận traffic sớm** | `/readyz` trả `503` khi chưa warmup xong; `pod_not_ready_duration > 20s` | Kubernetes EndpointSlice giữ traffic ở lại các pod Ready thông qua `readinessProbe` + `startupProbe`; giữ `replicas_min = 1` và `cooldownPeriod = 30s` tránh bật/tắt liên tục. |
| **3. PLC băng chuyền / ERP DB chậm (`60 ms → 500 ms`), làm nghẽn `routing-worker` dù CPU đứng yên ~15%** | `routing_worker_queue_wait_p95_ms > 100 ms` hoặc `plc_write_timeout_rate > 1%` (không nhìn CPU) | Scale `routing-worker` theo `queue_depth` (dùng `asyncio.Semaphore` để tăng concurrency IO); kích hoạt circuit-breaker chuyển kiện quá hạn sang máng dự phòng tại hub. |
| **4. Camera bẩn/lỗi truyền frame hoặc FP16 sinh `NaN` logits / confidence `< 0.50` gây gạt nhầm máng** | `infer_nan_logits_total > 0` hoặc `low_confidence_rate > 2%` trong 1 phút | `api-ingest` lọc ảnh hỏng ngay đầu vào; kiện có confidence thấp bị gạt sang máng kiểm tra thủ công; tự động chuyển nhánh suy luận sang FP32 dự phòng nếu phát hiện `NaN > 0`. |

---

## 8. Chi phí & Phương án rẻ hơn

- **Đơn giá tham khảo:** Tesla T4 on-demand (`g4dn.xlarge` AWS): **`$0.526 / GPU-giờ`**.
- **Chi phí vận hành theo ngày:**
  - **Mức tối thiểu (`replicas_min = 1`, 24h):** `1 × 24 = 24.0 GPU-giờ/ngày` → **`$12.62 / ngày`**.
  - **Mức đỉnh giả định full 24h (`replicas_peak = 3`):** `3 × 24 = 72.0 GPU-giờ/ngày` → **`$37.87 / ngày`**.
  - **Thực tế theo tải trung bình (`600 req/s`, peak 4h/ngày cần 3 T4, 20h còn lại chạy 1 T4):** `(3 × 4) + (1 × 20) = 32.0 GPU-giờ/ngày` → **`$16.83 / ngày`**.
  - **Chi phí trên mỗi 1,000 request:** Với `600 req/s × 86,400s = 51,840,000 req/ngày` → `$16.83 / 51,840` ≈ **`$0.00033 / 1,000 requests`** (~0.00033 USD).
- **Phương án rẻ hơn & cái giá phải trả:**
  - **Dùng Spot T4 (`~$0.16 / GPU-giờ`, rẻ hơn ~70%) cho 2 replica scale-out (`replicas 2 & 3`) + giữ 1 replica On-Demand làm nền:** Giảm chi phí ngày xuống còn `~$13.8 / ngày` (`~$0.00027 / 1k req`).
  - **Cái giá phải trả:** Spot instance có thể bị cloud thu hồi trước 2 phút (`spot interruption notice`), buộc hệ thống phải kích hoạt sớm pod dự phòng hoặc chấp nhận độ trễ tăng tạm thời trong `15s` pod cold start nếu hai sự kiện trùng đúng giờ flash-sale.
  - **Hoặc dùng TensorRT INT8 trên GPU thế hệ mới (1× L4) / ONNX CPU cho giờ thấp điểm:** Cắt giảm thêm chi phí GPU ngoài giờ cao điểm, đánh đổi bằng công sức calibration INT8 và kiểm tra lại `agreement >= 0.98` so với baseline FP32.
