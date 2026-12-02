# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Vũ Trọng Quang
- **MSSV:** `2A202603535` (đã khai báo tại [submission/student.txt](../../submission/student.txt))
- **Lớp:** `[TODO: điền lớp của bạn]`
- **Email:** `[TODO: điền email của bạn]`
- **Link repo bài nộp:** https://github.com/Quangvu256/K5-L3L4-Track-DAY17-VuTrongQuang-2A202603535-GPU-Platform (nhánh `s1-kaggle`)
- **Ngày học Day17 theo lịch lớp:** `[TODO: điền ngày học theo lịch lớp]`
- **Môi trường S1 và laptop S2:**
  - **S1 (GPU):** Kaggle Notebook — NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM), Driver `580.178.04`, CUDA `13.0`, cuDNN `92700`, PyTorch `2.11.0+cu130`, Python `3.13.16` ([results/env.json](../../results/env.json)).
  - **S2 (Laptop):** Windows 11 (`AMD64`, `cpu_count = 16`), Python `3.14.7`, `spawn` & IO server đạt ([results/local.json](../../results/local.json)).
- **Nguồn S1:** Số đo thực tế trên GPU NVIDIA Tesla T4 (`valid: true`), **không dùng fixture dự phòng**.

---

## 2. Tóm tắt cách làm

1. **CP1 (Chuẩn bị):** Khai báo `2A202603535` trong `submission/student.txt`, kiểm tra môi trường local (`local.json`) và Kaggle T4 (`env.json`), tạo dữ liệu `cifar10k.npz`.
2. **CP2 / S1 (1 GPU):** Chạy `baseline` + profiler trước khi sửa `lab/s1/pipeline.py`, xác định nút thắt CPU launch/PIL/FP32, thử lần lượt 4 tag (`batch128`, `workers8_bad` — thí nghiệm âm tính, `gpu_preproc`, `amp_fp16`) và export `amp_fp16` (`results/s1.json`).
3. **CP3–CP4 / S2 (Cụm worker):** Commit dự đoán cho `n_workers = 8` trước khi đo matrix (`3c4548d`); sửa `demo_spawn.py`, `executors.py`, `shard.py`, viết `policy_queue` trong `lab/s2/policy.py`; đo matrix 12/12 ô, scaling Amdahl W1, sharding và mô phỏng autoscaler (`7acc1be`).
4. **CP5 / S3 (Thiết kế scale 100×):** Thiết kế hệ thống **LogiX-VN Parcel Vision Classifier** phục vụ `3,000 req/s` ở đỉnh (`slo_p95_ms = 200`), sizing 3 tầng theo Little's Law và số liệu đo từ S1/S2, viết 3 manifest Kubernetes (Deployment + KEDA + Kueue) và tự kiểm đạt `22/22` checks.
- **Trạng thái hoàn thành:** Đạt **14/14** checkpoint trên `python run.py status` và **67/67** điểm script tự kiểm trên `python run.py grade`.

---

## 3. Kết quả và bằng chứng

### S1 — GPU
- **Tài liệu:** [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), [results/s1.json](../../results/s1.json), [lab/s1/pipeline.py](../../lab/s1/pipeline.py) (commit `37158d6`).
- **Raw profile & benchmark:**
  - Profile baseline: [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json) (`data_wait_ms = 6.06 ms`, `compute_ms = 16.24 ms`, `Self CPU = 1.026s` > 2× `Self CUDA = 473.092ms`).
  - Baseline: [bench_baseline.json](../../results/s1/bench_baseline.json) (`train 710.4 img/s`, `infer 1698.9 img/s`, `p95 4.43 ms`, `cold 0.18 s`).
  - Tag 1 (`batch128`): [bench_batch128.json](../../results/s1/bench_batch128.json) (`train 1562.1 img/s`, `infer 2569.6 img/s`, `p95 11.08 ms`).
  - Tag 2 (`workers8_bad` — **thay đổi không giúp ích**): [bench_workers8_bad.json](../../results/s1/bench_workers8_bad.json) (`NUM_WORKERS=8` vượt `4` vCPU Kaggle khiến PyTorch cảnh báo, `infer` tụt xuống `2547.6 img/s`, `p95` vọt `+135%` lên `26.04 ms`, `cold` tăng `+152%` lên `0.53 s`).
  - Tag 3 (`gpu_preproc`): [bench_gpu_preproc.json](../../results/s1/bench_gpu_preproc.json) (`train 1720.5 img/s`, `infer 5775.4 img/s`, `agreement 0.9965`).
  - Tag 4 (**`amp_fp16` — exported**): [bench_amp_fp16.json](../../results/s1/bench_amp_fp16.json) (`train 3979.9 img/s` — **5.60×**, `infer 22178.3 img/s` — **13.05×**, `p50 4.31 ms`, `p95 6.24 ms`, `cold 0.29 s`, `agreement 0.9980`).

### S2 — Cụm worker
- **Tài liệu:** [predictions.yaml](../../submission/s2/predictions.yaml) (commit trước khi đo: `3c4548d`), [FINDINGS.md](../../submission/s2/FINDINGS.md), [results/s2.json](../../results/s2.json) (commit kết quả: `7acc1be`).
- **Bằng chứng chi tiết:**
  - `spawn` & `executors`: [lab/s2/demo_spawn.py](../../lab/s2/demo_spawn.py), [lab/s2/executors.py](../../lab/s2/executors.py) (commit `3c7f98c`).
  - Matrix 12/12 ô (`n = 8`): [matrix.json](../../results/s2/matrix.json) (`w2/threads = 7.70×`, `w3/threads = 8.12×`, `w3/async = 7.90×`, `w1/processes = 0.40×` do overhead `spawn` trên Windows).
  - Scaling W1 (`n = 1, 2, 4, 8`): [scale_w1_processes.json](../../results/s2/scale_w1_processes.json) (`S(n): 1.00 → 0.92 → 0.44 → 0.25`, fit Amdahl $s = 1.000$).
  - Sharding (`6,000` kiện, `n = 4`): [lab/s2/shard.py](../../lab/s2/shard.py), [shard.json](../../results/s2/shard.json) (`6000/6000` xử lý 1 lần, `0` trùng, `0` mất, `imbalance = 1.031`).
  - Autoscale simulation (`seed = 1239`, `cold_s = 0.289s`): [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) (`p95_wait = 126s`, `cost = 20,454.0`) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json) (`p95_wait = 1s`, `slo_violation = 0%`, `cost = 420.0`).

### S3 — Thiết kế scale
- **Ứng dụng chọn:** **LogiX-VN Parcel Vision Classifier (100× scale, `peak_rps = 3,000`, `slo_p95_ms = 200`)**.
- **Tài liệu & Manifests:**
  - Số liệu & giao kèo sizing: [design.yaml](../../submission/s3/design.yaml)
  - Trả lời đủ 8 câu hỏi thiết kế: [DESIGN.md](../../submission/s3/DESIGN.md)
  - 3 Kubernetes manifests:
    - [01-vision-gpu-deployment.yaml](../../submission/s3/manifests/01-vision-gpu-deployment.yaml)
    - [02-keda-queue-scaler.yaml](../../submission/s3/manifests/02-keda-queue-scaler.yaml)
    - [03-kueue-quota.yaml](../../submission/s3/manifests/03-kueue-quota.yaml)

---

## 4. Quyết định kỹ thuật & Con số bảo vệ trong vấn đáp

1. **Chuyển tiền xử lý từ PIL/CPU sang GPU với tensor `uint8` + FP16 `channels_last` (S1, commit `37158d6`):**
   - Bỏ PIL resize trên CPU và chuyển `uint8` qua PCIe (giảm 4× lưu lượng) giúp `infer` tăng lên `5,775 img/s`; sau đó bật `model.half()` + `channels_last` để đánh trúng Tensor Cores `sm_75` trên T4, đưa `infer` lên **`22,178.26 img/s`** với `agreement = 0.9980`.
2. **Thiết kế `policy_queue` dựa trên tốc độ đến ước lượng & trạng thái `starting` (S2, commit `3c7f98c`):**
   - Tính `est_rate = obs.running + max(0, (obs.waiting - prev_w) / dt)`, cộng thêm tốc độ xả hàng đợi `waiting / DECIDE_EVERY` với `target_util = 0.85`, giữ không hủy các worker `starting` khi còn backlog và cooldown `15–30s`. Kết quả trên 6 seed công khai đạt chi phí chỉ bằng **`0.57× – 0.84×`** so với policy tham chiếu.
3. **Con số sẵn sàng bảo vệ khi vấn đáp — `replicas_peak = 3` (cho `vision-gpu-infer` trong `design.yaml`):**
   - **Nguồn & đơn vị:** Xuất phát từ `X_gpu_img_s = 22,178.26 img/s` trong `results/s1.json` (batch `128`, Tesla T4), derate xuống **`X = 2,000 req/s/replica`** cho môi trường online (gồm gRPC, dynamic batching `max_wait = 10 ms`, và biên an toàn latency `≤ 200 ms`), chạy ở mức tải mục tiêu `ρ = 0.70`, lưu lượng đỉnh giả định `λ = 3,000 req/s` (`load_share = 1.0`).
   - **Công thức:** $\lceil 3000 \times 1.0 / (2000 \times 0.70) \rceil = \lceil 2.14 \rceil = 3$ GPU Tesla T4.
   - **Độ nhạy:** Nếu `λ` tăng gấp đôi lên `6,000 req/s` hoặc cần giảm batch wait khiến `X` giảm còn `1,000 req/s`, số GPU tối thiểu phải tăng lên `6` T4 (tức chi phí peak tăng từ `$37.87/ngày` lên `$75.74/ngày` nếu không bật preemption từ `offline-retrain`).

---

## 5. Khó khăn và cách xử lý

1. **Nghẽn tải CIFAR-10 trên Kaggle (`53.5 kB/s`, ETA ~50 phút):**
   - *Quan sát:* `python run.py s1 data` bị bóp băng thông khi tải trực tiếp từ `cs.toronto.edu` trong lúc bật GPU quota.
   - *Xử lý:* Kéo dataset CIFAR-10 Python từ `kagglehub` (`pankrzysiu/cifar10-python`) trong ~3 giây và tạo symlink vào `data/raw/` trước khi gọi `run.py s1 data` (không đụng vào `prepare_data.py`), tạo ra `data/cifar10k.npz` hợp lệ và giữ nguyên `FROZEN.sha256`.
2. **Thí nghiệm `workers8_bad` làm chậm serving trên Kaggle:**
   - *Quan sát:* `cpu_count = 4`, tăng `NUM_WORKERS = 8` làm `infer p95` nhảy từ `11.08 ms` lên `26.04 ms` và `cold_start_s` tăng lên `0.53 s`.
   - *Xử lý:* Giữ lại số đo làm bằng chứng negative experiment trong `OPTIMISE.md`, sau đó hạ về `NUM_WORKERS = 2` kèm `pin_memory=True, persistent_workers=True` ở các tag sau.
3. **Chi phí `spawn` trên Windows khiến `processes` chậm ở `s2 matrix` & `s2 scale`:**
   - *Quan sát:* Khởi tạo 8 process mới mỗi lần gọi `ProcessPoolExecutor` mất vài giây, khiến `w1/processes` chỉ đạt `0.40×` và đường `scale` giảm dần (`1.00 → 0.25`).
   - *Xử lý:* Ghi nhận chính xác cơ chế `spawn` + import lại module vào `FINDINGS.md`, dùng `threads`/`async` cho tác vụ IO/C-ext (W2 đạt `7.70×`, W3 đạt `8.12×` / `7.90×`) và tránh tạo process pool ngắn hạn cho tác vụ nhỏ.

---

## 6. Tự đánh giá

- **Checklist CP1–CP5:** Đạt **14/14** trên `python run.py status` (`pre` 2/2, `s1` 5/5, `s2` 5/5, `s3` 2/2).
- **Consistency S3 (`python run.py s3 check`):** Đạt **22/22** checks pass.
- **Điểm tự kiểm script (`python run.py grade`):** **67/67** (phần máy chấm tự động; còn **33 điểm** do TA chấm phần thiết kế S3, báo cáo và vấn đáp + tối đa 10 điểm bonus chưa chấm).
- **Công cụ AI đã sử dụng & tự kiểm chứng:** Có sử dụng trợ lý AI để hỗ trợ viết snippet lấy CIFAR-10 từ `kagglehub`, rà soát cú pháp YAML/Python, đối chiếu công thức sizing và tổng hợp cấu trúc tài liệu; toàn bộ số đo S1/S2 (`results/env.json`, `results/s1.json`, `results/s2.json`) đều được chạy trực tiếp trên Kaggle Tesla T4 và laptop Windows, và được kiểm tra lại bằng `run.py s1 report`, `run.py s3 check`, `run.py grade`.

---

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn và rubric chính thức trong repo: [CHECKPOINTS.md](../../CHECKPOINTS.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md), [RUBRIC.md](../../RUBRIC.md).
- Dataset CIFAR-10 (Krizhevsky, 2009) tải qua Kaggle Hub mirror `pankrzysiu/cifar10-python` để tạo `data/cifar10k.npz` theo đúng logic `lab/s1/prepare_data.py`.
- Tài liệu Kubernetes KEDA `ScaledObject` (Redis Streams scaler) và Kubernetes `Kueue` (`ClusterQueue`, `LocalQueue`, preemption) cho manifests tại `submission/s3/manifests/`.
