# LAB 17 · Từ một GPU đến một cụm

> **AI20K · GĐ2 Track 2 · N17 AI Infrastructure & GPU Platform** · 11:00–12:45 trong buổi · nộp bài 12:45–13:00
> LogiX-VN trong bài là công ty **hư cấu**. Dịch vụ dùng làm ví dụ là phân loại ảnh kiện hàng tại trạm phân loại.

Bạn sẽ đo một model trên **GPU thật**, dựng một **cụm worker** ngay trên laptop rồi để nó tự scale, và cuối cùng **thiết kế cách scale một ứng dụng AI do bạn chọn**. Số đo ở phần trước là đầu vào của phần sau.

```mermaid
flowchart LR
  subgraph S1["① Một GPU · Colab / Kaggle / local · 40′"]
    A1[baseline chậm có chủ đích] --> A2[profile: gọi tên nút thắt] --> A3[sửa 1 thứ · đo lại]
    A3 -->|lặp| A2
  end
  subgraph S2["② Một cụm trên laptop · CPU là đủ · 40′"]
    B1[1 process] --> B2[threads] --> B3[processes] --> B4[async] --> B5[worker cluster + shard] --> B6[autoscaler]
  end
  subgraph S3["③ Scale ứng dụng CỦA BẠN · chủ đề tự do · 20′"]
    C1[ứng dụng + tải] --> C2[nút thắt] --> C3[sizing] --> C4[kiến trúc · GPU · manifest] --> C5[hỏng thế nào · tốn bao nhiêu]
  end
  S1 -- "results/s1.json<br/>X img/s · p95 · T_cold" --> S2
  S1 -- X_gpu, T_cold --> S3
  S2 -- "results/s2.json<br/>scaling · policy" --> S3
```

## Bản đồ

| | ① Một GPU | ② Một cụm trên laptop | ③ Scale ứng dụng của bạn |
|---|---|---|---|
| **Chạy ở đâu** | Colab · Kaggle · GPU local. **Bắt buộc có GPU** | macOS · Linux · Windows. Chỉ cần CPU | Ở đâu cũng được |
| **Bạn sửa** | `lab/s1/pipeline.py` | `lab/s2/executors.py` · `demo_spawn.py` · `shard.py` · `policy.py` | `submission/s3/` |
| **Đọc** | [docs/s1-gpu.md](docs/s1-gpu.md) | [docs/s2-cluster.md](docs/s2-cluster.md) | [docs/s3-design.md](docs/s3-design.md) |
| **Câu hỏi cốt lõi** | Thời gian thực sự đi đâu? | Thêm "người làm" có nhanh hơn không, và vì sao? | Nếu có 100× người dùng thì làm thế nào? |
| **Thử thách** | [YOLOX-tiny](docs/yolox-challenge.md): tự dựng môi trường, rồi tối ưu | gloo all-reduce · Ray · Python 3.14t | Nhiều tầng · multi-region · so 2 kiến trúc |

Mở **[guide/index.html](guide/index.html)** trong trình duyệt để xem bản hướng dẫn trực quan: sơ đồ tương tác, mô phỏng và gợi ý theo từng mức.

[![Hướng dẫn trực quan LAB 17: ba phần và số liệu chuyền giữa chúng](guide/img/cover.png)](guide/index.html)

| ① Thời gian một step đi đâu | ② Autoscaler: theo CPU hay theo việc chờ |
|---|---|
| ![Mô hình đồ chơi: CPU chuẩn bị, PCIe, GPU tính](guide/img/s1-bottleneck.png) | ![Hàng đợi và số worker của hai policy](guide/img/s2-autoscaler.png) |
| **② Chia dữ liệu: hai lỗi** (giao diện tối) | **③ Máy tính sizing, copy ra YAML** |
| ![Mô phỏng chia 6,000 kiện cho 4 process](guide/img/s2-shard-dark.png) | ![Máy tính replicas, L = λW, chi phí](guide/img/s3-sizing.png) |

Hướng dẫn chạy offline, không cần cài gì. Phím ← → để lật trang, chọn **Mức 1 / 2 / 3** ở cột trái để mở thêm gợi ý, ☾ để đổi giao diện tối. Trên điện thoại, các trang xếp thành cột dọc.

## Bắt đầu

```bash
# trước buổi (15–20′) — xem SETUP.md
python run.py check env        # trên Colab/Kaggle: GPU, driver, CUDA, torch
python run.py s1 data          # 10k ảnh, ~30 MB
python run.py check local      # trên laptop: Python, spawn, cổng IO

# trong buổi
python run.py status           # đang ở đâu
python run.py s1 bench --tag baseline
python run.py s2 matrix
python run.py s3 check
python run.py grade            # ước tính điểm phần script
```

## Ba mức cho mỗi phần

| | Mức 1 · ai cũng xong | Mức 2 · phần lõi | Mức 3 · thử thách |
|---|---|---|---|
| ① | Đo baseline, sửa 3 thứ dựa trên hint, đọc stack | Profile trước, sửa theo nút thắt, giải thích một bước không giúp gì | YOLOX, ONNX/TensorRT, cold start do compile |
| ② | Chạy matrix, điền bảng dự đoán | Sửa spawn/pickle/shard, viết `policy_queue` | gloo all-reduce, Ray, free-threaded Python |
| ③ | Ứng dụng + tải + sizing + chi phí | Đủ 8 câu hỏi, manifest hợp lệ, dẫn số từ ①② | Kiến trúc nhiều tầng, so 2 phương án |

Gợi ý trong `docs/` mở ra theo từng lớp. Mở gợi ý đầu tiên trước, chỉ mở gợi ý tiếp theo khi thật sự kẹt.

## Vì sao bài này khó làm hộ, kể cả với AI

Bạn có thể dùng AI để hỏi và để đọc lỗi. Nhưng điểm của bài nằm ở những thứ chỉ bạn mới có:

- **Số đo trên máy của bạn.** Kết quả mang dấu vân tay thiết bị và raw timing từng vòng. Grader kiểm tính nhất quán, ví dụ throughput phải khớp với latency × batch.
- **Dự đoán trước khi đo.** File dự đoán phải lưu trước khi chạy matrix, và grader xem thời điểm lưu.
- **Lỗi cài sẵn chỉ lộ ra khi chạy.** Đọc code thì trông đúng, chạy trên một số OS mới thấy sai.
- **Seed ẩn.** Policy autoscale của bạn được chấm lại trên traffic bạn chưa từng thấy.
- **Thiết kế của chính bạn.** TA hỏi vấn đáp 2 phút về **một con số bất kỳ** trong bài nộp.

Xem [RULES.md](RULES.md) và [RUBRIC.md](RUBRIC.md).

## Cấu trúc

```
run.py                 một lệnh cho mọi thứ
lab/s1/                pipeline.py (bạn sửa) · bench.py (frozen) · prepare_data.py
lab/s2/                workloads · executors (sửa) · demo_spawn (sửa) · shard (sửa) · policy (sửa)
                       measure · cluster · sim · trace · iosrv  (frozen)
lab/s3/check.py        kiểm tính nhất quán của thiết kế (frozen)
templates/             predictions.yaml · design.yaml · DESIGN.md
grader/                evaluate.py · thresholds.py · reference_costs.json
guide/index.html       hướng dẫn trực quan (mở bằng trình duyệt)
docs/                  một trang cho mỗi phần, gợi ý theo lớp
notebooks/             s1_colab.ipynb
```
