# S1 · GPU Stack (Kaggle Tesla T4)

## 1. Chuỗi Stack từ Phần cứng đến Framework

Dữ liệu trích xuất từ `results/env.json`:

```mermaid
flowchart TB
  FW["Framework & Python<br/>PyTorch 2.11.0+cu130 · Python 3.13.16"]
  LIB["GPU Runtime & Libraries<br/>CUDA Runtime 13.0 · cuDNN 92700"]
  DRV["Kernel / Driver<br/>NVIDIA Driver 580.178.04 · Linux 6.18.55+ (x86_64, 4 vCPU)"]
  HW["Hardware<br/>NVIDIA Tesla T4 (Turing, sm_75 / capability 7.5, 15,360 MiB VRAM)"]
  FW --> LIB --> DRV --> HW
```

| Tầng (Layer) | Thành phần trên máy đo | Vai trò |
|---|---|---|
| **Hardware** | NVIDIA Tesla T4 (`sm_75`, 15,360 MiB VRAM), 4 vCPU `x86_64` | Thực thi kernel CUDA & FP16 Tensor Cores (Turing) |
| **OS & Kernel Driver** | Linux `6.18.55+`, NVIDIA Driver `580.178.04` | Giao tiếp phần cứng GPU, quản lý context, bộ nhớ VRAM & PCIe DMA |
| **CUDA Runtime & Libraries** | CUDA Runtime `13.0`, cuDNN `92700` | Cung cấp API lập lịch kernel, stream và kernel tối ưu cho Conv2d/Winograd |
| **Framework & Python** | PyTorch `2.11.0+cu130`, Python `3.13.16` | Định nghĩa mô hình ResNet-18, autograd, DataLoader, gọi xuống CUDA/cuDNN |

---

## 2. Trả lời câu hỏi Stack

### Câu 1: Wheel PyTorch build cho CUDA mới hơn mức NVIDIA Driver hỗ trợ sẽ báo lỗi gì, và nằm ở tầng nào?
- **Lỗi gặp phải:** Chương trình thất bại khi khởi tạo CUDA context với mã lỗi **`cudaErrorInsufficientDriver`** (trong PyTorch thường văng `RuntimeError: The NVIDIA driver on your system is too old (found version ...). Please update your GPU driver...`).
- **Tầng xảy ra lỗi:** Nằm ở **ranh giới tương thích giữa CUDA Runtime (user-space trong wheel PyTorch) và NVIDIA Kernel Driver**. Driver chỉ tương thích ngược với các phiên bản CUDA Runtime cũ hơn hoặc bằng mức nó hỗ trợ, không tương thích xuôi với CUDA Runtime mới hơn (trừ khi cài thêm gói datacenter CUDA forward-compatibility).

### Câu 2: Một image chỉ build cho `sm_90` chạy trên GPU của bạn (`sm_75` — Tesla T4) sẽ ra sao?
- **Kết quả:** Chạy thất bại với lỗi **`cudaErrorNoKernelImageForDevice`** (PyTorch báo `RuntimeError: CUDA error: no kernel image is available for execution on the device`).
- **Nguyên nhân:** `sm_90` (kiến trúc Hopper) sử dụng tập lệnh SASS và tính năng PTX thế hệ mới hơn so với kiến trúc Turing `sm_75` trên Tesla T4. Driver/runtime không thể JIT-compile hay hạ cấp (downgrade) mã máy `sm_90` xuống chạy trên `sm_75`, nên cần image có fatbin chứa `sm_75` (hoặc PTX của kiến trúc `<= 75`).
