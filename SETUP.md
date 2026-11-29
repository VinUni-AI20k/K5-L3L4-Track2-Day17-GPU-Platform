# Chuẩn bị trước buổi (15–20 phút)

| | GPU: chọn **một** | Laptop |
|---|---|---|
| Nơi chạy | **Colab**: Runtime → Change runtime type → T4 GPU · **Kaggle**: Settings → Accelerator → GPU (cần xác minh số điện thoại) · **GPU local**: NVIDIA hoặc AMD ROCm, có PyTorch | macOS · Linux · Windows, Python ≥ 3.11 |
| Lệnh | `!git clone <repo> && cd <repo> && python run.py check env && python run.py s1 data` | `pip install -r requirements.txt` → `python run.py check local` |
| Kết quả | `results/env.json` · `data/cifar10k.npz` | `results/local.json` |

Nộp `results/env.json` và `results/local.json` **tối hôm trước**, để TA biết ai chưa có GPU trước 11:00.

Notebook `notebooks/s1_colab.ipynb` đã có sẵn các ô cho ①. Kết thúc ①, tải `results/s1.json` về laptop rồi đặt vào `results/`.

Nếu không có GPU lúc 11:00: thử Kaggle, sau đó hỏi TA. Phương án cuối cùng là dùng `fixtures/s1_example.json` để làm tiếp ② và ③. Trong trường hợp này, điểm D của ① bằng 0.
