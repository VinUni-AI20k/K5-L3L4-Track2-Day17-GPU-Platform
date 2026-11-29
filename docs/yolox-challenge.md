# Thử thách · YOLOX-tiny trên runtime hôm nay

**Mức 3 · bonus tối đa +6 · làm sau khi xong core ①**

[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache-2.0) là một detector gọn và nhanh. Repo upstream không còn được cập nhật từ 2025-06, trong khi runtime Colab hiện tại đã lên Python 3.13 và PyTorch 2.11. Thêm vào đó, `requirements.txt` của YOLOX còn ghim `onnx-simplifier==0.4.10`. Vì vậy, làm cho nó chạy được đã là **một nửa bài**.

| Bước | Bằng chứng | Điểm |
|---|---|---:|
| Dựng môi trường chạy được inference YOLOX-tiny trên ảnh mẫu | `submission/yolox/SETUP-yolox.md`: lệnh đã chạy, phiên bản, từng lỗi gặp phải và cách bạn sửa. Người khác làm theo phải chạy được. | +2 |
| Baseline và tối ưu inference | Đo bằng cùng phương pháp với `bench.py` (warmup, sync, median). Bảng trước/sau cho batch, fp16 và `channels_last`, kèm **vị trí nút thắt**, vì tiền xử lý và NMS chạy trên CPU. | +2 |
| Export | Export ONNX, chạy trên ONNX Runtime GPU hoặc TensorRT. Ghi số đo và độ lệch output so với PyTorch. | +2 |

Weights và ảnh mẫu được phát kèm trong release của lab, nên bạn không cần tải từ mạng trong giờ học.

<details><summary>Gợi ý</summary>

- Đọc lỗi từ dưới lên. Gói nào bị lỗi khi **build**, gói nào bị lỗi khi **import**?
- Inference có thật sự cần mọi thứ trong `requirements.txt` không?
- `pip install -e .` không phải là cách duy nhất để dùng một repo.
- Trên Colab có khoảng 2 vCPU. Nếu GPU chỉ bận 30% thì phần còn lại của thời gian nằm ở đâu?

</details>
