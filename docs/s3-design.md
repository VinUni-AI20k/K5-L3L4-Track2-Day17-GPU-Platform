# ③ Scale ứng dụng AI của chính bạn

**20 phút trong buổi · chủ đề tự do · định dạng tự do**

Chọn **một ứng dụng AI bạn quan tâm**: project cá nhân, capstone, ý tưởng startup, hoặc một hệ thống đã gặp trong khóa. Ứng dụng đó hiện đang chạy trên máy bạn cho một người dùng. Hãy thiết kế để nó phục vụ được **100× số người**, chịu được hỏng hóc, và có chi phí mà bạn giải thích được.

Phần này không có đáp án đúng. Có thiết kế **tự nhất quán, có số liệu, có lý do**, và có thiết kế chỉ toàn khẩu hiệu.

```mermaid
mindmap
  root((ứng dụng của bạn))
    tải
      λ peak
      SLO p95
      giờ cao điểm
    nút thắt
      GPU-bound
      CPU-bound
      IO-bound
    sizing
      X · ρ
      Little L = λW
      λ · T_cold
    kiến trúc
      tầng nào
      scale theo gì
      queue ở đâu
    GPU
      loại · số lượng
      dedicated / time-slicing / MPS / MIG
      quota giữa các team
    hỏng
      phát hiện
      phản ứng
    chi phí
      GPU-giờ
      $ / 1,000 request
      phương án rẻ hơn
```

## Tám câu hỏi phải trả lời

Bạn chọn thứ tự, độ sâu và cách trình bày. Bài nộp có thể là Markdown, PDF, slide, ảnh sơ đồ vẽ tay hoặc notebook.

1. **Ứng dụng và tải.** Ai dùng ứng dụng, mỗi request đi qua những bước nào? λ peak, mức chênh giữa giờ cao điểm và trung bình, SLO là bao nhiêu? Đây là **giả định**: hãy nói vì sao bạn tin vào nó.
2. **Nút thắt.** Bước nào thuộc loại GPU-, CPU- hay IO-bound? Dẫn **ít nhất một con số từ ①** và **một từ ②**. Ví dụ: nếu tiền xử lý là Python thuần thì đường scaling ở ② nói gì về số process bạn cần?
3. **Sizing.** `replicas = ⌈λ·share / (X·ρ)⌉` cho mỗi tầng, `L = λW`, và headroom `λ·T_cold`. Nếu ứng dụng có LLM, thêm VRAM = weights + KV cache.
4. **Kiến trúc.** Vẽ ra. Mỗi tầng là Deployment, InferenceService, Job hay serverless? Scale theo tín hiệu nào, và tại sao **không** dùng CPU nếu đúng là không nên?
5. **GPU.** Loại nào, bao nhiêu cái, và vì sao chọn riêng, time-slicing, MPS hay MIG? Có nhiều team dùng chung không, và quota (Kueue) thế nào?
6. **Manifest.** 2–4 file YAML cho tầng quan trọng nhất. GPU phải là số nguyên. readinessProbe chỉ đạt khi model đã load xong.
7. **Khi nó hỏng.** Ít nhất 3 tình huống **riêng của ứng dụng này**, không phải "server down". Mỗi tình huống: phát hiện bằng metric nào, phản ứng ra sao.
8. **Chi phí.** GPU-giờ/ngày ở mức tối thiểu và ở peak, chi phí cho mỗi 1,000 request, và một phương án rẻ hơn kèm cái giá phải trả.

## Nộp

```
submission/s3/
  design.yaml        bắt buộc, theo templates/s3/design.yaml (máy kiểm các con số)
  DESIGN.*           bắt buộc, định dạng tự do (máy chỉ kiểm có tồn tại)
  manifests/*.yaml   2–4 file
```

`python run.py s3 check` chỉ kiểm tính nhất quán:

- công thức sizing có khớp với số bạn ghi không;
- số liệu có trùng với `results/s1.json` và `results/s2.json` không;
- manifest có parse được không.

Máy **không** chấm thiết kế có hay hay không, việc đó TA làm.

## TA đánh giá điều gì

| Tiêu chí | Yếu | Tốt | Xuất sắc |
|---|---|---|---|
| Giả định | Không có nguồn | Có lý do | Có kịch bản thay thế khi giả định sai |
| Nút thắt | Đoán | Dẫn đúng số từ ①② | Tự đo trên chính ứng dụng của mình |
| Đánh đổi | Một phương án | Hai phương án có so sánh | Chỉ ra điểm hòa vốn giữa chúng |
| Hỏng hóc | Chung chung | Cụ thể với ứng dụng | Có phát hiện sớm và giảm tác động |
| Trình bày | Khó theo dõi | Rõ ràng | Người ngoài đọc 2 phút là hiểu |

**Sáng tạo được cộng điểm.** Kiến trúc lạ nhưng có lý do, sơ đồ tự vẽ dễ hiểu, hay một ý tưởng tiết kiệm GPU mà người khác không nghĩ ra đều được ghi nhận. Copy một kiến trúc tham khảo mà không có số liệu của mình thì không được điểm.

## Gợi ý chủ đề

Dành cho bạn nào chưa có project:

- chatbot RAG cho tài liệu nội bộ;
- camera đếm người ở cửa hàng;
- speech-to-text cho call center;
- OCR hóa đơn cho cửa hàng nhỏ;
- recommender cho sàn thương mại điện tử;
- agent hỗ trợ lập trình cho một nhóm 50 người;
- phân loại ảnh kiện hàng của LogiX-VN (dùng lại đúng model ở ①).

<details><summary>Gợi ý · bắt đầu từ đâu</summary>

- Vẽ đường đi của **một** request trước, rồi mới nghĩ đến 100× số người.
- Tầng đắt nhất thường là tầng GPU. Hãy sizing nó trước.
- Hỏi: "Nếu 5 phút tới lượng truy cập tăng gấp 3 thì cái gì vỡ trước?"

</details>
