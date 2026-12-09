# StyleID Core — Hướng dẫn tiếng Việt (Disentangle-StyleID)

Thư mục này chứa mã nguồn huấn luyện, tạo Model Soup, notebook kiểm chứng Colab và web demo của công trình **Disentangle-StyleID: Dual-Branch Fusion of StyleID and Identity Features for Cross-Style Face Recognition**. Các script đánh giá 3 baseline bên ngoài (ArcFace, AdaFace, ArtFace-Fusion) và script vẽ Hình 1–5 nằm tại thư mục [`scripts/`](../scripts/).

## Kiểm chứng kết quả cuối cùng trên Colab

Mở [Kiem_Chung_Full_4Models_Colab.ipynb](03_benchmark/colab/Kiem_Chung_Full_4Models_Colab.ipynb) trên Colab, chọn GPU rồi bấm **Run all**.

Notebook tính lại từ ảnh gốc và checkpoint cho bốn cấu hình chính thức trong bài báo cuối: `StyleID` (chạy lại), `ID + Style không trực giao`, `Disentangle ID512` và `Dual-Branch 1280D` (ghép đều 50/50 cosine của StyleID 768D và Disentangle ID512, **không dùng adapter** trên cả SKSF-A và LFW).

> **Chú thích đính chính về Hard-Positive Adapter:** Trong bảng LFW của notebook và chế độ tùy chọn của web demo, biến thể lưu trữ `Dual-Branch + Hard-Positive` (adapter rank-32 trên nhánh ID512 cho riêng LFW: 98.77% TPR@1%, 97.62% Acc@0.3, 0.999262 AUROC) vẫn được giữ lại để đối chiếu lịch sử, nhưng đã được **lược bỏ khỏi bài báo cuối**. Bài báo cuối báo cáo thuần `Dual-Branch` (98.80% TPR@1%, 96.10% Acc@0.3, 0.999283 AUROC trên LFW; 94.24% TPR@1%, 97.28% Acc@0.3, 0.996774 AUROC, 88.17% Rank-1 trên SKSF-A).

SKSF-A gồm 1.072 ảnh (134 danh tính) và 1.876 cặp xác minh (134 ảnh gallery, 938 ảnh truy vấn). LFW View 2 gồm 7.701 ảnh trong 6.000 cặp, chia 10 fold. Notebook kiểm tra SHA-256 của checkpoint, ảnh SKSF-A và archive LFW.

Xem [kết quả benchmark khớp bài báo cuối](03_benchmark/result_benchmark.md), [kết quả Colab lưu trữ](00_docs/KET_QUA_COLAB.md) và [bản Word](00_docs/KET_QUA_KIEM_CHUNG_4_MODELS_COLAB.docx).

## Các tệp chính

| Tệp | Công dụng |
|---|---|
| [01_train/train_no_ortho.py](01_train/train_no_ortho.py) | Huấn luyện ID512 + style256 (mặc định `--ortho-weight 0.0`, tùy chọn `0.1`) |
| [01_train/train_a100_50.py](01_train/train_a100_50.py) | Recipe có trực giao, gộp shard `[1,2,4,5,6]` trên A100 BF16 |
| [01_train/train_shard_0_den_6.py](01_train/train_shard_0_den_6.py) | Huấn luyện nối tiếp từng shard từ 0 đến 6 |
| [02_soup/model_soup_averaging.py](02_soup/model_soup_averaging.py) | Trung bình trọng số S6 và A100 trên CPU (Model Soup 50/50) |
| [04_demo/server.py](04_demo/server.py) | Web demo so sánh StyleID (Yun et al., ACM TOG 2026) và Dual-Branch trên SKSF-A (Hình 5) và LFW View 2 |
| [MANIFEST.json](MANIFEST.json) | Danh sách tệp phát hành và mã băm SHA-256 |

## Huấn luyện và tạo Model Soup

Chạy từ thư mục `StyleID_Core` với Python 3.10+ và PyTorch phù hợp với thiết bị:

```bash
python -m pip install torch numpy transformers==4.52.0 "huggingface-hub>=0.30.0,<1.0" pillow tqdm scikit-learn
python 01_train/train_no_ortho.py --help
python 01_train/train_a100_50.py --help
python 01_train/train_shard_0_den_6.py --help
python 02_soup/model_soup_averaging.py --help
```

Chi tiết recipe và vị trí checkpoint trên Drive được ghi tại [TRAIN_VA_TRONG_SO_DRIVE.md](00_docs/TRAIN_VA_TRONG_SO_DRIVE.md).

## Chạy web demo

```bash
cd StyleID_Core
python -m pip install -r 04_demo/requirements.txt
python 04_demo/server.py
```

Mở [http://localhost:8000](http://localhost:8000). Web demo hỗ trợ chuyển đổi song ngữ **Tiếng Việt / English** (`VI | EN` ở góc trên hoặc `?lang=en` / `?lang=vi`), giao diện Sáng/Tối/Hệ thống, mặc định sử dụng cấu hình **Dual-Branch** tại ngưỡng `0.30` và cung cấp sẵn:

### Cặp mẫu SKSF-A (Xuyên phong cách · Minh họa Hình 5 bài báo)

| Mã cặp | Kịch bản |
|---|---|
| `sksf-0863` | Cùng người · ID 124 (Style 3) · Lỗi StyleID (0.077) → Dual-Branch sửa đúng (0.369) |
| `sksf-0027` | Cùng người · ID 4 (Style 7) · Lỗi StyleID (0.066) → Dual-Branch sửa đúng (0.330) |
| `sksf-0806` | Cùng người · ID 116 (Style 2) · Lỗi StyleID (0.263) → Dual-Branch sửa đúng (0.523) |
| `sksf-1599` | Khác người · ID 95 vs. 127 (Style 4) · Từ chối rõ hơn (0.013 → −0.075) |

### Cặp mẫu LFW View 2 (Ảnh chụp thực tế)

| Mã cặp | Kịch bản |
|---|---|
| `lfw-1342` | Cùng người · một ảnh đeo kính râm |
| `lfw-0557` | Khác người · cặp âm khó |
| `lfw-0000` | Cùng người · cặp dương đối chứng |

Lần đầu bấm cặp mẫu SKSF-A hoặc LFW (nếu chưa có bản cục bộ), server tự tải archive tương ứng, kiểm tra SHA-256 và giữ riêng các ảnh mẫu trong `data/sksf-demo/` và `data/lfw-demo/`. Có thể trỏ đường dẫn cục bộ qua `04_demo/.env` (xem [`.env.example`](04_demo/.env.example)).

API `POST /api/compare` nhận `preset_id` hoặc `img1_base64` + `img2_base64`, hỗ trợ các chế độ `dual` (mặc định), `raw` (`Disentangle ID512`) và tùy chọn lưu trữ `dual_hp` (chỉ áp dụng khi người dùng chủ động bật trên cặp mẫu LFW).
