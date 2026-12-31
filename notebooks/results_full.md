# Kết quả chạy full

Tổng hợp từ các file JSON trong `experiments/results/` trên Drive, chạy ngày 30–31/12/2026 ở commit `4eb6822`.
Trong các bảng PSR, mỗi ô ghi **đo được / bài báo** (%). Kết quả subset nằm ở [`results_subset.md`](results_subset.md).

## 1. Phạm vi

| Mục | Giá trị |
|---|---|
| Dữ liệu | CelebA-HQ 307 người / 1.215 ảnh; VGGFace2 300 người / 1.500 ảnh |
| Đã có kết quả | E1, E3 (mỗi người một khóa), E4 |
| Chưa có kết quả full | E3 chung một khóa, E5–E11 |
| GPU | A100-SXM4-40GB |
| Phần mềm, tham số, seed | Giống bản subset |
| Thời gian bảo vệ, khóa 1 | CelebA-HQ 3 giờ 32 phút; VGGFace2 4 giờ 24 phút |
| VRAM đỉnh | CelebA-HQ 11,8 GB; VGGFace2 10,0 GB |
| Ảnh không phát hiện được mặt khi đánh giá | CelebA-HQ 0; VGGFace2 5/1.500 ảnh gốc, 0 ảnh bảo vệ |

## 2. Kết quả

### E1 – PSR giữa ảnh bảo vệ và ảnh gốc (Tab. 1)

| Bộ dữ liệu | FMR | IRSE50 | IR152 | FaceNet | MobileFace |
|---|---|---|---|---|---|
| CelebA-HQ | 0.1% | 100.00 / 78.68 | 99.84 / 95.47 | 99.92 / 99.51 | 99.92 / 46.83 |
| CelebA-HQ | 0.01% | 100.00 / 65.58 | 100.00 / 84.28 | 100.00 / 97.28 | 100.00 / 29.14 |
| CelebA-HQ | 0.001% | 100.00 / 61.62 | 100.00 / 65.68 | 100.00 / 91.60 | 100.00 / 24.85 |
| VGGFace2 | 0.1% | 100.00 / 98.61 | 99.80 / 99.07 | 99.60 / 98.15 | 99.93 / 93.52 |
| VGGFace2 | 0.01% | 100.00 / 96.76 | 100.00 / 97.69 | 100.00 / 95.37 | 100.00 / 85.19 |
| VGGFace2 | 0.001% | 100.00 / 90.67 | 100.00 / 92.06 | 100.00 / 88.81 | 100.00 / 74.09 |

Trung bình 8 cột: FMR 0.1%: 99.88 / 88.73; FMR 0.01%: 100.00 / 81.41; FMR 0.001%: 100.00 / 73.67.

PSR cao hơn bài báo ở mọi ô, giống subset, và chưa rõ nguyên nhân. PSR của bài giảm khi FMR nhỏ đi, ngược với định nghĩa;
xem mục 3 của `results_subset.md` trước khi so số.

### E3 – Nhận dạng trong miền ảnh bảo vệ (Tab. 5)

Mỗi ô ghi EER (%) / AUC. Bài báo không nêu mô hình nhận dạng.

| Bộ dữ liệu | Ảnh | IRSE50 | IR152 | FaceNet | MobileFace | Bài báo |
|---|---|---|---|---|---|---|
| CelebA-HQ | Gốc | 1.74 / 0.997 | 1.02 / 0.996 | 2.16 / 0.995 | 3.23 / 0.993 | 2.7 / 0.990 |
| CelebA-HQ | Bảo vệ, mỗi người một khóa | 0.13 / 1.000 | 0.59 / 1.000 | 0.45 / 1.000 | 0.41 / 1.000 | 1.9 / 0.997 |
| VGGFace2 | Gốc | 6.83 / 0.974 | 7.30 / 0.968 | 6.43 / 0.976 | 8.93 / 0.965 | 7.4 / 0.964 |
| VGGFace2 | Bảo vệ, mỗi người một khóa | 0.47 / 1.000 | 1.77 / 0.999 | 1.99 / 0.998 | 1.22 / 0.999 | 5.9 / 0.975 |

- EER của ảnh gốc gần với bài báo ở cả hai bộ.
- Ảnh bảo vệ có EER thấp hơn ảnh gốc, cùng xu hướng với bài báo. Mỗi người có một khóa riêng nên khóa cũng giúp phân biệt
  người. Bản full chưa đo kịch bản chung một khóa; trên subset, kịch bản này có EER cao hơn khóa riêng ở mọi mô hình.

### E4 – FID

| Bộ dữ liệu | Full | Subset |
|---|---|---|
| CelebA-HQ | 56.52 | 96.06 |
| VGGFace2 | 99.76 | 192.84 |

Bài báo: 37.73, không nêu bộ dữ liệu và công cụ tính. FID phụ thuộc số ảnh, nên không so trực tiếp full với subset.

## 3. Hạn chế

- Mỗi thực nghiệm mới chạy một lần, với một khóa.
- `irse50` trùng trọng số ArcFace trong hàm loss nên không phải đánh giá black-box.
- FaceNet dùng trọng số huấn luyện trên VGGFace2, nên số của nó trên bộ này có thể bị ảnh hưởng.
- PSR và EER tốt hơn số trong bài **không** có nghĩa là bản tái lập tốt hơn: bài không nêu tập chọn ngưỡng và mô hình
  nhận dạng dùng cho EER.
