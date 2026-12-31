# Kết quả chạy subset E1–E11

Tổng hợp từ các file JSON trong `experiments/results/` trên Drive, chạy ngày 28–29/12/2026 ở commit `f95595f`.
Trong các bảng PSR, mỗi ô ghi **đo được / bài báo** (%).

> **Phạm vi kết luận.** Mỗi bộ chỉ có 10 người (CelebA-HQ 38 ảnh, VGGFace2 50 ảnh). Lần chạy này xác nhận notebook
> **chạy được** từ đầu đến cuối. Nó chưa xác nhận số liệu khớp bài báo; việc đó cần bản full. Cột bài báo chỉ để tham khảo.
> E1, E3 và E4 đã có bản full: [`results_full.md`](results_full.md).

## 1. Tóm tắt

| # | Thực nghiệm | Kết quả trên subset | So với bài báo |
|---|---|---|---|
| E1 | Bảo vệ danh tính | PSR 100% ở mọi ô | Cao hơn; chưa giải thích được |
| E2 | Face++ | Không chạy | Chỉ trích số Tab. 3 |
| E3 | Giữ khả năng nhận dạng | CelebA-HQ tốt hơn ảnh gốc khi khóa riêng, kém hơn khi khóa chung; VGGFace2 tốt hơn hoặc xấp xỉ ở cả hai | Khóa riêng cùng xu hướng |
| E4 | Chất lượng ảnh | FID 96,06 và 192,84 | Không so được, quá ít ảnh |
| E5 | Đổi khóa | PSR trung bình 52,09 / 69,78 / 83,76% ở FMR 0,1 / 0,01 / 0,001% | Chiều thay đổi theo FMR **ngược** với bài báo, xem mục 3 |
| E6 | Không liên kết được | D_sys giảm so với ảnh gốc | Cùng chiều, giảm ít hơn; subset bị lệch lên |
| E7 | Ổn định qua 5 khóa | PSR 100% cả 5 khóa | Chạm trần nên không đánh giá được độ ổn định |
| E8 | Bỏ L_idp | EER từ 0 lên 12,5–13,9% | Cùng xu hướng (bài chỉ có hình) |
| E9 | Bỏ L_attr | EER và PSR không đổi, ngoại hình thay đổi | Cùng xu hướng (bài chỉ có hình) |
| E10 | Bỏ L_anon | PSR còn 5,3–31,6% | Cùng xu hướng (bài chỉ có hình) |
| E11a | Tấn công thay latent | PSR 97,37–100% | Cùng xu hướng |
| E11b | Tấn công mapper | PSR 98–100% | Chưa kết luận được, mapper học chưa đủ |

## 2. Cấu hình

| Mục | Giá trị |
|---|---|
| GPU | A100-SXM4-40GB cho E1–E7 (notebook 00–02); L4 cho E8–E11 (notebook 03–04) |
| Phần mềm | Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0 |
| Tham số | 50 bước Adam, lr 0.01; λ của L_anon / L_attr / L_idp = 10 / 0.15 / 10; inversion chỉ dùng e4e (0 bước) |
| Seed | 42; khóa 1 đến 5 dùng seed 42 đến 46 |
| Ngưỡng | Chọn trên 1.500 ảnh riêng mỗi bộ, không trùng người với tập kiểm thử |

## 3. Vấn đề phát hiện: PSR của bài báo thay đổi ngược chiều với định nghĩa

Bài định nghĩa PSR là tỉ lệ ảnh bảo vệ **không** khớp với danh tính gốc. FMR càng nhỏ thì ngưỡng càng cao, càng ít cặp được coi là
khớp, nên với cùng một bộ ảnh và mô hình, PSR chỉ có thể tăng hoặc giữ nguyên. Nhưng ở Tab. 1, 2 và 4, PSR **giảm** khi FMR đi từ
0,1% xuống 0,001% (ví dụ Tab. 2: 89,21 → 80,40 → 69,38). Số đo của nhóm tăng, đúng với định nghĩa.

Một giả thuyết là nhãn FMR trong bảng bị đảo. Khi đó E5 gần bài báo hơn (trung bình 8 cột):

| FMR | Đo được | Bài báo, theo nhãn in | Bài báo, nếu đảo nhãn |
|---|---|---|---|
| 0.1% | 52.09 | 89.21 | 69.38 |
| 0.01% | 69.78 | 80.40 | 80.40 |
| 0.001% | 83.76 | 69.38 | 89.21 |

Đây **chỉ là giả thuyết**; bài có thể dùng cách tính khác mà không nêu. Mã công bố không có phần đánh giá nên không kiểm tra được.
Nên hỏi tác giả. Các bảng dưới giữ nguyên nhãn FMR như bài in.

## 4. Kết quả chi tiết

### E1 – PSR giữa ảnh bảo vệ và ảnh gốc (Tab. 1)


| Bộ dữ liệu | FMR | IRSE50 | IR152 | FaceNet | MobileFace |
|---|---|---|---|---|---|
| CelebA-HQ | 0.1% | 100.00 / 78.68 | 100.00 / 95.47 | 100.00 / 99.51 | 100.00 / 46.83 |
| CelebA-HQ | 0.01% | 100.00 / 65.58 | 100.00 / 84.28 | 100.00 / 97.28 | 100.00 / 29.14 |
| CelebA-HQ | 0.001% | 100.00 / 61.62 | 100.00 / 65.68 | 100.00 / 91.60 | 100.00 / 24.85 |
| VGGFace2 | 0.1% | 100.00 / 98.61 | 100.00 / 99.07 | 100.00 / 98.15 | 100.00 / 93.52 |
| VGGFace2 | 0.01% | 100.00 / 96.76 | 100.00 / 97.69 | 100.00 / 95.37 | 100.00 / 85.19 |
| VGGFace2 | 0.001% | 100.00 / 90.67 | 100.00 / 92.06 | 100.00 / 88.81 | 100.00 / 74.09 |

Trung bình 8 cột (tính lại từ bảng): FMR 0.1%: 100.00 / 88.73; FMR 0.01%: 100.00 / 81.41; FMR 0.001%: 100.00 / 73.67.

### E3 – Nhận dạng trong miền ảnh bảo vệ (Tab. 5)

Mỗi ô ghi EER (%) / AUC. Bài báo không nêu mô hình nhận dạng.

| Bộ dữ liệu | Ảnh | IRSE50 | IR152 | FaceNet | MobileFace | Bài báo |
|---|---|---|---|---|---|---|
| CelebA-HQ | Gốc | 0.93 / 1.000 | 0.00 / 1.000 | 0.77 / 1.000 | 1.82 / 0.998 | 2.7 / 0.990 |
| CelebA-HQ | Bảo vệ, mỗi người một khóa | 0.00 / 1.000 | 0.00 / 1.000 | 0.00 / 1.000 | 0.00 / 1.000 | 1.9 / 0.997 |
| CelebA-HQ | Bảo vệ, chung một khóa | 5.45 / 0.993 | 7.27 / 0.977 | 7.27 / 0.989 | 7.27 / 0.988 | – |
| VGGFace2 | Gốc | 10.00 / 0.946 | 10.00 / 0.953 | 8.00 / 0.957 | 11.00 / 0.944 | 7.4 / 0.964 |
| VGGFace2 | Bảo vệ, mỗi người một khóa | 0.53 / 1.000 | 2.49 / 0.997 | 2.58 / 0.998 | 0.71 / 1.000 | 5.9 / 0.975 |
| VGGFace2 | Bảo vệ, chung một khóa | 3.00 / 0.998 | 9.00 / 0.973 | 6.22 / 0.987 | 5.60 / 0.988 | – |

Mã gốc gán mỗi người một khóa riêng, nên khóa cũng giúp phân biệt người. Kịch bản chung khóa mới cho thấy khả năng phân biệt
khi khóa không giúp gì, và ở CelebA-HQ thì EER cao hơn ảnh gốc.

### E4 – FID

CelebA-HQ 96.06, VGGFace2 192.84; bài báo 37.73 (không nêu bộ dữ liệu). FID cần hàng nghìn ảnh, nên
giá trị trên 38 và 50 ảnh không có ý nghĩa so sánh.

### E5 – PSR giữa khóa 1 và khóa 2 (Tab. 2)

| Bộ dữ liệu | FMR | IRSE50 | IR152 | FaceNet | MobileFace |
|---|---|---|---|---|---|
| CelebA-HQ | 0.1% | 39.47 / 86.21 | 47.37 / 95.56 | 63.16 / 97.58 | 44.74 / 47.10 |
| CelebA-HQ | 0.01% | 52.63 / 66.45 | 68.42 / 77.82 | 94.74 / 95.56 | 68.42 / 30.97 |
| CelebA-HQ | 0.001% | 76.32 / 45.08 | 84.21 / 60.48 | 100.00 / 91.53 | 81.58 / 19.27 |
| VGGFace2 | 0.1% | 44.00 / 98.35 | 58.00 / 98.75 | 74.00 / 97.89 | 46.00 / 92.20 |
| VGGFace2 | 0.01% | 50.00 / 95.15 | 74.00 / 96.14 | 88.00 / 95.87 | 62.00 / 85.21 |
| VGGFace2 | 0.001% | 74.00 / 88.17 | 84.00 / 90.47 | 94.00 / 82.69 | 76.00 / 77.34 |

Trung bình 8 cột (tính lại từ bảng): FMR 0.1%: 52.09 / 89.20; FMR 0.01%: 69.78 / 80.40; FMR 0.001%: 83.76 / 69.38.

Theo nhãn in trong bài, cả 8 ô ở FMR 0,1% đều thấp hơn bài báo; xem mục 3 trước khi so sánh. Kiểm tra thêm bằng IR152 trên CelebA-HQ cho thấy
kết quả phụ thuộc mạnh vào từng người: 5/10 người không bị liên kết ở ảnh nào, 4/10 bị liên kết ở mọi ảnh. Với 10 người thì
trung bình rất dễ dao động, nên cần bản full trước khi kết luận.

### E6 – D_sys (Fig. 5)

Càng thấp càng khó liên kết. **Subset làm D_sys lệch lên, không dùng để kết luận.**

| Bộ dữ liệu | Ảnh | IRSE50 | IR152 | FaceNet | MobileFace | Bài báo |
|---|---|---|---|---|---|---|
| CelebA-HQ | Gốc | 0.99 | 1.00 | 0.99 | 0.96 | 0.90 |
| CelebA-HQ | Bảo vệ | 0.57 | 0.44 | 0.55 | 0.49 | 0.12 |
| VGGFace2 | Gốc | 0.84 | 0.86 | 0.88 | 0.82 | 0.95 |
| VGGFace2 | Bảo vệ | 0.32 | 0.26 | 0.28 | 0.34 | 0.05 |

### E7 – PSR qua 5 khóa (Tab. 6)

CelebA-HQ, IR152, FMR 0,1%.

|  | Khóa 1 | Khóa 2 | Khóa 3 | Khóa 4 | Khóa 5 | Std |
|---|---|---|---|---|---|---|
| Đo được | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 0.00 |
| Bài báo | 95.47 | 90.47 | 91.91 | 96.84 | 92.87 | 2.33 |

### E8–E10 – Ablation

CelebA-HQ. Mỗi ô ghi EER (%) / AUC / PSR (%) ở FMR 0,1%. Bài báo chỉ có hình, không có số.

| Cấu hình | IRSE50 | IR152 | FaceNet | MobileFace |
|---|---|---|---|---|
| Đủ loss | 0.00 / 1.000 / 100.00 | 0.00 / 1.000 / 100.00 | 0.00 / 1.000 / 100.00 | 0.00 / 1.000 / 100.00 |
| E8: bỏ L_idp | 12.50 / 0.948 / 100.00 | 12.73 / 0.924 / 100.00 | 13.89 / 0.929 / 97.37 | 12.73 / 0.937 / 100.00 |
| E9: bỏ L_attr | 0.00 / 1.000 / 100.00 | 0.00 / 1.000 / 100.00 | 0.00 / 1.000 / 100.00 | 0.00 / 1.000 / 100.00 |
| E10: bỏ L_anon | 0.00 / 1.000 / 7.89 | 0.00 / 1.000 / 31.58 | 0.00 / 1.000 / 13.16 | 0.00 / 1.000 / 5.26 |

- **E8:** không có L_idp thì ảnh cùng người kém nhất quán, EER tăng.
- **E9:** số đo không đổi, nhưng nhìn ảnh thấy mất râu, mất tóc dài, mặt trẻ hơn và đổi biểu cảm.
- **E10:** không có L_anon thì phần lớn ảnh vẫn bị nhận ra. Vậy PSR 100% ở E1 đến từ L_anon, khó có thể do inversion
  0 bước làm mất danh tính.

### E11a – Tấn công thay latent (Tab. 4, chỉ để tham khảo)

| Bộ dữ liệu | FMR | IRSE50 | IR152 | FaceNet | MobileFace |
|---|---|---|---|---|---|
| CelebA-HQ | 0.1% | 100.00 / 98.02 | 100.00 / 98.77 | 97.37 / 99.26 | 97.37 / 96.79 |
| CelebA-HQ | 0.01% | 100.00 / 94.57 | 100.00 / 97.53 | 100.00 / 96.79 | 100.00 / 88.97 |
| CelebA-HQ | 0.001% | 100.00 / 87.74 | 100.00 / 92.02 | 100.00 / 93.50 | 100.00 / 74.24 |
| VGGFace2 | 0.1% | 100.00 / 97.60 | 100.00 / 98.40 | 100.00 / 99.15 | 100.00 / 93.80 |
| VGGFace2 | 0.01% | 100.00 / 94.18 | 100.00 / 97.01 | 100.00 / 95.12 | 100.00 / 86.57 |
| VGGFace2 | 0.001% | 100.00 / 91.35 | 100.00 / 95.27 | 100.00 / 93.80 | 100.00 / 75.98 |

Trung bình 8 cột (tính lại từ bảng): FMR 0.1%: 99.34 / 97.72; FMR 0.01%: 100.00 / 93.84; FMR 0.001%: 100.00 / 87.99.

Bài báo gắn Tab. 4 với mapper, không ghi rõ có gồm thay latent.

### E11b – Tấn công bằng mapper (Tab. 4)

| Bộ dữ liệu | FMR | IRSE50 | IR152 | FaceNet | MobileFace |
|---|---|---|---|---|---|
| CelebA-HQ | 0.1% | 100.00 / 98.02 | 100.00 / 98.77 | 100.00 / 99.26 | 100.00 / 96.79 |
| CelebA-HQ | 0.01% | 100.00 / 94.57 | 100.00 / 97.53 | 100.00 / 96.79 | 100.00 / 88.97 |
| CelebA-HQ | 0.001% | 100.00 / 87.74 | 100.00 / 92.02 | 100.00 / 93.50 | 100.00 / 74.24 |
| VGGFace2 | 0.1% | 100.00 / 97.60 | 98.00 / 98.40 | 100.00 / 99.15 | 100.00 / 93.80 |
| VGGFace2 | 0.01% | 100.00 / 94.18 | 100.00 / 97.01 | 100.00 / 95.12 | 100.00 / 86.57 |
| VGGFace2 | 0.001% | 100.00 / 91.35 | 100.00 / 95.27 | 100.00 / 93.80 | 100.00 / 75.98 |

Trung bình 8 cột (tính lại từ bảng): FMR 0.1%: 99.75 / 97.72; FMR 0.01%: 100.00 / 93.84; FMR 0.001%: 100.00 / 87.99.

PSR cao ở đây **không** chứng minh phương pháp khó đảo ngược. Mapper chỉ học 80–100 bước trên 30–40 ảnh mỗi fold, val L1 còn
0,27–0,38 (ảnh trong [-1, 1]), và ảnh tái tạo xem thử còn rất mờ. Có 2/50 ảnh VGGFace2 không phát hiện được mặt, cũng có thể đẩy PSR lên.

Kiểm tra thêm (CelebA-HQ, IR152): cosine trung bình giữa ảnh tái tạo và ảnh gốc là 0,049 ở cả E11a và E11b. Hai ảnh gốc của
cùng một người là 0,70; ngưỡng ở FMR 0,1% là 0,24.

## 5. Hạn chế và khác biệt cần nêu trong báo cáo

- **Mỗi thực nghiệm mới chạy một lần**, nên chưa biết độ dao động giữa các lần chạy.
- **`irse50` không phải black-box:** trùng trọng số ArcFace trong hàm loss.
- **FaceNet dùng trọng số huấn luyện trên VGGFace2**, nên số của nó trên bộ này có thể bị ảnh hưởng.
- **PSR 100% ở E1 cao hơn bài báo mà chưa rõ nguyên nhân.** Không nên viết là tốt hơn bài báo.
