# Kế hoạch gom nhóm thực nghiệm FaceAnonyMixer (issue #7)

Trạng thái: bản nháp, lập từ việc đọc bài báo (arXiv 2508.05636v1, kèm phụ lục) và mã trong `Source/`. Chưa chạy thực nghiệm nào.

## 1. Danh sách thực nghiệm

Bài báo không đánh số thực nghiệm; số thứ tự dưới đây do nhóm đặt.

| # | Thực nghiệm | Vị trí trong bài | Độ đo | Dataset |
|---|---|---|---|---|
| E1 | Bảo vệ danh tính (anonymization) | Tab. 1 | PSR @ FMR 0.1 / 0.01 / 0.001% | CelebA-HQ, VGGFace2 |
| E2 | Bảo vệ trước API Face++ | Tab. 3 | Điểm tin cậy trung bình | CelebA-HQ, VGGFace2 |
| E3 | Giữ hiệu năng nhận dạng | Tab. 5, Fig. 8 | EER, AUC, ROC | CelebA-HQ, VGGFace2 |
| E4 | Chất lượng ảnh | Sec. 4.1 | FID | Bài không nêu rõ |
| E5 | Không thể liên kết (2 khóa) | Tab. 2 | PSR @ 3 mức FMR | CelebA-HQ, VGGFace2 |
| E6 | Unlinkability theo Gomez-Barrero | Fig. 5 | D_sys | CelebA-HQ, VGGFace2 |
| E7 | Độ ổn định theo 5 khóa | Tab. 6 | PSR (IR152), Std | Không nêu; key1 = 95.47 trùng ô CelebA-HQ @ 0.1% của Tab. 1 |
| E8 | Ablation: bỏ L_idp | Fig. 7, 12 | Định tính | Không nêu |
| E9 | Ablation: bỏ L_attr | Fig. 7, 11 | Định tính | Không nêu |
| E10 | Ablation: bỏ L_anon | Fig. 13 | Định tính | Không nêu |
| E11 | Không thể đảo ngược (thay latent, mapper) | Tab. 4, Fig. 6, 14 | PSR @ 3 mức FMR | CelebA-HQ, VGGFace2 |

Kết quả phụ, tận dụng ảnh của các nhóm trên: phân phối cosine (Fig. 9), t-SNE (Fig. 10), ảnh đa khóa (Fig. 15, 16), bản naïve (Fig. 4). IJB-C (Fig. 17) nằm ngoài phạm vi vì issue chỉ yêu cầu 2 dataset.

## 2. Gom nhóm

Nguyên tắc: phần tốn GPU là **inversion** và **tối ưu latent**, còn tính độ đo thì rẻ. Vì vậy các thực nghiệm dùng chung một bộ ảnh được bảo vệ sẽ nằm chung notebook.

| Notebook | Thực nghiệm | Lý do gom | Đại diện chạy full |
|---|---|---|---|
| `00_prepare.ipynb` | (chuẩn bị) | Tải trọng số, dữ liệu, inversion, sinh khóa; lưu Drive để dùng lại | – |
| `01_single_key.ipynb` | E1, E2, E3, E4 | Cùng một bộ ảnh: khóa 1, cấu hình chuẩn | **E1** |
| `02_multi_key.ipynb` | E5, E6, E7 | Cùng cấu hình chuẩn, chỉ đổi khóa; khóa 1 lấy từ notebook 01 | **E5** |
| `03_ablation.ipynb` | E8, E9, E10 | Cùng khóa 1, chỉ đặt một trọng số loss về 0 | **E8** (đo thêm EER) |
| `04_inversion_attack.ipynb` | E11 | Đầu vào là ảnh đã bảo vệ, cần inversion lại | **E11**, nhánh thay latent |

Chạy full E1 sẽ có sẵn ảnh cho E3 và E4; chạy full E5 có sẵn ảnh cho E6.

### Tham số chung

| Tham số | Giá trị | Nguồn |
|---|---|---|
| Generator | StyleGAN2 FFHQ 1024 | Bài: StyleGAN2 FFHQ; 1024 theo code |
| Adam, lr, số bước | β=(0.9, 0.999), 0.01, 50 | Bài + code |
| λ L_anon / L_attr / L_idp | 10 / 0.15 / 10 | Bài (phần Implementation) + code |
| margin m | 0 | Bài gợi ý, mặc định của code |
| Số biến thể khi chỉ có 1 ảnh | 5 | Bài + code |
| LR scheduler | ×0.8 tại 75% và 90% số bước | Chỉ có trong code |
| Truncation khi sinh khóa | 0.7 | Chỉ có trong code |
| Dữ liệu full | CelebA-HQ 1.215 ảnh / 307 người; VGGFace2 1.500 ảnh | Bài; `prepare_dataset.py --split paper` |

Ablation: E8 `--lambda-consistency 0`; E9 `--lambda-attr 0`; E10 `--lambda-id 0`.

Subset đề xuất: `--max-identities 10` cho mỗi dataset (VGGFace2 thêm `--total-images 50`). Subset chỉ để kiểm tra chạy được, không dùng để so số liệu: quá ít cặp impostor để đặt ngưỡng ở FMR 0.01% và 0.001%.

## 3. Khối lượng full

Đơn vị là số lượt forward + backward qua StyleGAN2.

| Phần | Cách tính | Số lượt |
|---|---|---|
| Inversion ảnh gốc (150 bước, mặc định code) | 2.715 × 150 | 407.250 |
| Bảo vệ, khóa 1 và khóa 2 (E1, E5) | 2.715 × 2 × 50 | 271.500 |
| E8, chỉ CelebA-HQ | 1.215 × 50 | 60.750 |
| Inversion ảnh đã bảo vệ (E11) | 2.715 × 150 | 407.250 |
| **Tổng** | | **1.146.750** |

Cứ mỗi 0,1 giây/lượt thì tổng là khoảng 32 giờ GPU. **Tốc độ thật trên T4 chưa đo**; phải đo ở lần chạy subset rồi mới chốt phạm vi. Nếu bỏ 150 bước tinh chỉnh inversion thì còn 332.250 lượt, khoảng 9 giờ cho mỗi 0,1 giây/lượt.

## 4. Vấn đề phát hiện

### 4.1 Có thể làm sai kết quả

1. **Đổi khóa có thể trả lại ảnh của khóa cũ mà không báo lỗi.** `pair_unique.py` luôn ghi ra cùng tên file dù đổi `--seed`; `anon_exp_dir` đặt tên thư mục theo tham số, không theo nội dung file. Khóa 2 sẽ trùng thư mục khóa 1 và mọi ảnh bị bỏ qua vì "đã có". Cách tránh: đổi tên map theo khóa (`..._key2.json`) và giữ nó trong thư mục fake pool.
2. **VGGFace2 dùng ảnh chưa căn chỉnh trong loss.** `invert.py` căn chỉnh khuôn mặt, nhưng `anonymize.py` đọc lại ảnh thô, resize 256×256 rồi cắt vùng mặt cố định cho ArcFace. L_anon và L_attr vì vậy so với ảnh lệch, có thể ảnh hưởng PSR. Cách xử lý đề xuất: tạo dataset từ ảnh đã căn chỉnh trước khi chạy.
3. **Mỗi người có một khóa riêng.** `pair_unique.py` gán mỗi danh tính một khuôn mặt giả khác nhau, trong khi Fig. 9 và Fig. 10 nói về các danh tính **dùng chung khóa**. Khóa riêng có thể làm EER đẹp hơn. E3 nên báo cáo cả hai kịch bản.
4. **Thiếu seed.** `create_fake_dataset.py` và `anonymize.py` (augmentation) không cố định seed; cần đặt seed trong hàm gọi.

### 4.2 Thiếu trong mã nguồn

Mã nguồn **không có phần đánh giá nào**. Phải viết trong `Source/utils/`: trích đặc trưng bằng IRSE50, IR152, FaceNet, MobileFace; PSR; EER/AUC/ROC; D_sys; FID; tấn công thay latent; mapper. Trọng số IR152, FaceNet, MobileFace cũng không có trong `download_pretrained.py`. E2 cần tài khoản và API key Face++, và phải gửi ảnh khuôn mặt sang bên thứ ba.

### 4.3 Bài báo không nêu hoặc không khớp

- **Tab. 3 sai trung bình:** (53.73 + 31.51) / 2 = 42.62, nhưng bài ghi 58.37 (cả trong phần chữ). Dòng CanFG tính đúng.
- **Inversion:** bài chỉ nói dùng encoder e4e; code chạy thêm 150 bước tinh chỉnh latent. `--num-steps 0` khớp mô tả của bài hơn, `150` khớp code tác giả.
- **Trọng số loss:** Eq. 5 gán λ2 cho L_idp và λ3 cho L_attr, còn phần Implementation ghi ngược lại. Code theo phần Implementation.
- **L_idp:** Eq. 3 chia N(N−1) nhưng chỉ cộng cặp i<j; code lấy trung bình các cặp, tức gấp đôi công thức.
- **Ngưỡng FMR:** bài không nói chọn trên tập nào. Đề bài Seminar 2 yêu cầu chọn trên tập riêng, không phải tập kiểm thử.
- **IRSE50 không hẳn là black-box:** ArcFace trong loss cũng là IR-SE50; bài không nói bộ đánh giá có dùng trọng số khác hay không.
- **VGGFace2:** bài chỉ ghi 1.500 ảnh, không ghi số người; code của nhóm chọn 300 người × 5 ảnh.
- **Tab. 4:** phần chữ gắn bảng này với tấn công bằng mapper, không ghi rõ có gồm thay latent hay không. Kết quả thay latent vì vậy có thể không so trực tiếp được với Tab. 4.
- **Tab. 5 và FID:** bài không nêu mô hình FR dùng cho EER, cũng không nêu dataset của FID 37.73.

## 5. Thay đổi so với bài báo hoặc code gốc

| Thay đổi | Lý do | Trạng thái |
|---|---|---|
| GPU T4 thay cho A100 40GB | Quy định của nhóm | Đã chốt |
| Fake pool nhỏ hơn 60.000 (ví dụ 2.000), tắt trích đặc trưng | Ghép cặp là ngẫu nhiên, `pair_unique.py` không dùng đặc trưng; chỉ cần ≥ 307 khuôn mặt | Đề xuất |
| Inversion 0 hay 150 bước | Xem 4.3; quyết định phần lớn thời gian chạy | **Cần nhóm trưởng chốt** |
| Căn chỉnh VGGFace2 trước khi bảo vệ | Xem 4.1 | **Cần nhóm trưởng chốt** |
| E2 (Face++): chạy hay chỉ trích số liệu | Cần API key, gửi ảnh ra ngoài | **Cần nhóm trưởng chốt** |

Rủi ro bộ nhớ: `anonymize.py` tối ưu đồng thời mọi ảnh của một người ở độ phân giải 1024 (6 ảnh nếu người đó chỉ có 1 ảnh gốc). Có thể không vừa 16GB của T4; phải kiểm tra ngay ở subset.

## 6. Thứ tự làm

1. `00_prepare` trên subset: kiểm tra cài đặt, đo giây/lượt và VRAM đỉnh.
2. Viết `Source/utils/` cho phần đánh giá, kiểm tra PSR và EER trên ảnh gốc trước.
3. Chạy subset notebook 01 đến 04.
4. Chốt phạm vi full theo tốc độ đo được, ưu tiên E1, rồi E5, E8, E11.
5. Viết README môi trường và kết quả.

## Phụ lục A. Bẫy trong mã gốc

Các mã B1–B10 dưới đây được dùng trong docstring của `Source/utils/`.

| # | Bẫy | Cách xử lý bắt buộc |
|---|---|---|
| B1 | `pair_unique.py` ghi cùng tên map dù đổi `--seed`. `anon_exp_dir` băm theo tham số, không theo nội dung map. Khóa 2 trùng thư mục khóa 1, mọi ảnh bị bỏ qua, không báo lỗi. | Tên map chứa mode và seed khóa. Map phải nằm **trong** thư mục fake pool, vì code lấy `dirname(map)` làm gốc pool. |
| B2 | `invert.py` ghi vào `datasets/inv_pivot/<dataset>/` và bỏ qua latent đã có. Đổi số bước hoặc đổi ảnh vẫn nhận latent cũ. | Mỗi cấu hình dùng một **tên biến thể dataset** riêng. |
| B3 | `anonymize.py` đọc lại ảnh trong dataset root chứ không dùng ảnh đã căn chỉnh của `invert.py`; ArcFace lại cắt vùng mặt cố định. VGGFace2 vì vậy bị lệch. | Sau inversion, dựng root mới từ `aligned/<stem>_aligned.jpg`, rồi trỏ biến thể sang root đó. Không căn chỉnh hai lần. Chỉ đăng ký biến thể sau khi inversion xong, không bao giờ trỏ nó vào ảnh thô. **Ngoại lệ E11:** `invert.py` luôn căn chỉnh, nên không dùng nó cho ảnh đã bảo vệ; `latent_replacement` đưa thẳng ảnh vào encoder e4e. |
| B4 | `create_fake_dataset.py` xóa thư mục output nếu đã có, kéo theo cả các map bên trong. | Kiểm tra pool trước; đã đủ thì không gọi lại. |
| B5 | `create_fake_dataset.py` và `anonymize.py` không cố định seed. | Gọi `set_seed` ngay trước mỗi lần chạy. |
| B6 | `anonymize.py` bỏ qua từng ảnh đã có latent. Nếu ngắt giữa lúc lưu một người, lần sau chỉ tối ưu ảnh còn thiếu, L_idp sai nhóm. | Trước khi chạy tiếp, xóa output của người nào chưa đủ ảnh. |
| B7 | `anonymize.py` và `pair_unique.py` chỉ nhận dataset có trong `DATASETS`. | `choices` được tạo lúc gọi hàm, nên đăng ký biến thể vào dict `lib.config.DATASETS` trước khi gọi `main()` cùng tiến trình. |
| B8 | `anonymize.py` tối ưu đồng thời mọi ảnh của một người ở 1024px, có thể hết VRAM trên T4. | Đo VRAM ở subset. Hết VRAM thì báo, không tự giảm độ phân giải hay số ảnh. |
| B9 | Seed không nằm trong tên thư mục fake pool và `experiments/<hash>`. Đổi `seed` vẫn nhận kết quả cũ. | Ghi nguồn gốc vào `pool_meta.json` (seed, số mẫu) và `protection_meta.json` (seed, SHA-256 của key map và của các latent). Không khớp hoặc thiếu file thì báo lỗi, không tự xóa. |
| B10 | `DATASETS` chỉ nằm trong bộ nhớ. Notebook chạy kernel mới sẽ không thấy biến thể. | Mỗi notebook gọi lại `run_inversion` với cùng tham số. Khi đã đủ latent, hàm chỉ đăng ký lại, không nạp model. |

## Phụ lục B. Định nghĩa phép đo

| Đo | Cặp so sánh |
|---|---|
| Ngưỡng | Cặp impostor trên ảnh gốc của **tập ngưỡng riêng**, không trùng người với tập kiểm thử **bản full** (CelebA-HQ 307 người, VGGFace2 300 người), kể cả khi đang chạy subset. Ảnh được căn chỉnh về 256×256 bằng cùng `FaceAligner` với ảnh kiểm thử. Tính riêng cho từng mô hình FR và dataset. Quét FMR 0.1%, 0.01%, 0.001%. |
| PSR Tab. 1 (E1) | Ảnh bảo vệ với chính ảnh gốc của nó; thành công khi `score < threshold` |
| PSR Tab. 2, 6 (E5, E7) | E5: cùng ảnh gốc, khóa 1 với khóa 2. E7: như E1, IR152, từng khóa một |
| EER/AUC (E3) | Trong tập ảnh bảo vệ. Genuine: cùng người; impostor: khác người. Báo cáo cả `per_identity` và `shared`, cho cả 4 mô hình FR vì bài không nêu dùng mô hình nào |
| D_sys (E6) | Mated: cùng người, khác khóa. Non-mated: khác người, khác khóa |
| PSR Tab. 4 (E11) | Ảnh tái tạo với ảnh gốc |
| FID (E4) | Ảnh gốc đã căn chỉnh với ảnh bảo vệ, cùng kích thước 256×256 |

`D_sys` theo Gomez-Barrero: `LR(s) = p(s|mated) / p(s|non-mated)`; `D(s) = 0` nếu `LR·ω ≤ 1`, ngược lại `D(s) = 2·LR·ω/(1 + LR·ω) − 1`; `D_sys = ∫ p(s|mated)·D(s) ds`.

FMR 0.001% cần nhiều cặp: N ảnh cho khoảng N²/2 cặp impostor, nên tập ngưỡng cần tối thiểu 1.500 ảnh. Tập này qua `FaceAligner` rồi qua mô hình FR, không qua StyleGAN2.
