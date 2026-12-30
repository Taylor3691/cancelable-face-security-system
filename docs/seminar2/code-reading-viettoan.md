---
title: "Seminar 2 – Đọc hiểu mã nguồn FaceAnonyMixer, bảng đối chiếu và kiểm thử"
author: "Nguyễn Viết Toàn (23120096) – Nhóm 9"
date: "30/12/2026"
---

# 0. Tóm tắt

Báo cáo này thực hiện issue *"Seminar 2 – Đọc hiểu mã nguồn và lập bảng đối chiếu"* (#6) trên mã trong thư mục `Source/` của kho nhóm, đối chiếu với bài báo FaceAnonyMixer (arXiv:2508.05636, IJCB 2025).

Kết quả chính:

- **Pipeline của bài báo** gồm 6 bước theo Algorithm 1 (Mục 1). Mã nguồn có **hai luồng chạy** thực hiện pipeline này: luồng tái lập trên bộ dữ liệu (7 script) và luồng một ảnh + key (`protect_face.py`) (Mục 2).
- **Bảng đối chiếu** mã ↔ bài báo có 16 thành phần, kèm một cột riêng cho các hàm và thư viện bài báo không nêu (Mục 3).
- Phát hiện **4 điểm lệch so với bài báo** và **6 lỗi hoặc rủi ro trong mã** cần báo nhóm (Mục 5). Ba điểm quan trọng nhất:
  1. `ConsistencyLoss` (L_idp) cho giá trị **gấp 2 lần** công thức (3) của bài báo.
  2. Luồng tái lập **lặng lẽ dùng latent toàn số 0** khi thiếu file nghịch đảo hoặc file key, không báo lỗi.
  3. Latent nghịch đảo được lưu theo **tên file**, nên với VGGFace2 (tên file trùng giữa các danh tính) hai người khác nhau **dùng chung một latent**.
- Mã gốc **không có hàm tính độ đo nào** (PSR, EER, AUC, FID) và không có script đánh giá. Phần đánh giá của bài báo không tái lập được bằng mã hiện có.
- **Unit test:** 37 test trong `tests/` ở gốc repo, chia theo 11 nhóm chức năng. Kết quả: **36 passed, 0 failed, 1 xfailed** (xfail = test cố ý ghi nhận điểm lệch của L_idp so với bài báo).

# 1. Pipeline theo bài báo

Bài báo (Mục 3.3–3.5 và Algorithm 1) mô tả pipeline đi từ **một ảnh thật $x_r$ và một khoá $k$** tới **một ảnh bảo vệ $x_p$**. Các mô hình $E$ (e4e), $D$ (StyleGAN2), $I$ (ArcFace), $A$ (FaRL) đều đã huấn luyện sẵn và **đóng băng**. Chỉ mã ẩn $z_p$ được tối ưu.

| Bước (Alg. 1) | Công việc chính | Đầu vào | Đầu ra | Công thức |
|---|---|---|---|---|
| 1. Latent Inversion | Chiếu ảnh thật vào không gian $\mathcal{W}^+$ của StyleGAN2 | $x_r$ | $z_r \in \mathcal{W}^+$ (18×512) | $z_r = E(x_r)$ |
| 2. Key Mapping | Dùng $k$ làm random seed để lấy mẫu mã tổng hợp | $k$ | $z_f \in \mathcal{W}^+$ | $z_f = S(k)$ |
| 3. Initialize | Trộn thô: thay tầng danh tính 3–7 bằng tầng của $z_f$ | $z_r, z_f$ | $z_p^{(0)}$ | Eq. (1) |
| 4. Augment | Tạo $N$ biến thể (tư thế, biểu cảm) của $x_r$, nghịch đảo và trộn với cùng $z_f$ | $x_r, z_f$ | $z_p^i,\ i=1..N$ | $z_p^i = M_{naive}(E(x_r^i), z_f)$ |
| 5. Optimization Loop | Lặp $T$ bước: sinh ảnh, tính 3 loss, cập nhật mã | $z_p, z_p^i$ | $z_p^*$ | Eq. (2)–(5) |
| 6. Output | Giải mã mã tối ưu thành ảnh bảo vệ | $z_p^*$ | $x_p = D(z_p^*)$ | — |

Các công thức:

$$z_p = M_{naive}(z_r, z_f) = \big[z_r^{(0:2)},\ z_f^{(3:7)},\ z_r^{(8:17)}\big] \qquad (1)$$

$$\mathcal{L}_{anon} = \max\{0,\ \cos(I(x_p), I(x_r)) - m\} \qquad (2)$$

$$\mathcal{L}_{idp} = \frac{1}{N(N-1)} \sum_{i=1}^{N}\sum_{j=i+1}^{N} \big\| I(x_p^i) - I(x_p^j) \big\|_2 \qquad (3)$$

$$\mathcal{L}_{attr} = \| A(x_p) - A(x_r) \|_1 \qquad (4)$$

$$\mathcal{L}_{total} = \lambda_1 \mathcal{L}_{anon} + \lambda_2 \mathcal{L}_{idp} + \lambda_3 \mathcal{L}_{attr} \qquad (5)$$

Siêu tham số bài báo nêu (Implementation Details): Adam ($\beta_1=0.9$, $\beta_2=0.999$, $\eta=0.01$), 50 bước, $N=5$ biến thể cho danh tính chỉ có 1 ảnh, và *"λ1 = 10.0 (identity), λ2 = 0.15 (attribute), λ3 = 10.0 (consistency)"*.

> **Mâu thuẫn ngay trong bài báo:** Eq. (5) gán λ2 cho L_idp và λ3 cho L_attr, nhưng phần Implementation Details lại gán λ2 = 0.15 cho *attribute* và λ3 = 10 cho *consistency*. Mã nguồn đặt tên trọng số theo nghĩa (`--lambda-id`, `--lambda-attr`, `--lambda-consistency`), tức là đi theo phần Implementation Details.

# 2. Pipeline thực tế được cài đặt trong mã nguồn

## 2.1. Điều kiện chạy và cấu hình chung

Đây là các điều kiện bắt buộc. Thiếu một trong số này thì script lỗi hoặc cho kết quả sai.

| Cấu hình | Giá trị trong mã | Hậu quả nếu thiếu hoặc sai |
|---|---|---|
| Thư mục làm việc | Mọi đường dẫn là **tương đối với `Source/`** (`models/pretrained/...`, `datasets/...`) | Chạy từ thư mục khác thì không tìm thấy trọng số → `FileNotFoundError` |
| Trọng số | `download_pretrained.py` tải từ Dropbox, kiểm tra SHA-256: GenForce StyleGAN2, e4e, SFD, FaRL, ArcFace | Tải lỗi → `ConnectionError`; sai checksum → `ValueError` và xoá file tạm |
| Generator | `models/load_generator.py::load_generator` | Thiếu checkpoint thì tự gọi `wget`; nếu `wget` lỗi, **không báo** ngay mà lỗi ở `torch.load` sau đó |
| Bộ dữ liệu | `lib/config.py::DATASETS = {'vggface2': 'datasets/vggface2', 'celebahq': 'datasets/celebahq'}`, mỗi danh tính một thư mục trong `train/` | `--dataset` chỉ nhận 2 khoá này (argparse `choices`) |
| GPU | Mặc định `--cuda`; tự chuyển sang CPU nếu không có GPU | Riêng `anonymize.py` vẫn lỗi trên máy không GPU (xem lỗi B4, Mục 5) |
| Random seed | Chỉ `pair_unique.py --seed 42` và key trong `protect_face.py` là cố định | Augmentation, tập ảnh giả, thứ tự tối ưu **không cố định seed** → không tái lập được chính xác |

## 2.2. Luồng A – Tái lập trên bộ dữ liệu (đúng thứ tự gọi)

```
A0 download_pretrained.py → A0 scripts/prepare_dataset.py → A1 invert.py → A2 create_fake_dataset.py
   → (A2b extract_features.py, chỉ cần cho pair_nn.py) → A3 pair_unique.py → A4 anonymize.py → A5 visualize.py
```

**A0. Chuẩn bị trọng số và dữ liệu**

- `download_pretrained.py` (không có tham số): tải 5 gói trọng số vào `models/pretrained/` (GenForce, e4e, SFD, FaRL, ArcFace). Gói nào đã có thì bỏ qua. Tải lỗi → `ConnectionError`; sai SHA-256 → xoá file tạm và `ValueError`.
- `scripts/prepare_dataset.py`: tạo cấu trúc `<output-dir>/train/<danh tính>/*.jpg`.
  - Tham số: `--dataset celebahq|vggface2` (mặc định `celebahq`), `--archive-path`, `--source-dir`, `--output-dir`, `--split paper|all|train|val|test` (mặc định `paper` = 307 danh tính / 1.215 ảnh với CelebA-HQ, 1.500 ảnh với VGGFace2), `--min-images 1`, `--max-identities` (mặc định 300 cho VGGFace2), `--total-images` (mặc định 1500), `--seed 42`, `--clean`, `--copy`, `--keep-extracted`.
  - Luồng lỗi: CelebA-HQ không có file zip thì tự tải; tải lỗi hoặc file không phải zip hợp lệ → xoá file, in hướng dẫn tải tay và `sys.exit(1)`; không tải được file chú thích từ mọi mirror → `RuntimeError`; đọc được 0 dòng chú thích → `RuntimeError`. VGGFace2 không có thư mục hay archive → tải từ Kaggle (cần `kaggle` CLI và token, nếu thiếu → `RuntimeError`); không tìm thấy thư mục danh tính → `FileNotFoundError`.
  - Lưu ý: mặc định **di chuyển** (move) ảnh khỏi thư mục giải nén, chỉ sao chép khi có `--copy`; `--clean` xoá `train/` cũ. Sau khi chạy xong, script nhắc **phải tự sửa** `DATASETS` trong `lib/config.py` thành đường dẫn tuyệt đối mới.

**A1. `invert.py` – Bước 1 (Latent Inversion)**

- Tham số: `--dataset` (bắt buộc), `--dataset-root`, `--batch-size 1`, `--num-steps 150`, `--learning-rate 5e-4`.
- Luồng: với mỗi ảnh chưa có latent → `FaceAligner.align_face` (căn chỉnh) → `_get_latents` (e4e + `latent_avg`) → `_pivot_tune` (tối ưu tiếp latent 150 bước với LPIPS + 0,1·MSE) → lưu.
- Đầu ra: `datasets/inv_pivot/<dataset>/{aligned, reconstructed, latents/<stem>.pt}`.
- Luồng lỗi:
  - Ảnh đã có latent thì bỏ qua (cho phép chạy tiếp sau khi dừng).
  - Không phát hiện được mặt → ghi vào `face_detection_errors.txt` rồi **cắt giữa ảnh**, không dừng chương trình.
  - **Luôn dùng lớp `VGGFace2`** để đọc dữ liệu, kể cả khi `--dataset celebahq`.

**A2. `create_fake_dataset.py` – chuẩn bị cho Bước 2 (Key Mapping)**

- Tham số: `--num-samples 60000`, `--truncation 0.7`, `--no-clip/--no-farl/--no-dino/--no-arcface`.
- Luồng: `torch.randn` lấy $z$ → `G.get_w(z, truncation)` → sinh ảnh → lưu `image.jpg`, `latent_code_w+.pt`, các đặc trưng. Thư mục con đặt tên theo SHA-1 của $z$.
- Luồng lỗi: nếu thư mục đầu ra đã tồn tại thì bị **xoá toàn bộ** (`shutil.rmtree`). **Không cố định seed**, nên mỗi lần chạy ra một kho ảnh giả khác.

**A2b. `extract_features.py` – chỉ cần cho `pair_nn.py`**

- Tham số: `--dataset` (bắt buộc), `--dataset-root`, `--batch-size 128`, `--no-clip/--no-farl/--no-dino/--no-arcface`.
- Luồng: đọc ảnh bằng lớp `VGGFace2` (ảnh resize 224) → trích đặc trưng CLIP, FaRL, DINO, ArcFace → lưu `datasets/features/<dataset>/{*_features.pt, image_filenames.txt}`.
- Luồng lỗi: loại đặc trưng nào đã có file thì tự bỏ qua; có đủ cả 4 thì in thông báo và thoát. DINO tải qua `torch.hub` (cần mạng). `image_filenames.txt` chỉ lưu **tên file**, không kèm danh tính, nên cũng bị trùng tên với VGGFace2 như lỗi B2.

**A3. `pair_unique.py` – Bước 2 (gán key cho từng người)**

- Tham số: `--real-dataset` (bắt buộc), `--fake-dataset-root` (bắt buộc), `--seed 42`.
- Luồng: xáo trộn danh sách ảnh giả với seed 42 → gán **mỗi danh tính thật đúng một ảnh giả** → mọi ảnh của người đó dùng chung latent giả này. Ở luồng A, "key" chính là ảnh giả được gán.
- Đầu ra: `random_nn_map_<dataset>.json`, ví dụ `{"n000001/0001.jpg": "<hash>/image.jpg"}`.
- Luồng lỗi: thiếu thư mục → `NotADirectoryError`; số ảnh giả ít hơn số danh tính → `ValueError`.
- Ghi chú: `pair_nn.py` (ghép ngẫu nhiên theo từng ảnh, dùng cho ablation) ghi ra **cùng tên file JSON**, nên chạy nó sẽ ghi đè kết quả của `pair_unique.py`.

**A4. `anonymize.py` – Bước 3–6**

- Tham số: `--dataset` và `--fake-nn-map` (bắt buộc), `--epochs 50`, `--lr 0.01`, `--optim adam`, `--lr-milestones 0.75 0.9`, `--lr-gamma 0.8`, `--lambda-id 10`, `--lambda-attr 0.15`, `--lambda-consistency 10`, `-m/--id-margin 0`.
- Luồng:
  1. Tạo thư mục thí nghiệm `experiments/<sha1(args)>` và lưu `args.json`.
  2. Đọc dữ liệu bằng lớp **`CelebAHQ`** (với mọi `--dataset`), lấy $z_r$ từ `datasets/inv_pivot/<dataset>/latents` và $z_f$ từ file map.
  3. Nhóm ảnh theo danh tính.
  4. Danh tính **chỉ có 1 ảnh**: tạo 5 biến thể bằng `ImageAugmenter` (số 5 viết cứng, không có tham số CLI), mã hoá bằng e4e (không chạy `_pivot_tune`).
  5. Với mỗi ảnh, khởi tạo một `IdentityLatentCode` (Eq. 1) kèm Adam + `MultiStepLR`.
  6. Lặp 50 bước: `G(lc())` → `IDLoss` (cộng qua ảnh) + `AttrLoss` (cộng qua ảnh) + `ConsistencyLoss` (trên cả batch của danh tính) → `backward` → `step`.
  7. Lưu latent và ảnh JPEG (quality 75, chuẩn hoá min–max).
- Luồng lỗi:
  - Thiếu file latent nghịch đảo hoặc file latent giả → lớp dataset **trả tensor 0 mà không báo lỗi**, và việc tối ưu vẫn chạy trên mã 0.
  - Ảnh đã có latent đầu ra thì bị bỏ qua. Nếu một danh tính đã xử lý dở, L_idp chỉ còn tính trên các ảnh chưa xử lý.

**A5. `visualize.py` – xem kết quả (không thuộc pipeline bài báo)**

- Tham số: `--dataset` (bắt buộc), `--dataset-root`, `--subset test`, `--fake-nn-map`, `--inv`, `--anon <thư mục experiments>`, `--batch-size 4`, `--shuffle`, `--save`.
- Luồng: đọc bằng `CelebAHQ` → ghép lưới ảnh gốc | ảnh giả (key) | ảnh nghịch đảo | ảnh bảo vệ → lưu vào `viz/<dataset>+nn+inv+anon/` nếu có `--save`, nếu không thì mở cửa sổ hiển thị và chờ nhấn ENTER sau mỗi batch.
- Luồng lỗi: `--anon` trỏ tới thư mục không tồn tại → `NotADirectoryError`; thiếu ảnh nghịch đảo hoặc ảnh bảo vệ → ô tương ứng là ảnh đen (tensor 0), không báo lỗi.

## 2.3. Luồng B – `protect_face.py` (một hoặc vài ảnh + một hoặc nhiều key)

> File này **không có** trong cây thư mục của `Source/README.md` (bản mô tả repo gốc của tác giả). Cần nhóm xác nhận file do tác giả hay thành viên nhóm viết, để ghi đúng nguồn trong README theo yêu cầu đề.

- Tham số: `--images` (bắt buộc), `--keys` (mặc định `42`), `--inv-steps 150`, `--inv-lr 5e-4`, `--epochs 50`, `--lr 0.01`, `--n-augmentations 5`, `--truncation 0.7`, `--attr-backbone farl|clip|dino`, `--skip-align`, `--save-latents`, `--visualize`.
- **Stage 1 (Bước 1):** nạp G, `FaceAligner` (trừ khi `--skip-align`), e4e, LPIPS → căn chỉnh → e4e → `_pivot_tune` nếu `--inv-steps > 0`. Nếu chỉ có **đúng 1 ảnh** và `--n-augmentations > 0` → tạo biến thể và mã hoá bằng e4e (Bước 4). Sau đó giải phóng aligner, e4e, LPIPS khỏi bộ nhớ.
- **Stage 2 (Bước 2, 3, 5, 6), lặp cho từng key:** `_key_to_seed(key)` (số nguyên giữ nguyên; chuỗi → 8 byte đầu của SHA-256) → `torch.Generator().manual_seed` → $z \sim \mathcal{N}(0, I)$ → `G.get_w(z, truncation=0.7)` = $z_f$ → `LatentCode` (Eq. 1) cho mọi ảnh và biến thể → lặp `--epochs` bước tối ưu như luồng A → lưu ảnh 1024×1024 JPEG q95 cho **các ảnh thật** (biến thể chỉ dùng cho loss).
- Luồng lỗi: ảnh không tồn tại → `FileNotFoundError`; không thấy mặt → cắt giữa ảnh **không cảnh báo**; không có GPU → chạy CPU (truyền `use_cuda` đúng cho `AttrLoss`).

## 2.4. Đối chiếu hàm được gọi thực tế với từng bước của bài báo

| Bước bài báo | Hàm gọi thực tế | Đúng thứ tự? | Khác biệt |
|---|---|---|---|
| 1. $z_r = E(x_r)$ | `FaceAligner.align_face` → `_get_latents` → `_pivot_tune` | ✅ | ⚠️ Thêm 150 bước tối ưu latent sau e4e; căn chỉnh bằng SFD thay vì MTCNN |
| 2. $z_f = S(k)$ | Luồng A: `create_fake_dataset` + `pair_unique`. Luồng B: `_key_to_seed` → `randn` → `get_w` | ✅ | ⚠️ Luồng A không có key dạng seed: key là ảnh giả được gán ngẫu nhiên; có thêm truncation 0,7 |
| 3. $M_{naive}$ (Eq. 1) | `LatentCode.__init__` / `forward` | ✅ | Khớp đúng tầng 0–2 / 3–7 / 8–17 |
| 4. Augment N biến thể | `ImageAugmenter.__call__` → `_get_latents` | ✅ | ⚠️ Biến thể là lật, xoay ±10°, đổi màu, cắt; không đổi tư thế hay biểu cảm. Chỉ áp dụng cho danh tính có 1 ảnh |
| 5a. $x_p = D(z_p)$ | `G(lc())` | ✅ | — |
| 5b. Eq. (2)–(4) | `IDLoss`, `ConsistencyLoss`, `AttrLoss` | ✅ | ⚠️ L_idp gấp 2 lần Eq. (3); L_attr tính trên mọi token ViT; L_anon và L_attr áp cho **mọi** biến thể và được **cộng** (không lấy trung bình) |
| 5c. Eq. (5) | Tổng có trọng số trong vòng lặp | ✅ | Trọng số theo tên, khớp Implementation Details |
| 5d. Cập nhật $z_p$ | `opt.step()` + `MultiStepLR.step()` | ✅ | ⚠️ Chỉ tầng 3–7 được cập nhật (các tầng khác đóng băng); có giảm learning rate |
| 6. $x_p = D(z_p^*)$ | `G(lc())` → `tensor2image(adaptive=True)` | ✅ | ⚠️ Chuẩn hoá min–max ảnh đầu ra |

# 3. Bảng đối chiếu thành phần mã ↔ bài báo

Ký hiệu cột "Khớp": ✅ khớp, ⚠️ khớp ý nhưng khác chi tiết, ❌ không có hoặc sai.

| # | Thành phần | File :: hàm/lớp | Bài báo | Khớp | Hàm/thư viện bài báo không nêu – cần cân nhắc |
|---|---|---|---|---|---|
| 1 | Căn chỉnh khuôn mặt | `lib/aligner.py :: FaceAligner.align_face`, `_ffhq_quad_from_68`, `_warp`, `_centre_crop` | Mục 4: "aligned and cropped using MTCNN" | ⚠️ | Thư viện `face_alignment` (detector SFD, 68 landmark), khung cắt kiểu FFHQ, `cv2.warpAffine`; fallback cắt giữa ảnh khi không thấy mặt |
| 2 | Chuẩn hoá ảnh đầu vào | `protect_face.py :: main` (`img_transform`), `anonymize.py :: main` | Không nêu | — | Resize 256×256, chuẩn hoá về [-1, 1] |
| 3 | Bộ mã hoá E (e4e) | `invert.py :: _build_e4e`, `_get_latents`; `models/psp.py :: pSp` | Mục 3.3, Alg. 1 bước 1: $z_r = E(x_r)$ | ✅ | Cộng `latent_avg` vào đầu ra encoder |
| 4 | Tinh chỉnh latent sau e4e | `invert.py :: _pivot_tune` | Không có | ❌ | 150 bước Adam lr 5e-4, loss = LPIPS(VGG) + 0,1·MSE ở 256×256. Tên "Pivot Tuning" nhưng **không** tinh chỉnh trọng số generator như PTI gốc |
| 5 | Generator D (StyleGAN2) | `models/load_generator.py :: load_generator`; `models/genforce/models.py :: _GenForceStyleGAN2` | Mục 3.3: D: W+ → X | ✅ | GenForce StyleGAN2-FFHQ 1024, 18 tầng W+ |
| 6 | Ánh xạ khoá S(k) – luồng B | `protect_face.py :: _key_to_seed`, `main`; `_GenForceStyleGAN2.get_w` | Alg. 1 bước 2: "k as random seed" | ⚠️ | SHA-256 cho key dạng chuỗi; `torch.Generator`; **truncation ψ = 0,7** |
| 7 | Ánh xạ khoá – luồng A | `create_fake_dataset.py :: main`, `pair_unique.py :: main` | Alg. 1 bước 2 | ⚠️ | Kho 60.000 ảnh giả sinh trước, gán ngẫu nhiên (seed 42) mỗi danh tính 1 ảnh; kho ảnh giả không có seed |
| 8 | Trộn thô $M_{naive}$ | `lib/latent_code.py :: LatentCode.__init__`, `forward` | Eq. (1) | ✅ | Đóng băng tầng 0–2, 8–17 (`freeze_non_identity=True`) |
| 9 | Tạo N biến thể | `lib/augmentations.py :: ImageAugmenter._augment_one`, `__call__` | Mục 3.4.2, Alg. 1 bước 4 | ⚠️ | `torchvision`: hflip, rotate ±10°, ColorJitter(0.15, 0.15, 0.10, 0.03), crop 85–100% |
| 10 | Bộ trích danh tính I | `lib/id_loss.py :: Backbone`, `IDLoss.extract_feats`; `lib/arcface.py :: ArcFace` | Mục 4: ArcFace (ResNet50) | ✅ | IR-SE50 (InsightFace); cắt vùng `[35:223, 32:220]` của ảnh 256 rồi pool về 112 |
| 11 | L_anon | `lib/id_loss.py :: IDLoss.forward` | Eq. (2) | ✅ | Embedding chuẩn hoá L2 nên tích vô hướng = cosine; lấy trung bình trên batch |
| 12 | L_idp | `lib/cons_loss.py :: ConsistencyLoss.forward` | Eq. (3) | ⚠️ | Chia cho số cặp N(N−1)/2 → **gấp 2 lần Eq. (3)**; trả về 0 khi N < 2 |
| 13 | Bộ trích thuộc tính A + L_attr | `lib/attr_loss.py :: AttrLoss._extract_visual`, `forward` | Eq. (4), FaRL | ⚠️ | FaRL = CLIP ViT-B/16 nạp trọng số FaRL ep64; L1 trên **tất cả 197 token** (CLS + patch), mỗi token lấy trung bình rồi cộng; hỗ trợ thêm CLIP, DINO |
| 14 | Tổng loss + tối ưu | `anonymize.py :: main`, `_build_optimizer`; `protect_face.py :: main` | Eq. (5), Alg. 1 bước 5 | ⚠️ | `MultiStepLR` (giảm ×0,8 ở 75% và 90% số bước); L_anon và L_attr cộng qua ảnh thay vì trung bình |
| 15 | Xuất ảnh | `lib/auxiliary.py :: tensor2image` | Alg. 1 bước 6 | ⚠️ | `adaptive=True`: kéo giãn min–max từng ảnh; JPEG q75 (luồng A) / q95 (luồng B) |
| 16 | Hàm so khớp và độ đo (PSR, EER, AUC, FID, FMR) | **Không có** | Mục 4: IRSE50, IR152, FaceNet, MobileFace, Face++; PSR, EER, AUC, FID | ❌ | Mã gốc không có script đánh giá. Nhóm phải tự viết để tái lập bảng kết quả |

# 4. Chi tiết cài đặt bài báo không nêu và lý do khả dĩ

Phần "lý do" là suy luận kỹ thuật của người viết từ mã nguồn, vì tác giả không giải thích.

1. **Căn chỉnh SFD + khung FFHQ thay vì MTCNN.** e4e và StyleGAN2-FFHQ được huấn luyện trên ảnh căn theo đúng quy tắc FFHQ (tâm và kích thước tính từ mắt và miệng). Căn sai khung thì latent nghịch đảo lệch. MTCNN trong bài báo có lẽ chỉ dùng ở khâu đánh giá cho các mô hình FR.
2. **Tinh chỉnh latent 150 bước sau e4e.** e4e ưu tiên khả năng chỉnh sửa hơn độ trung thực tái tạo. Tối ưu thêm bằng LPIPS + MSE giúp $D(z_r)$ giống ảnh thật hơn, nên các tầng giữ lại (0–2, 8–17) mang đúng tư thế, màu và nền của ảnh gốc.
3. **Chỉ tối ưu tầng 3–7.** Giữ cố định tầng thô và tầng mịn đảm bảo tư thế và chi tiết của ảnh gốc không bị trôi khi tối ưu. Không gian tìm kiếm cũng nhỏ hơn: 5×512 thay vì 18×512.
4. **Truncation ψ = 0,7 khi sinh $z_f$.** Kéo $w$ về gần $\bar w$ để ảnh giả có chất lượng tốt, tránh các mẫu hiếm bị méo.
5. **L_attr trên mọi token ViT.** Token của các patch giữ thông tin không gian (tư thế, biểu cảm, hướng nhìn) mà embedding CLS cuối cùng có thể đã nén mất.
6. **Cắt `[35:223, 32:220]` trước ArcFace.** Đây là quy ước của bộ IDLoss trong pSp/e4e, nhằm lấy vùng mặt trung tâm của ảnh căn kiểu FFHQ cho giống dữ liệu huấn luyện ArcFace.
7. **`MultiStepLR` (×0,8 ở 75% và 90% số bước).** Giảm bước nhảy ở cuối để mã hội tụ ổn định.
8. **Biến thể bằng phép biến đổi ảnh đơn giản.** Tạo biến thể tư thế hay biểu cảm thật cần thêm mô hình chỉnh sửa. Phép lật, xoay, đổi màu rẻ và vẫn giữ danh tính.
9. **Hai cơ chế key.** Luồng A gán sẵn ảnh giả để chạy hàng loạt trên dataset và tái sử dụng đặc trưng. Luồng B dùng seed, đúng định nghĩa S(k) của bài báo, phù hợp cho demo.

# 5. Điểm lệch và lỗi cần báo nhóm

## 5.1. Lệch so với bài báo

| Mã | Mô tả | Mức độ | Bằng chứng |
|---|---|---|---|
| D1 | `ConsistencyLoss` = **2 × Eq. (3)**: mã chia cho N(N−1)/2, bài báo chia cho N(N−1). Hướng gradient không đổi (tương đương λ3 = 20 nếu theo Eq. 3), nhưng giá trị loss không khớp bài báo | Trung bình | Test `test_idp_loss_matches_paper_equation_3` (XFAIL) |
| D2 | Biến thể chỉ là lật, xoay, đổi màu, cắt; bài báo nói "khác tư thế, biểu cảm". Danh tính có ≥ 2 ảnh không tạo biến thể | Trung bình | `lib/augmentations.py`, `anonymize.py :: main` |
| D3 | Có thêm bước tối ưu latent 150 bước sau e4e, và chỉ tối ưu tầng 3–7. Bài báo chỉ dùng $E(x_r)$ và cập nhật $z_p$ | Thấp | `invert.py :: _pivot_tune`, `LatentCode` |
| D4 | Luồng A không có key dạng seed: key = ảnh giả gán ngẫu nhiên; kho ảnh giả sinh không có seed | Trung bình | `create_fake_dataset.py`, `pair_unique.py` |

## 5.2. Lỗi hoặc rủi ro trong mã

| Mã | Mô tả | Hậu quả | Bằng chứng |
|---|---|---|---|
| B1 | Thiếu file latent nghịch đảo hoặc latent giả → `CelebAHQ` / `VGGFace2` trả **tensor 0**, không báo lỗi | `anonymize.py` vẫn chạy và tối ưu từ mã 0, cho ảnh sai mà không ai biết | `test_celebahq_returns_zero_latent_when_inversion_missing` |
| B2 | Latent nghịch đảo lưu và đọc theo **tên file**, không kèm thư mục danh tính | Với VGGFace2 (tên trùng như `0001_01.jpg`), người thứ hai bị bỏ qua khi nghịch đảo (vì file đã tồn tại) và dùng latent của người thứ nhất | `test_vggface2_same_filename_in_two_identities_shares_one_latent` |
| B3 | `invert.py` luôn dùng lớp `VGGFace2`; `anonymize.py` luôn dùng `CelebAHQ` (đối số `subset='test'` bị bỏ qua ở chế độ danh tính) | `--dataset` chỉ đổi đường dẫn, không đổi cách đọc; dễ hiểu nhầm là đang chạy tập test | `invert.py :: run`, `anonymize.py :: main` |
| B4 | `anonymize.py` tạo `AttrLoss(feat_ext='farl')` không truyền `use_cuda` (mặc định `True`) | Chạy trên máy không GPU hoặc với `--no-cuda` sẽ lỗi khi đưa FaRL lên CUDA | `anonymize.py :: main` |
| B5 | `pair_nn.py` và `pair_unique.py` ghi **cùng tên** `random_nn_map_<dataset>.json`; `create_fake_dataset.py` xoá thư mục cũ trước khi sinh | Dễ ghi đè mất file map hoặc kho ảnh giả đã sinh | Mã nguồn |
| B6 | Không cố định seed cho augmentation, kho ảnh giả, PyTorch | Không tái lập chính xác được kết quả giữa các lần chạy (đề Seminar 2 yêu cầu cố định random seed) | Mã nguồn |

# 6. Kiểm thử

## 6.1. Cách tổ chức

- Thư mục: `tests/` ở gốc repo. `tests/conftest.py` thêm `Source/` vào `sys.path`. Nếu máy chưa có `lpips` / `clip` thì thay bằng module rỗng (các test không gọi tới hai thư viện này).
- **Không tải trọng số pretrained.** Với các hàm phụ thuộc mạng (ArcFace, FaRL, e4e), test thay bộ trích đặc trưng bằng hàm giả có đầu ra biết trước, để so kết quả của hàm với giá trị tính tay. Như vậy test kiểm tra đúng **phần tính toán** của hàm, độc lập với trọng số.
- Mỗi file test ứng với một nhóm chức năng. Mỗi hàm có ít nhất 1 test với dữ liệu đúng và kết quả mong đợi, và một số luồng lỗi quan trọng được thêm test riêng.
- Chạy: `bash tests/run_tests.sh` (từ gốc repo). Log được ghi vào `tests/test_report.log`.

## 6.2. Môi trường chạy test

Máy cá nhân macOS (Apple Silicon, chạy CPU): Python 3.9.6, PyTorch 2.8.0, torchvision 0.23.0, NumPy 2.0.2, OpenCV 5.1.0, pytest 8.4.2. Bộ test cũng đã chạy cho cùng kết quả trên môi trường Linux với Python 3.13 và PyTorch 2.16. Seed cố định `torch.manual_seed(0)` cho mỗi test. Log trong `tests/test_report.log` là lần chạy trên máy macOS.

## 6.3. Kết quả

**Tổng: 37 test, 36 passed, 0 failed, 1 xfailed.**

| File test | Hàm được kiểm thử | Passed | Failed | Xfailed |
|---|---|---|---|---|
| `test_loss_anonymity.py` | `IDLoss.forward` (L_anon) | 3 | 0 | 0 |
| `test_loss_identity_preservation.py` | `ConsistencyLoss.forward` (L_idp) | 2 | 0 | 1 |
| `test_loss_attribute.py` | `AttrLoss.forward` (L_attr) | 2 | 0 | 0 |
| `test_latent_mixing.py` | `LatentCode` (Eq. 1, đóng băng tầng, lưu/tải, lỗi cấu hình) | 5 | 0 | 0 |
| `test_key_mapping.py` | `_key_to_seed`, `_safe_key_tag`, `get_w` + truncation | 4 | 0 | 0 |
| `test_augmentations.py` | `ImageAugmenter` | 2 | 0 | 0 |
| `test_inversion_helpers.py` | `_get_latents`, `_pivot_tune`, `_generate_noise` | 4 | 0 | 0 |
| `test_preprocessing.py` | `_ffhq_quad_from_68`, `FaceAligner._warp`, `_centre_crop` | 4 | 0 | 0 |
| `test_auxiliary.py` | `tensor2image`, `anon_exp_dir`, `_build_optimizer` + `MultiStepLR`, `collate_fn` | 5 | 0 | 0 |
| `test_pairing_and_dataset.py` | `pair_unique.main`, `CelebAHQ`, `VGGFace2` (luồng lỗi B1, B2) | 5 | 0 | 0 |
| **Tổng** | | **36** | **0** | **1** |

Ý nghĩa kết quả:

- Không có hàm nào tính sai so với chính mô tả trong mã (docstring).
- **1 xfail** là test `test_idp_loss_matches_paper_equation_3`. Test này khẳng định `ConsistencyLoss` phải bằng đúng Eq. (3) của bài báo. Nó được đánh dấu `xfail(strict=True)` vì mã cho giá trị gấp 2 lần (D1). Nếu sau này mã được sửa cho khớp bài báo, test sẽ chuyển thành XPASS và pytest báo lỗi để nhắc bỏ dấu xfail.
- Hai test của B1 và B2 **pass** vì chúng ghi nhận đúng hành vi hiện tại của mã. Hành vi này là lỗi thiết kế cần sửa.

## 6.4. Giới hạn của bộ test

- Không có test cho **hàm tính độ đo**, vì mã gốc không có hàm nào (xem mục 16 ở Bảng 3).
- Không chạy end-to-end `anonymize.py` / `protect_face.py`, vì cần trọng số pretrained (vài GB) và GPU. Vòng lặp tối ưu nằm trong hàm `main` nên không tách ra test riêng được; các thành phần của nó đã được test riêng lẻ.

# 7. Việc cần nhóm cân nhắc tiếp

1. **Viết module đánh giá** (PSR, EER, AUC, TAR@FAR, cặp genuine/impostor, chọn ngưỡng trên tập riêng). Đây là phần đề Seminar 2 bắt buộc mà mã gốc không có.
2. Sửa B1 (báo lỗi khi thiếu latent thay vì trả 0) và B2 (lưu latent theo `<danh tính>/<tên file>`) **trước khi** chạy tái lập trên VGGFace2.
3. Sửa B4 (truyền `use_cuda` cho `AttrLoss` trong `anonymize.py`) nếu chạy thử trên máy không có GPU.
4. Thêm cố định seed (`random`, `numpy`, `torch`) cho `create_fake_dataset.py`, `anonymize.py`, `ImageAugmenter` (B6).
5. Thống nhất cách ghi L_idp và λ trong báo cáo nhóm: nêu rõ mã dùng hệ số gấp 2 so với Eq. (3) (D1), và λ đặt theo tên như phần Implementation Details.
6. Xác nhận nguồn gốc `protect_face.py` để ghi đúng phần "mã nhóm tự viết / kế thừa" trong README.
