# Notebook tái lập FaceAnonyMixer

Chạy lại các thực nghiệm E1–E11 của bài *FaceAnonyMixer: Cancelable Faces via Identity Consistent Latent Space Mixing*
(M. T. Alam, F. Shamshad, F. Karray, K. Nandakumar, IJCB 2025, [arXiv:2508.05636](https://arxiv.org/abs/2508.05636)).
Danh sách và lý do gom nhóm thực nghiệm nằm ở [`experiment_plan.md`](experiment_plan.md).

**Trạng thái: đã chạy xong subset cả năm notebook (28–29/12/2026); bản full đã có E1, E3, E4 (30–31/12/2026).** Số liệu và
nhận xét: [`results_subset.md`](results_subset.md), [`results_full.md`](results_full.md).

| Notebook | Nội dung | Cần chạy trước |
|---|---|---|
| `00_prepare.ipynb` | Trọng số, đo VRAM và tốc độ, dữ liệu, tập ngưỡng, inversion, fake pool | – |
| `01_single_key.ipynb` | E1 (Tab. 1), E2 (chỉ trích số), E3 (Tab. 5, Fig. 8, 9), E4 (FID) | 00 |
| `02_multi_key.ipynb` | E5 (Tab. 2), E6 (Fig. 5), E7 (Tab. 6) | 00, 01 |
| `03_ablation.ipynb` | E8, E9, E10 (Fig. 7, 11–13) | 00, 01 |
| `04_inversion_attack.ipynb` | E11 (Tab. 4, Fig. 6, 14) | 00, 01 |

Notebook chỉ gọi hàm; phần cài đặt nằm trong `Source/utils/`.

## Cách chạy

### Chuẩn bị một lần

1. Nhánh `exp/seminar2-reproduction` phải có trên GitHub, vì notebook clone mã từ đó.
2. Tạo token tại trang tài khoản Kaggle. Trong Colab, mở **Secrets** (biểu tượng chìa khóa), thêm `KAGGLE_API_TOKEN` và sửa
   `KAGGLE_SECRETS` trong cell tham số. Không ghi token vào notebook.
3. Kiểm tra dung lượng Google Drive. Trọng số, `CelebAMask-HQ.zip`, ảnh và latent đều được lưu ở `DRIVE_ROOT`.

### Mỗi lần chạy

1. Mở notebook trên Colab, chọn runtime GPU **A100** (cần Colab Pro). Dùng cùng loại GPU cho cả năm notebook. Nếu đổi loại
   GPU, đổi `DRIVE_ROOT` ở cả năm notebook sang thư mục mới rồi chạy lại từ 00, để không dùng lẫn latent cũ.
2. Sửa cell tham số nếu cần, rồi chạy lần lượt từ trên xuống. Thứ tự: 00, 01, sau đó 02, 03, 04 theo thứ tự bất kỳ.
3. Khi Colab ngắt, mở lại và chạy từ đầu notebook. Latent, ảnh bảo vệ và embedding đã xong được dùng lại từ Drive.
4. Xóa output trước khi commit, vì output có ảnh khuôn mặt.

### Chuyển từ subset sang full

Chỉ sửa `SCOPE = "full"` trong cell tham số của **từng** notebook, rồi chạy lại từ 00. `SCOPE`, `INV_STEPS` và các trọng số
loss phải giống nhau ở cả năm notebook; notebook sau sẽ dừng nếu thiếu kết quả hoặc nếu tham số loss lệch.

Chạy subset và xem bảng ước lượng thời gian ở 00 trước khi chuyển sang full. Ở bản full, các phần tốn thêm lượt bảo vệ
được tự tắt: khóa chung của E3, E7, E9, E10. Nếu thiếu thời gian, đặt `RUN_MAPPER = False` ở notebook 04 trước tiên.

### So inversion 0 và 150 bước

Trên subset, notebook 00 chạy cả hai và hiển thị ảnh tái tạo cạnh nhau. Để so PSR, chạy lại notebook 01 với
`INV_STEPS = 150`; kết quả được lưu với tên riêng.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `torch.load từ chối checkpoint` ở notebook 00 | Đặt `TORCH_LOAD_COMPAT = True` ở cả năm notebook rồi chạy lại. Tùy chọn này cho phép checkpoint thực thi mã khi nạp; chỉ dùng với file đã khớp SHA-256. |
| Hết VRAM khi bảo vệ | Dừng và báo nhóm. Không tự giảm số ảnh hay độ phân giải, vì sẽ khác phương pháp của bài. |
| Hơn 5% ảnh không phát hiện được mặt | Các ảnh đó chỉ được cắt giữa. Kiểm tra `face-alignment`, xóa thư mục được nêu trong thông báo rồi chạy lại. |
| `Provenance mismatch` hoặc `missing provenance file` | Thư mục được tạo với seed, khóa hoặc latent khác. Xem nội dung trước, rồi mới xóa đúng thư mục được nêu. |
| Cache embedding `mismatch` | Ảnh hoặc trọng số đã đổi. Xóa đúng file `.npz` được nêu trong `experiments/results/embeddings/`. Lỗi này xảy ra ở notebook 01 khi chuyển từ subset sang full trên cùng `DRIVE_ROOT`: tập ngưỡng trùng tên nhưng ảnh đã được căn chỉnh lại. Khi đó chuyển các file `*-threshold-aligned-*.npz` sang thư mục khác. |

**Nếu xóa và tạo lại `experiments/<hash>`, phải xóa cả thư mục tương ứng trong `<out_dir>/latent_replacement/`**
(ở đây là `experiments/attack/latent_replacement/`). `latent_replacement` nhận latent đã lưu theo *đường dẫn* ảnh bảo vệ,
không theo nội dung, nên sẽ dùng lại latent của ảnh cũ mà không báo lỗi. Thư mục cần xóa có trường `protected_dir`
trong `meta.json` trỏ tới `experiments/<hash>` đó.

## Nơi lưu kết quả

Đường dẫn tính từ `Source/`. `experiments`, `datasets/inv_pivot` và `datasets/fake` là liên kết tới `DRIVE_ROOT`.

| Đường dẫn | Nội dung |
|---|---|
| `experiments/<hash>/data/<id>/<stem>.jpg` | Ảnh đã bảo vệ |
| `experiments/results/*.json` | Tham số, môi trường, commit và số đo của từng lần chạy |
| `experiments/results/embeddings/*.npz` | Embedding, mỗi cặp (thư mục ảnh, mô hình FR) một file |
| `experiments/results/figures/*.png` | ROC, phân phối điểm, D_sys |
| `experiments/attack/` | Ảnh tái tạo của E11 |

Dữ liệu thô giải nén ở ổ cục bộ của Colab và mất khi ngắt runtime. Chỉ ảnh kiểm thử, tập ngưỡng và `CelebAMask-HQ.zip`
được chép lên Drive.

## Môi trường

| Mục | Giá trị |
|---|---|
| GPU (subset) | A100-SXM4-40GB cho notebook 00–02; L4 cho 03–04 |
| GPU (full, notebook 00–01) | A100-SXM4-40GB |
| Trên Colab | Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0 |
| `pytorch-fid` | 0.3.0 |
| `face-alignment` | 1.5.0 |
| `lpips` | 0.1.4 |
| `gdown` | ≥ 5.2, < 6 |
| `clip` | openai/CLIP, commit `d05afc4` |
| `facenet-pytorch` | 2.6.0, cài bằng `--no-deps` |
| Kiểm thử trên máy local | Python 3.12.10, PyTorch 2.16.0 (CPU) |

`torch`, `torchvision` và `numpy` dùng bản có sẵn của Colab, không ghim. Notebook dừng nếu `pip` làm đổi phiên bản `torch`.

Chạy test từ thư mục gốc của repo: `python -m pytest tests -q`.

### Seed

| Dùng cho | Seed |
|---|---|
| Fake pool, tối ưu latent, lấy mẫu tập ngưỡng, chia fold của mapper | 42 |
| Khóa 1 đến 5 | 42, 43, 44, 45, 46 |
| Chọn ảnh VGGFace2 | 42 |

Chỉ đổi khóa bằng `key_seed`, không đổi `SEED`.

## Giao thức đánh giá

- **Ngưỡng.** Chọn trên tập riêng gồm 1.500 ảnh gốc mỗi dataset, không trùng người với tập kiểm thử bản full, kể cả khi
  chạy subset. Tính riêng cho từng mô hình FR và dataset, tại FMR 0.1%, 0.01% và 0.001%.
- **PSR.** Tỉ lệ cặp có cosine < ngưỡng. E1, E7: ảnh bảo vệ với ảnh gốc. E5: khóa 1 với khóa 2. E11: ảnh tái tạo với ảnh gốc.
- **Baseline.** EER, AUC và D_sys được đo thêm trên ảnh gốc chưa bảo vệ.
- **Cả 4 mô hình FR** được báo cáo cho EER, AUC và D_sys, vì bài không nêu dùng mô hình nào.

## Đọc kết quả cho đúng

- **`irse50` không phải đánh giá black-box.** Trọng số đánh giá trùng với ArcFace IR-SE50 trong L_anon và L_idp;
  chỉ khác cách căn chỉnh ảnh. Phương pháp đã tối ưu trực tiếp để đánh lừa chính model này.
- **PSR trong Tab. 1, 2, 4 của bài giảm khi FMR nhỏ đi, ngược với định nghĩa của chính bài.** Xem mục 3 của
  `results_subset.md` trước khi so số.
- **Subset không dùng để so với bài báo.** 10 người mỗi bộ chỉ đủ để kiểm tra notebook chạy được.
- **D_sys trên subset bị lệch lên, không dùng để kết luận.** Quá ít cặp mated so với 100 bin, nên nhiều bin chỉ có mated và
  bị tính là liên kết được hoàn toàn.
- **Mapper (E11b) học chưa đủ cũng cho PSR cao.** Xem epoch, số bước và val L1 trước khi kết luận.
- **Ảnh không phát hiện được mặt** được cắt giữa trước khi đưa vào mô hình FR, có thể làm PSR cao lên. Số ca được in và lưu.

## Thay đổi so với bài báo hoặc code gốc

| Thay đổi | Lý do |
|---|---|
| Inversion 0 bước (chỉ e4e); code gốc chạy 150 | Bài chỉ mô tả e4e. Có so với 150 bước trên subset |
| Căn chỉnh VGGFace2 trước khi bảo vệ | Code gốc đọc lại ảnh thô trong hàm loss nên vùng mặt bị lệch |
| Fake pool 2.000 thay cho 60.000, tắt trích đặc trưng | Ghép khóa ngẫu nhiên, chỉ cần ít nhất 307 khuôn mặt |
| Cố định seed khi sinh pool và tối ưu | Code gốc không cố định |
| Ngưỡng chọn trên tập riêng | Bài không nêu tập; đề bài yêu cầu không dùng tập kiểm thử |
| Báo cáo cả khóa riêng và khóa chung ở E3 | Code gán mỗi người một khuôn mặt giả, còn Fig. 9 và 10 nói về khóa chung |
| Không chạy Face++ (E2) | Cần API key và phải gửi ảnh khuôn mặt cho bên thứ ba |
| E11 tách thành thay latent và mapper | Bài gắn Tab. 4 với mapper, không ghi rõ có gồm thay latent |

Giả định của nhóm ở chỗ bài báo không nêu:

- Dừng khi hơn 5% ảnh không phát hiện được mặt.
- Mapper: pix2pix, 5 fold theo người, 20 epoch, batch 8, lr 2e-4, λ của L1 là 100.
- E7 và ablation dùng CelebA-HQ; E7 đo tại FMR 0.1%, Std tính với `ddof=0`.
- FID dùng `pytorch-fid` ở 256×256. Bài không nêu công cụ và dataset của số 37.73.

## Kết quả

Số của bài báo nằm trong bảng của từng notebook, ở cột "Bài báo". Không điền số vào đây khi chưa có file JSON tương ứng.

Tóm tắt; bảng đầy đủ ở [`results_subset.md`](results_subset.md) và [`results_full.md`](results_full.md). Subset chỉ xác nhận notebook chạy được.

| Thực nghiệm | Subset | Full |
|---|---|---|
| Giây mỗi lượt, VRAM đỉnh (A100, 6 ảnh) | 0,22 giây; 11,8 GB | – |
| E1 – PSR, Tab. 1 | 100% ở mọi ô | Trung bình 99,88 / 100 / 100% |
| E2 – Face++, Tab. 3 | Không chạy | Không chạy |
| E3 – EER, Tab. 5 | Khóa riêng: CelebA-HQ 0%, VGGFace2 0,5–2,6%. Khóa chung: 5,5–7,3%, 3,0–9,0% | Khóa riêng: CelebA-HQ 0,1–0,6%, VGGFace2 0,5–2,0%. Khóa chung: chưa chạy |
| E4 – FID | 96,06 và 192,84 | 56,52 và 99,76 |
| E5 – PSR giữa hai khóa, Tab. 2 | Trung bình 52,09 / 69,78 / 83,76% | Chưa chạy |
| E6 – D_sys, Fig. 5 | CelebA-HQ 0,44–0,57; VGGFace2 0,26–0,34 | Chưa chạy |
| E7 – 5 khóa, Tab. 6 | 100% cả 5 khóa | Không có trong kế hoạch |
| E8 – bỏ L_idp | EER 12,5–13,9% (đủ loss: 0%) | Chưa chạy |
| E9 – bỏ L_attr | EER 0%, PSR 100%; ngoại hình thay đổi | Không có trong kế hoạch |
| E10 – bỏ L_anon | PSR 5,3–31,6% (đủ loss: 100%) | Không có trong kế hoạch |
| E11a – thay latent | PSR 97,37–100% | Chưa chạy |
| E11b – mapper | PSR 98–100%, mapper học chưa đủ nên chưa kết luận | Chưa chạy |

## Nguồn mã và khai báo dùng AI

- Mã sinh ảnh trong `Source/` (trừ `Source/utils/`) lấy từ mã nguồn của tác giả,
  [talha-alam/faceanonymixer](https://github.com/talha-alam/faceanonymixer), giấy phép MIT.
- `Source/utils/`, `tests/` và các notebook do nhóm bổ sung, **viết với sự hỗ trợ của công cụ AI** (Claude).
  Thành viên nhóm chịu trách nhiệm đọc hiểu, chạy và kiểm tra kết quả.
- Số liệu "bài báo" được chép từ PDF. Test kiểm tra trung bình của Tab. 1, 2, 6 và Std của Tab. 6 khớp với số in trong bài.
- Không đưa ảnh khuôn mặt, dataset, trọng số hay token lên GitHub.
