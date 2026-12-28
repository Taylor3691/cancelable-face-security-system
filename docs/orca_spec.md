# Spec phân việc: tái lập thực nghiệm FaceAnonyMixer (issue #7)

Dành cho các LLM worker chạy trong Orca và người điều phối. Hạn nộp: 23h 30/12/2026.

Mỗi worker đọc **mục 1 đến 4** và **task của mình** ở mục 5. Bối cảnh đầy đủ về 11 thực nghiệm (E1–E11) nằm ở `notebooks/experiment_plan.md`.

## 1. Mục tiêu và giới hạn

Tạo bộ notebook Colab chạy lại các thực nghiệm của bài FaceAnonyMixer (`2508.05636v1.pdf`), cùng các hàm đi kèm trong `Source/utils/`. Mã gốc chỉ có phần sinh ảnh, **không có phần đánh giá**, nên phần đó phải viết mới.

**Worker viết code và test trên CPU. Người dùng chạy notebook trên Colab T4.** Máy local chỉ có GTX 1650 4GB: không tải dataset, không tải trọng số lớn, không thử chạy pipeline đầy đủ.

## 2. Quy tắc chung

1. **Không bịa số liệu.** Notebook giao nộp có output rỗng. Không điền kết quả "dự kiến" vào notebook, README hay docstring. Số của bài báo phải ghi rõ là "bài báo".
2. **Chỉ sửa file mình sở hữu** (mục 5). Không sửa file có sẵn trong `Source/` (`anonymize.py`, `invert.py`, `lib/`, ...): issue #6 đang đối chiếu chúng với bài báo. Cần đổi hành vi thì bọc bên ngoài. Nếu không bọc được thì dừng và báo.
3. **Không đổi giao diện ở mục 4.** Thấy sai thì báo người điều phối, không tự sửa.
4. Không commit ảnh khuôn mặt, dataset, trọng số, API key hay token. Không gửi ảnh ra dịch vụ ngoài.
5. Docstring ngắn cho mỗi hàm public: đầu vào, đầu ra, công thức hoặc mục bài báo tương ứng. Thành viên nhóm phải hiểu được code để trả lời vấn đáp.
6. Chỗ bài báo không nêu: chọn cách hợp lý, ghi vào phần báo cáo "Giả định", không im lặng.
7. Mỗi task một nhánh, tách từ `exp/seminar2-reproduction` (hoặc commit mà người điều phối chỉ định). Commit nhỏ, theo từng phần việc, message rõ ràng. **Không push, không tự merge.**

### Môi trường
- Mã gốc dùng đường dẫn tương đối (`models/pretrained`, `datasets`, `experiments`), nên **thư mục làm việc khi chạy phải là `Source/`**. Module mới import dạng `from utils.metrics import ...`.
- Test đặt ở `tests/test_utils_<module>.py`, chạy từ root repo: `python -m pytest tests/test_utils_<module>.py -q`.
- Python mặc định trên máy local chưa có `torch` và `pytest`. Người điều phối tạo **một** môi trường ảo dùng chung, ngoài repo, gồm: `torch` và `torchvision` bản CPU, `numpy`, `scipy`, `scikit-learn`, `Pillow`, `opencv-python-headless`, `matplotlib`, `tqdm`, `nbformat`, `pytest`. Ghi đường dẫn của nó vào prompt giao việc.
- `lib/__init__.py` import cả `clip` (qua `attr_loss.py`), nên module mới chỉ import từ `lib` bên trong hàm; test dùng module giả khi cần.
- Test không được cần GPU, mạng hay trọng số. Import thư viện nặng (`clip`, `lpips`, `face_alignment`, `facenet_pytorch`) bên trong hàm để module vẫn import được khi thiếu chúng.
- `Source/.gitignore` bỏ qua `*.log`, `*.pth`, `datasets`, `experiments`. Log cần giữ thì ghi JSON.

## 3. Bẫy trong mã gốc (đã xác minh bằng cách đọc code)

| # | Bẫy | Cách xử lý bắt buộc |
|---|---|---|
| B1 | `pair_unique.py` ghi cùng tên map dù đổi `--seed`. `anon_exp_dir` băm theo tham số, không theo nội dung map. Khóa 2 trùng thư mục khóa 1, mọi ảnh bị bỏ qua, không báo lỗi. | Tên map chứa mode và seed khóa. Map phải nằm **trong** thư mục fake pool, vì code lấy `dirname(map)` làm gốc pool. |
| B2 | `invert.py` ghi vào `datasets/inv_pivot/<dataset>/` và bỏ qua latent đã có. Đổi số bước hoặc đổi ảnh vẫn nhận latent cũ. | Mỗi cấu hình dùng một **tên biến thể dataset** riêng (4.1). |
| B3 | `anonymize.py` đọc lại ảnh trong dataset root chứ không dùng ảnh đã căn chỉnh của `invert.py`; ArcFace lại cắt vùng mặt cố định. VGGFace2 vì vậy bị lệch. | Sau inversion, dựng root mới từ `aligned/<stem>_aligned.jpg`, rồi trỏ biến thể sang root đó. Không căn chỉnh hai lần. Chỉ đăng ký biến thể sau khi inversion xong, không bao giờ trỏ nó vào ảnh thô. **Ngoại lệ E11:** `invert.py` luôn căn chỉnh, nên không dùng nó cho ảnh đã bảo vệ; T6 đưa thẳng ảnh vào encoder e4e. |
| B4 | `create_fake_dataset.py` xóa thư mục output nếu đã có, kéo theo cả các map bên trong. | Kiểm tra pool trước; đã đủ thì không gọi lại. |
| B5 | `create_fake_dataset.py` và `anonymize.py` không cố định seed. | Gọi `set_seed` ngay trước mỗi lần chạy. |
| B6 | `anonymize.py` bỏ qua từng ảnh đã có latent. Nếu ngắt giữa lúc lưu một người, lần sau chỉ tối ưu ảnh còn thiếu, L_idp sai nhóm. | Trước khi chạy tiếp, xóa output của người nào chưa đủ ảnh. |
| B7 | `anonymize.py` và `pair_unique.py` chỉ nhận dataset có trong `DATASETS`. | `choices` được tạo lúc gọi hàm, nên đăng ký biến thể vào dict `lib.config.DATASETS` trước khi gọi `main()` cùng tiến trình. |
| B8 | `anonymize.py` tối ưu đồng thời mọi ảnh của một người ở 1024px, có thể hết VRAM trên T4. | Đo VRAM ở subset. Hết VRAM thì báo, không tự giảm độ phân giải hay số ảnh. |
| B9 | Seed không nằm trong tên thư mục fake pool và `experiments/<hash>`. Đổi `seed` vẫn nhận kết quả cũ. | Ghi nguồn gốc vào `pool_meta.json` (seed, số mẫu) và `protection_meta.json` (seed, SHA-256 của key map và của các latent). Không khớp hoặc thiếu file thì báo lỗi, không tự xóa. |
| B10 | `DATASETS` chỉ nằm trong bộ nhớ. Notebook chạy kernel mới sẽ không thấy biến thể. | Mỗi notebook gọi lại `run_inversion` với cùng tham số. Khi đã đủ latent, hàm chỉ đăng ký lại, không nạp model. |

## 4. Giao diện chung (đã chốt)

### 4.1 Quy ước
- **Biến thể dataset:** `<dataset>-<scope>-inv<steps>`, ví dụ `celebahq-subset-inv0`. Scope là `subset` hoặc `full`.
- **Khóa:** khóa 1 đến 5 ứng với seed 42, 43, 44, 45, 46. Mode `per_identity` (mỗi người một khuôn mặt giả, như code gốc) hoặc `shared` (mọi người chung một khuôn mặt giả, như Fig. 9 và 10).
- **Tên map:** `random_nn_map_<variant>_<mode>_seed<seed>.json`, nội dung `{"<id>/<file>.jpg": "<hash>/image.jpg"}`.
- **Ảnh gốc để đánh giá:** root đã căn chỉnh, cố định tại `datasets/aligned/<variant>`, chứa `train/<id>/<stem>.jpg`.
- **Tập ngưỡng:** `datasets/<dataset>-threshold-aligned-n<N>-seed<seed>-<hash>/<id>/<stem>.jpg`, ảnh đã căn chỉnh 256×256.
- **Ảnh tái tạo (E11):** `<out_dir>/latent_replacement/<tag>/reconstructed` và `<out_dir>/mapper/<tag>/reconstructed`. Latent của ảnh đã bảo vệ lưu riêng theo biến thể, số bước, thư mục thí nghiệm và key map.
- **Ảnh đã bảo vệ:** `experiments/<hash>/data/<id>/<stem>.jpg`.
- **`EmbeddingSet`:** dict gồm `emb` (float32, N×D, chuẩn hóa L2), `ids` (list N), `stems` (list N). Lưu dạng `.npz`.
- **Điểm so khớp:** cosine; càng cao càng giống. "Khớp" khi `score >= threshold`.

### 4.2 Chữ ký hàm

```python
# utils/common.py  (T1)
set_seed(seed: int = 42) -> None                      # random, numpy, torch, cuda
print_env() -> dict                                   # in GPU, VRAM, Python, torch, CUDA; báo lỗi nếu khác 1 GPU
register_dataset(variant: str, root: str) -> None     # ghi vào lib.config.DATASETS
call_main(module_name: str, argv: list[str]) -> None  # gọi main() của script gốc, khôi phục sys.argv kể cả khi lỗi
save_run(name: str, params: dict, metrics: dict, out_dir: str) -> str   # JSON: thời gian, commit, env, tham số, kết quả
class GpuTimer                                        # context manager; .seconds, .peak_vram_gb

# utils/data.py  (T2)
prepare_subset(dataset: str, scope: str) -> str                       # trả root ảnh thô
prepare_threshold_set(dataset: str, exclude_ids: set[str], n_images: int, seed: int = 42) -> str
                                                                      # luôn loại thêm toàn bộ người của tập full; ảnh đã căn chỉnh
run_inversion(variant: str, raw_root: str, num_steps: int) -> str     # trả datasets/aligned/<variant>, đã đăng ký; gọi lại khi đã đủ latent thì không nạp model
count_images(root: str) -> dict                                       # số người, số ảnh, lỗi phát hiện mặt

# utils/metrics.py  (T3)   chỉ numpy/scipy/sklearn
genuine_impostor_scores(a, b=None) -> tuple[np.ndarray, np.ndarray]   # a, b: EmbeddingSet
threshold_at_fmr(impostor: np.ndarray, fmr: float) -> float
psr(protected, reference, threshold: float) -> float                  # %, ghép theo (id, stem)
eer_auc(genuine, impostor) -> dict                                    # eer, auc, fpr, tpr
d_sys(mated, non_mated, omega: float = 1.0, bins: int = 100) -> dict  # d_sys, bin_centers, d_local, p_mated, p_non_mated
fid(real_dir: str, fake_dir: str) -> float                            # import torch bên trong hàm

# utils/fr_models.py  (T4)
FR_NAMES = ("irse50", "ir152", "facenet", "mobileface")
download_fr_weights() -> dict                                         # tên -> đường dẫn, sha256
embed_folder(root: str, model: str, cache: str | None = None) -> dict # EmbeddingSet; quét <root>/<id>/*.jpg

# utils/protect.py  (T5)
ensure_fake_pool(num_samples: int = 2000, seed: int = 42) -> str      # trả thư mục pool
make_key_map(variant: str, pool: str, key_seed: int, mode: str = "per_identity") -> str
run_protection(variant: str, key_map: str, *, epochs=50, lr=0.01, lambda_id=10.0,
               lambda_attr=0.15, lambda_consistency=10.0, seed: int = 42) -> str   # trả experiments/<hash>

# utils/attack.py  (T6)
latent_replacement(variant: str, protected_dir: str, key_map: str, num_steps: int, out_dir: str) -> str
train_mapper(protected_dir: str, original_root: str, out_dir: str, folds: int = 5, seed: int = 42, **hp) -> str

# utils/report.py  (T7)
show_table(rows, paper=None) -> None      # cột đo được, cột bài báo, cột chênh lệch
plot_roc(...), plot_scores(...), plot_unlinkability(...), show_grid(...)
```

Hàm trả thư mục ảnh của T6 giữ cấu trúc `<dir>/<id>/<stem>.jpg` để `embed_folder` dùng được ngay.

### 4.3 Định nghĩa phép đo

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

## 5. Các task

```
T1 ──> T2, T3, T4, T5, T6 (song song) ──> T7 ──> T8 ──> Người dùng chạy Colab
```

### T1. Nền tảng chung
- **Sở hữu:** `Source/utils/__init__.py`, `Source/utils/common.py`, `tests/conftest.py`, `tests/test_utils_common.py`
- **Làm:** các hàm `common.py`. `conftest.py` thêm `Source/` vào `sys.path`. `__init__.py` để trống.
- **Xong khi:** test chứng minh cùng seed cho cùng dãy số; `call_main` khôi phục `sys.argv` khi script lỗi; `save_run` ghi JSON đọc lại được; `print_env` báo lỗi khi không có GPU.

### T2. Dữ liệu và inversion
- **Sở hữu:** `Source/utils/data.py`, `tests/test_utils_data.py`
- **Đọc:** `scripts/prepare_dataset.py`, `invert.py`, `lib/aligner.py`, `lib/vggface2.py`
- **Làm:** gọi lại `prepare_dataset.py`. Full: CelebA-HQ 307 người / 1.215 ảnh, VGGFace2 300 người / 1.500 ảnh. Subset: 10 người mỗi bộ, VGGFace2 50 ảnh. `run_inversion` xử lý B2, B3 bằng cách gọi `PivotTuningInversion` với tên biến thể. Tập ngưỡng loại hợp của `exclude_ids` và toàn bộ người thuộc tập full, rồi căn chỉnh bằng `FaceAligner`.
- **Lưu ý:** `prepare_dataset.py` mặc định **di chuyển** ảnh rồi xóa thư mục giải nén; cần giữ lại để lấy tập ngưỡng. Tải VGGFace2 cần Kaggle token do người dùng cấp trên Colab.
- **Xong khi:** test với ảnh giả chứng minh root căn chỉnh giữ đúng id và stem; tập ngưỡng không trùng người với tập full, kể cả khi `exclude_ids` chỉ là của subset; inversion lỗi thì biến thể không được đăng ký; hai số bước khác nhau không dùng chung thư mục latent.

### T3. Độ đo
- **Sở hữu:** `Source/utils/metrics.py`, `tests/test_utils_metrics.py`
- **Làm:** toàn bộ `metrics.py` theo 4.3. `threshold_at_fmr` phải đảm bảo FMR thực tế không vượt mức yêu cầu, kể cả khi trùng điểm; cảnh báo khi số cặp nhỏ hơn 1/FMR. `psr` báo lỗi nếu thiếu cặp, không âm thầm bỏ qua.
- **Xong khi:** test có đáp án tính tay: phân phối tách hoàn toàn cho EER 0, AUC 1; hai phân phối giống hệt cho D_sys 0; tách hoàn toàn cho D_sys xấp xỉ 1; PSR trên ví dụ 4 ảnh; trường hợp trùng điểm ở ngưỡng.

### T4. Mô hình nhận dạng
- **Sở hữu:** `Source/utils/fr_models.py`, `tests/test_utils_fr_models.py`
- **Làm:** bốn mô hình FR. `Backbone` trong `lib/id_loss.py` hỗ trợ IR-SE50 và IR-152. Căn chỉnh bằng MTCNN như bài báo, dùng **cùng một cách** cho ảnh gốc và ảnh bảo vệ. Không phát hiện được mặt thì dùng center crop và đếm số ca. Ghi rõ kích thước đầu vào và chuẩn hóa của từng mô hình.
- **Trọng số:** bài không cho link. Tìm nguồn công khai, ghi URL, giấy phép và SHA-256; tải bằng hàm chạy trên Colab; đọc bằng `torch.load(..., weights_only=True)`. Không tìm được nguồn tin cậy thì báo, **không thay bằng mô hình khác**.
- **Xong khi:** test với model giả chứng minh embedding chuẩn L2, đúng thứ tự id/stem, cache đọc lại giống hệt. Báo cáo có bảng nguồn trọng số, và nêu IRSE50 đánh giá có trùng trọng số với ArcFace trong loss không.

### T5. Khóa và sinh ảnh bảo vệ
- **Sở hữu:** `Source/utils/protect.py`, `tests/test_utils_protect.py`
- **Đọc:** `anonymize.py`, `pair_unique.py`, `create_fake_dataset.py`, `lib/auxiliary.py`
- **Làm:** `ensure_fake_pool` tắt trích đặc trưng (`--no-clip --no-farl --no-dino --no-arcface`). `make_key_map` mode `per_identity` cho kết quả giống hệt `pair_unique.py` cùng seed. `run_protection` xử lý B1, B5, B6, B9, báo lỗi nếu thiếu latent (mã gốc âm thầm thay bằng vector 0), và kiểm tra số ảnh ra bằng số ảnh vào.
- **Xong khi:** test chứng minh hai khóa cho hai thư mục khác nhau; map khớp `pair_unique.py`; mode `shared` chỉ dùng một khuôn mặt giả; người bị dở dang được dọn, người đã đủ thì giữ nguyên.

### T6. Tấn công đảo ngược
- **Sở hữu:** `Source/utils/attack.py`, `tests/test_utils_attack.py`
- **Làm trước:** `latent_replacement`. Inversion ảnh bảo vệ thành `z` bằng encoder, không căn chỉnh lại (B3), rồi tái tạo từ `[z(0:2), z_f(3:7), z(8:17)]`, với `z_f` là latent của khóa.
- **Làm sau, có thể cắt nếu thiếu thời gian:** `train_mapper`, kiểu pix2pix, từ ảnh bảo vệ về ảnh gốc. Chia fold **theo người**; mỗi ảnh chỉ được tái tạo bởi model chưa thấy người đó.
- **Lưu ý:** phần chữ của bài gắn Tab. 4 với mapper, không ghi rõ có gồm thay latent hay không. Báo cáo riêng hai kiểu, không gộp số.
- **Xong khi:** test chứng minh ghép đúng 18 lớp (0–2, 3–7, 8–17), các fold không trùng người, output đúng cấu trúc thư mục.

### T7. Notebook và README
- **Phụ thuộc:** T1 đến T6 đã merge
- **Sở hữu:** `notebooks/*.ipynb`, `notebooks/README.md`, `notebooks/requirements-colab.txt`, `Source/utils/report.py`, `tests/test_utils_report.py`

| Notebook | Nội dung | Full |
|---|---|---|
| `00_prepare.ipynb` | Cài đặt, trọng số, dữ liệu, inversion, fake pool, tập ngưỡng; đo giây/lượt và VRAM | – |
| `01_single_key.ipynb` | E1, E3, E4; E2 chỉ trích số của bài, trừ khi nhóm trưởng quyết khác | E1 |
| `02_multi_key.ipynb` | E5, E6, E7 | E5 |
| `03_ablation.ipynb` | E8 (`lambda_consistency=0`), E9 (`lambda_attr=0`), E10 (`lambda_id=0`) | E8 |
| `04_inversion_attack.ipynb` | E11 | E11 |

- Cell code đầu tiên in thông tin GPU. Nếu cần clone repo trước, dùng `!nvidia-smi` ở cell đầu rồi `print_env()` sau khi clone.
- **Không có `def`, `class` hay `lambda` trong notebook**; chỉ gọi hàm.
- Đầu mỗi notebook có một cell tham số, gồm `SCOPE = "subset"` và `INV_STEPS`. Đổi sang full chỉ cần sửa cell này.
- Trước mỗi thực nghiệm có cell markdown: số E, tên bảng/hình trong bài, mô tả, bảng tham số.
- `datasets/`, `experiments/`, `models/pretrained/` lưu trên Google Drive để chạy tiếp khi Colab ngắt.
- Notebook 01 đến 04 gọi lại `run_inversion` ở phần đầu để đăng ký biến thể (B10). Notebook chỉ dùng seed mặc định 42 cho pool và tối ưu; đổi khóa bằng `key_seed` (B9).
- Notebook 01 đến 04 dừng với thông báo rõ nếu thiếu kết quả của notebook trước.
- README: cách chạy, phần cứng, phiên bản thư viện, seed, thay đổi so với bài báo và lý do, khai báo dùng AI. Số đo để `Chưa chạy`.
- **Xong khi:** mọi notebook qua `nbformat.validate`; test quét được rằng không có `def`/`class`/`lambda` và output rỗng; mọi hàm được gọi đều tồn tại và đúng chữ ký.

### T8. Review độc lập
- **Giao cho LLM khác với worker đã viết code.** Chỉ đọc, không sửa.
- **Kiểm tra:** từng bẫy B1–B10 đã xử lý và có test chưa; công thức PSR, EER, D_sys; không trùng người giữa tập ngưỡng, tập kiểm thử và fold; tham số notebook khớp `experiment_plan.md`; không có số liệu bịa.
- **Giao nộp:** danh sách lỗi theo mức nghiêm trọng, kèm `file:dòng` và cách tái hiện. Người điều phối trả lỗi về đúng chủ file.

## 6. Người điều phối

1. Merge T1 vào `exp/seminar2-reproduction` trước, rồi mới tạo worktree cho T2 đến T6.
2. Trước mỗi lần merge: chạy test của task và kiểm tra diff chỉ có file thuộc sở hữu.
3. Sau khi merge T2 đến T6: chạy `python -m pytest tests -q`, rồi mới giao T7.
4. Nhánh issue #6 cũng tạo file trong `tests/`; khả năng xung đột ở `tests/conftest.py`.

**Thiếu thời gian thì cắt theo thứ tự:** `train_mapper`, rồi các lần chạy full của E11, E8, E5. Không cắt phần subset.

**Đang chờ nhóm trưởng, không chặn việc viết code:**

| Câu hỏi | Mặc định tạm |
|---|---|
| Inversion 0 hay 150 bước | `INV_STEPS = 0`, có so sánh với 150 trên subset |
| Căn chỉnh VGGFace2 trước khi bảo vệ | Có |
| Chạy Face++ | Không, chỉ trích số của bài |

## 7. Prompt giao việc

Thay `<Tn>` bằng mã task và `<PYTHON>` bằng đường dẫn Python của môi trường ảo:

```text
Bạn nhận task <Tn> trong docs/orca_spec.md. Đọc mục 1 đến 4 và phần <Tn> ở mục 5,
sau đó đọc các file nguồn được nhắc tới trước khi viết code.

Chỉ tạo hoặc sửa các file <Tn> sở hữu. Giữ nguyên chữ ký hàm ở mục 4.2.
Chạy test bằng <PYTHON>.
Commit trên nhánh của bạn, không push, không merge.
Không tải dataset hay trọng số. Không ghi số liệu chưa đo được.

Nếu spec mâu thuẫn với code, hoặc cần sửa file ngoài phạm vi, hãy dừng và hỏi.

Khi xong, báo cáo:
1. File đã tạo và commit.
2. Lệnh test đã chạy và output thật.
3. Giả định đã chọn ở chỗ bài báo hoặc spec không nêu.
4. Phần chưa kiểm chứng được nếu không có GPU, trọng số hoặc dữ liệu.
```

Riêng T8, thay đoạn thứ hai bằng: `Chỉ đọc, không sửa file nào.`
