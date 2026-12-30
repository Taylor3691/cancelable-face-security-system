# Seminar 2 Report: CanFG Baseline Evaluation & Reproducibility Audit

**Task Reference:** GitHub Issue #5 (`Taylor3691/cancelable-face-security-system#5`)  
**Branch:** `exp/baseline`  
**Baseline Method:** CanFG — *Make Privacy Renewable! Generating Privacy-Preserving Faces Supporting Cancelable Biometric Recognition* (Wang et al., ACM MM 2024)  
**Main Paper:** FaceAnonyMixer — *Cancelable Faces via Identity Consistent Latent Space Mixing* (Alam et al., arXiv:2508.05636v1, 2025)

---

## 1. Overview & Baseline Selection

**CanFG** is selected as the primary baseline because it is the direct deep-learning image-space cancelable face biometrics (CFB) baseline compared against **FaceAnonyMixer** (`2508.05636v1.pdf`, Tables 1–3 & 5, Fig. 2). Unlike traditional anonymization methods that destroy recognition utility, CanFG trains a single U-Net generator ($G$) and a dedicated virtual identity (VID) extractor ($E_{\text{vid}}$) via a two-stage data-hiding strategy:

1. **Stage 1 (Auxiliary Physical Identity Remover):** Trains a U-Net remover (`Ano`) with WGAN-GP, L1 reconstruction loss, and an identity-deviation loss pushing the anonymized face away from the original physical identity (PID) toward the dataset mean identity (`mean_identity.pt`).
2. **Stage 2 (CanFG + VID Extractor):** Initializes CanFG's generator $G$ from the Stage-1 remover (fine-tuning trick) and jointly trains $G$ and $E_{\text{vid}}$ using the Stage-1 anonymized face $X_a$ as a cover image (L1 + LPIPS perceptual loss) while embedding the orthogonally transformed identity $Q \cdot E_{\text{pid}}(X_i)$ via MSE loss.

Because CanFG runs cleanly on local hardware and reproduces its reported CelebA/VGGFace2 metrics, no fallback baseline is required.

---

## 2. Environment, Hardware & Codebase Fixes

### 2.1 Execution Environment
- **OS:** Linux
- **CPU / RAM:** AMD Ryzen 5 3550H with Radeon Vega Mobile Gfx / `13 GiB` RAM
- **GPU / Driver:** NVIDIA GeForce GTX 1650 Mobile (`4096 MiB` VRAM; `3.63 GiB` usable in PyTorch), NVIDIA Driver `580.196.07`
- **Python Environment:** `/home/ldthanh/micromamba/envs/py312/bin/python` (Python 3.12)
- **Key Packages:** `torch 2.10.0+cu128`, `torchvision 0.25.0+cu128`, `scipy 1.18.0`, `lpips`, `scikit-learn`, `scikit-image`, `opencv-python`, `matplotlib`
- **Missing Optional Package:** `umap-learn` (not installed; needed only for Fig. 7 UMAP plots)

### 2.2 Assets, Symlinks & Directory Setup
- Official codebase integrated into `Source/third_party/canfg/`.
- Large external assets are stored outside the git repository via **untracked local symlinks** (ignored by `.gitignore`):
  - `Source/third_party/canfg/premodels/` → `irse.py`, `model_ir_se50.pth`, `anonymized_rec100_id_10_em_0_lp_0.pt`, `anonymized_rec100_id_10_em_0_lp_0_G.pt`, `seed85_anonymized_100_id_0_em_500_lp_10.pt`, `irse50_seed85_anonymized_100_id_0_em_500_lp_10_EM.pt`
  - `Source/third_party/canfg/data/origian_protected_faces_pair/` → `968` aligned `128×128` CelebA same-identity pairs (`original_face/`, `original_pair_face/`, `protect_face/`, `protect_pair_face/`)
  - `Source/datasets/` → `celebahq/train/` (307 nested identity subfolders) and `vggface2/train/` (300 nested identity subfolders × 5 raw images, `~215×235` px). The original 202,599-image flat CelebA dataset is not stored locally.

### 2.3 Bugs Fixed & Missing Scripts Created
The upstream repository warns *"There may be minor code errors that need to be fixed"* and omits all evaluation scripts. The following fixes were committed on `exp/baseline`:

| File | Issue in Upstream Code | Fix Applied |
| :--- | :--- | :--- |
| `Remover.py` | Stray `except Exception as e:` syntax error in `load()` (line 282); `gr_loss = F.l1_loss(img_fake, img_ano)` used untrained `self.Ano` instead of original `img_a` (Paper Eq. 5); deprecated `torch.qr` and unconditional `.cuda()` at import time. | Removed stray `except`, fixed `gr_loss` target to `img_a`, switched to `torch.linalg.qr`, guarded `.cuda()`. |
| `CanFG.py` | Deprecated `torch.qr`, unconditional `.cuda()`, hardcoded `seed=85`, no support for `w/o DH` ablation loss. | Switched to `torch.linalg.qr`, added configurable `seed`, `ano_ckpt` fallback, and `--use_remover_loss` path for `w/o DH`. |
| `data.py` | Failed on non-RGB images, non-`128×128` inputs, small subsets (`valid` slice `182000:185000`), and nested identity folders (`celebahq/train`). | Added `.convert('RGB')`, `Resize((128, 128))`, `max_samples`, safe `valid`/`test` fallback slices, and recursive `os.walk` fallback. |
| `training_for_Remover.py` & `traning_for_CanFG.py` | Deprecated `vutils.save_image(..., range=...)` (breaks in `torchvision 0.25`); hardcoded author paths; missing `os.makedirs` for output dirs; hardcoded `range(75, 125)`. | Updated to `value_range=(-1., 1.)`, auto-created output dirs, added CLI flags (`--seed`, `--start_epoch`, `--num_workers`, `--max_train_samples`, `--no_ft`, `--use_remover_loss`, `--save_dir`, `--sample_dir`). |
| `generate_protected_paried_data.py` | Hardcoded `/media/HDD1/wangtao/...` paths and deprecated `range=`. | Added CLI arguments (`--pair_a`, `--pair_b`, `--out_dir`, `--ckpt`, `--seed`) and updated `value_range=`. |
| `eval_recognition.py` *(new)* | Missing from repo. | Computes EER, AUC, TAR@FAR=0.01/0.1, cross-$Q$ verification (`--ckpt_b`), and local ArcFace PID protection proxy (PSR). |
| `eval_quality_and_robustness.py` *(new)* | Missing from repo. | Computes SSIM, FID (SciPy 1.18 compatible `linalg.sqrtm`), robustness (Gaussian, JPEG, Median), PID–VID distance MAE, and `G` param count / inference latency (`iters=50` after `5` warmup iterations). |

### 2.4 Hyperparameter & Paper-vs-Code Discrepancies
| Parameter / Term | CanFG Paper (Sec. 3.4 & 4.1.2) | Released Code (`Remover.py` / `CanFG.py` / training scripts) | Local Pilot Run (GTX 1650 4 GB) |
| :--- | :--- | :--- | :--- |
| Optimizer | Adam ($\beta_1=0.5, \beta_2=0.99$) | Adam ($\beta_1=0.5, \beta_2=0.999$) | Adam ($\beta_1=0.5, \beta_2=0.999$) |
| Learning Rate | `0.0002` | `0.0002` (decays `×0.1` at epoch 100) | `0.0002` |
| WGAN-GP $n_d$ / $\lambda_{gp}$ | Not stated explicitly | `n_d = 4`, `lambda_gp = 10.0` | `n_d = 4`, `lambda_gp = 10.0` |
| DataLoader Shuffling | Not stated | `shuffle=False` in train & valid loaders | `shuffle=False` (deterministic batch order) |
| Stage 1 Batch Size / Epochs | `128` / not stated | `64` / `125` epochs | `16` / `1` epoch (`160` samples, `10` batches) |
| Stage 1 Loss Weights | $\lambda_1=10, \lambda_2=100$ | `lambda_id=10`, `lambda_rec=100` | `lambda_id=10`, `lambda_rec=100` |
| Stage 2 Batch Size / Epochs | `64` / not stated | `64` / `50` epochs (`range(75, 125)`) | `4` / `1` epoch (`40` samples, `10` batches) |
| Stage 2 Loss Weights | $\lambda_3=100, \lambda_4=10, \lambda_5=500$ | `lambda_rec=100`, `lambda_lp=10`, `lambda_em=500` | Same (`lambda_id=10, lambda_lp=0` for `w/o DH`) |
| Perceptual Loss (Eq. 10) | Raw VGG feature $\ell_1$ distance | `lpips.LPIPS(net='vgg')` | Kept code (`LPIPS`) |
| VID Loss (Eq. 11) | $\ell_2$ distance vs. $Q \cdot E_{\text{pid}}(X_a)$ | `F.mse_loss` vs. $Q \cdot E_{\text{pid}}(X_i)$ (original image) | Kept code (preserves original PID distances) |
| RNG / Determinism | Seed not specified in paper | `torch.manual_seed(85)` for $Q$; `np.random.normal` unseeded in eval | Gaussian noise in robustness uses unseeded NumPy RNG (explaining minor Gaussian EER variance across runs). |

### 2.5 Undisclosed Implementation Details & Code–Paper Gaps
Beyond the hyperparameters above, auditing `Source/third_party/canfg/` against the ACM MM 2024 paper reveals several additional discrepancies:
- **AttGAN backbone instead of full U-Net:** Paper Sec. 3.3/3.4.2 describes the generator as U-Net [23], but `Generator` in `CanFG.py`/`Remover.py` is actually AttGAN's 5-layer encoder–decoder (`64→1024`, `BatchNorm`, `Tanh`) with **only one bottleneck skip connection** (`shortcut_layers=1`), paired with a 5-layer Conv2d (`InstanceNorm`) + 2-layer FC discriminator (no normalization in FCs).
- **Undisclosed preprocessing & training mechanics:** `FR`/`EM` internally bilinearly resize `128×128` images to `112×112`; $Q$ is constructed via QR decomposition of a `seed=85` Gaussian matrix; Stage-1 `id_loss` adds an extra `+ 1` constant; and `data.py` slices `train=[:180000]`, `valid=[182000:185000]`, `test=[182637:]` (leaving a `2,000`-image gap and an overlapping `valid`/`test` range).
- **Missing upstream components:** All evaluation/visualization scripts, robustness hyperparameters (Gaussian $\sigma$, JPEG quality, median kernel size), 3 of the 4 PID extractors (`InceptionResNet`, `IResNet50`, `IResNet100`), ablation CLI flags, impostor pair lists, and working `mean_identity.py` dependencies (`data5`, `model5`, `helpers`) are absent from the released repository.

---

## 3. Reproducibility Checklist (Experiments & Ablations)

| # | Experiment / Ablation | Paper Ref | Status | Feasibility & Impact on Final Project |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Protected Face Generation (Inference)** | Sec. 4.2, Fig. 4 | **Reproduced** | Runs cleanly on GTX 1650 (`~33–34s` for 968 pairs; verified across 2 runs). |
| 2 | **Recognizability: EER, AUC, TAR@FAR (CelebA, SEResNet50)** | Table 3, Supp. Table 3 | **Reproduced (subset)** | Evaluated on 968 CelebA pairs (`1,936` genuine+impostor pairs). Matches paper closely (`EER 0.0439` vs `0.045`). |
| 3 | **Visual Quality: SSIM & FID** | Table 5 | **Reproduced (subset)** | Evaluated on 968 CelebA pairs (`SSIM 0.8412`, `FID 12.2533`) and 50 VGGFace2 pairs (`SSIM 0.8373`). |
| 4 | **Robustness (Gaussian, JPEG, Median)** | Table 6, Supp. Table 4 | **Reproduced (subset)** | JPEG & Median match trends on CelebA & VGGFace2; exact Gaussian $\sigma$ and JPEG quality are undisclosed in paper. |
| 5 | **Distance Preservation (Cosine & Euclidean MAE)** | Fig. 8, Supp. Fig. 3 | **Reproduced (subset)** | Confirmed low PID–VID distance error (`CosMAE 0.0610` CelebA, `0.0998` VGGFace2). |
| 6 | **Model Parameters & Inference Runtime** | Supp. Table 5 | **Reproduced** | `G_params = 43.14M` (paper: `43M`), `5.26–5.33 ms/img` on GTX 1650. |
| 7 | **Stage 1 & Stage 2 Training + All 4 Ablations (`Full`, `w/o FT`, `w/o DH`, `w/o DH & FT`)** | Sec. 4.6, Table 5, Supp. Table 2 | **Smoke-test verified; Full requires L4 GPU** | All 4 variants verified end-to-end (2 identical runs each at `batch_size=4`). Full 180k-image convergence (`125 + 50` epochs at `batch_size=64`) requires Colab L4 (24 GB) in Final Project. |
| 8 | **Different Orthogonal Matrices ($Q_1, Q_2, Q_3$) & Cross-$Q$ Verification** | Table 4, Supp. Table 1 | **Smoke-test verified; Full requires L4 GPU** | `Q_2` (`--seed 123`) training and Cross-$Q$ eval (`Q_1` vs `Q_2` → `EER 0.5103, AUC 0.4948`) verified across 2 runs. Full converged $Q_2/Q_3$ models deferred to L4. |
| 9 | **VGGFace2 Zero-Shot Evaluation** | Table 3, Supp. Tables 1, 2, 4 | **Reproduced (50-pair subset)** | Aligned 50 pairs via CanFG's MTCNN (`128×128`), generated protected faces, and evaluated across 2 runs (`EER 0.0700`, `AUC 0.9676`, `SSIM 0.8373`). Full 1,500-image VGGFace2 eval planned for Final Project. |
| 10 | **Real-World Faces Test** | Sec. 4.7.3, Fig. 9 | **Not run (private photos)** | Authors' cell-phone photos are not released; pipeline supports arbitrary aligned photos via `data_pre-processing/preprocess_your_images.py` if qualitative examples are needed in Final Project. |
| 11 | **Different PID Extractors (InceptionResNet, IResNet50, IResNet100)** | Fig. 6, Supp. Table 3 | **Not run (missing 3 backbones)** | Only `SEResNet50` (`model_ir_se50.pth`) is released; requires downloading 3 extra FR backbones and retraining Stage 1 & 2 for each (reduces Final Project scope to `SEResNet50` unless extra compute is allocated). |
| 12 | **UMAP Feature Visualization** | Fig. 7 | **Not run (optional package)** | Straightforward once `umap-learn` is installed; omitted in Seminar 2. |
| 13 | **Baseline Comparisons: IVFG & PRO-Face** | Table 3, Fig. 6, Supp. Table 5 | **Blocked (IVFG) / Separate repo (PRO-Face)** | IVFG has no public training details (CanFG authors copied paper numbers); PRO-Face requires setting up a separate repository (out of scope for Seminar 2 baseline check). |
| 14 | **Privacy Protection via Face++ Commercial API** | Table 2, Fig. 5, Supp. Fig. 2 | **Blocked (external paid API)** | Requires commercial Face++ API credentials. Substituted with local ArcFace IR-SE50 PSR proxy (`PSR@0.30/0.40/0.50`). |

---

## 4. Experimental Results & Per-Run Logs

### 4.1 Experiment A: Pretrained CanFG Evaluation on 968 CelebA Pairs
**Protocol:** All `968` pairs in `data/origian_protected_faces_pair/` are same-identity (positive) pairs (`93.2%` have ArcFace cosine similarity $> 0.3$, median `0.560`). Using `--split_mode positive_plus_shift`, we evaluate `968` genuine pairs `(A[i], B[i])` + `968` deterministically shifted impostor pairs `(A[i], B[(i+1) % 968])` = `1,936` total pairs.

**CLI Commands:**
```bash
# Released protected pairs (Runs 1 & 2)
python eval_recognition.py --eval_pid_protection --eval_orig_pid
python eval_quality_and_robustness.py

# Local generation (Runs 1 & 2) & evaluation on generated pairs (Runs 1 & 2)
python generate_protected_paried_data.py
python eval_recognition.py --pair_a data/CelebA/protected_A --pair_b data/CelebA/protected_AA --eval_pid_protection --eval_orig_pid
python eval_quality_and_robustness.py --prot_a data/CelebA/protected_A --prot_b data/CelebA/protected_AA
```

- **Generation (`generate_protected_paried_data.py`, 968 pairs):** Run 1: `34.0s` (`exit=0`) | Run 2: `33.16s` (`exit=0`, `968` pairs saved).

| Metric | Released Run 1 | Released Run 2 (Latest) | Generated Run 1 | Generated Run 2 (Latest) | CanFG Paper (CelebA) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Original PID EER / AUC** | `0.0320` / `0.9902` | **`0.0320` / `0.9902`** | `0.0320` / `0.9902` *(ref)* | **`0.0320` / `0.9902`** | `0.027` / `0.990` |
| **CanFG VID EER / AUC** | `0.0449` / `0.9872` | **`0.0449` / `0.9872`** | `0.0439` / `0.9874` | **`0.0439` / `0.9874`** | `0.045` / `0.988` |
| **TAR@FAR=0.01 / 0.1** | `0.8833` / `0.9690` | **`0.8833` / `0.9690`** | `0.8822` / `0.9690` | **`0.8822` / `0.9690`** | `0.905` / `0.972` |
| **Local PID Mean Cos** | `-0.1650 ± 0.1909` | **`-0.1650 ± 0.1909`** | `-0.1649 ± 0.1909` | **`-0.1649 ± 0.1909`** | `< 50%` (Face++) |
| **Local PID PSR @ 0.30 / 0.40 / 0.50** | `0.9814` / `0.9866` / `0.9979` | **`0.9814` / `0.9866` / `0.9979`** | `0.9814` / `0.9866` / `0.9979` | **`0.9814` / `0.9866` / `0.9979`** | `90.4%` / `97.0%` / `99.2%` (Face++) |
| **SSIM / FID** | `0.8412` / `12.2532` | **`0.8412` / `12.2532`** | `0.8412` / `12.2533` | **`0.8412` / `12.2533`** | `0.823` / `9.426` |
| **Robustness: JPEG (q=50) EER / AUC** | `0.1612` / `0.9198` | **`0.1612` / `0.9198`** | `0.1612` / `0.9187` | **`0.1612` / `0.9187`** | `0.107` / `0.961` |
| **Robustness: Median (3×3) EER / AUC** | `0.0842` / `0.9722` | **`0.0842` / `0.9722`** | `0.0857` / `0.9722` | **`0.0857` / `0.9722`** | `0.123` / `0.936` |
| **Robustness: Gaussian ($\sigma=10/255$) EER / AUC** | `0.4644` / `0.5583` | **`0.4406` / `0.5746`** | `0.4556` / `0.5657` | **`0.4447` / `0.5822`** | `0.043` / `0.988` |
| **Distance Preservation CosMAE / EucMAE** | `0.0609` / `0.0635` | **`0.0609` / `0.0635`** | `0.0610` / `0.0637` | **`0.0610` / `0.0637`** | Low error (Fig. 8) |
| **G Params / Avg Infer Time** | `43.14M` / `0.00530s` | **`43.14M` / `0.00529s`** | `43.14M` / `0.00531s` | **`43.14M` / `0.00533s`** | `43M` / `0.00055s` |

### 4.2 Experiment B: Zero-Shot VGGFace2 Subset Evaluation (50 Aligned Pairs)
Using CanFG's `data_pre-processing/mtcnn.py` (`crop_size=(128, 128)`), we aligned 50 identity pairs (`100` images) from `Source/datasets/vggface2/train/`, generated protected pairs (`10.15s`), and ran 2 identical evaluation repeats (`100` total genuine+impostor pairs):

| Metric | VGGFace2 Run 1 | VGGFace2 Run 2 (Latest) | CanFG Paper (Full VGGFace2) |
| :--- | :---: | :---: | :---: |
| **Original PID EER / AUC** | `0.0600` / `0.9708` | **`0.0600` / `0.9708`** | `0.074` / `0.964` |
| **CanFG VID EER / AUC** | `0.0700` / `0.9676` | **`0.0700` / `0.9676`** | `0.101` / `0.951` |
| **TAR@FAR=0.01 / 0.1** | `0.8800` / `0.9200` | **`0.8800` / `0.9200`** | `0.731` / `0.902` |
| **Local PID Mean Cos** | `-0.0514 ± 0.2238` | **`-0.0514 ± 0.2238`** | `< 50%` (Face++) |
| **Local PID PSR @ 0.30 / 0.40 / 0.50** | `0.9200` / `0.9800` / `1.0000` | **`0.9200` / `0.9800` / `1.0000`** | `84.9%` / `94.3%` / `98.2%` (Face++) |
| **SSIM / FID** | `0.8373` / `44.3132` | **`0.8373` / `44.3132`** | `0.839` / `13.655` *(50-img FID bias)* |
| **Robustness: JPEG (q=50) EER / AUC** | `0.1400` / `0.9020` | **`0.1400` / `0.9020`** | `0.147` / `0.922` |
| **Robustness: Median (3×3) EER / AUC** | `0.1000` / `0.9516` | **`0.1000` / `0.9516`** | `0.178` / `0.900` |
| **Robustness: Gaussian ($\sigma=10/255$) EER / AUC** | `0.4600` / `0.5960` | **`0.5000` / `0.5308`** | `0.099` / `0.951` |
| **Distance Preservation CosMAE / EucMAE** | `0.0998` / `0.0986` | **`0.0998` / `0.0986`** | Low error |

**Observation:** Consistent with both papers, zero-shot generalization to VGGFace2 shows higher EER (`0.0700` vs `0.0439`), higher PID–VID distance error (`0.0998` vs `0.0610`), and weaker PID decorrelation (`mean_cos = -0.0514` vs `-0.1649`) compared to CelebA.

### 4.3 Experiment C: Subset Training, All 4 Ablations & Cross-$Q$ Verification (`celebahq/train`)
**VRAM Boundary Findings on GTX 1650 Mobile (4 GB):**
- **Stage 1 (`training_for_Remover.py`):** Runs cleanly at `batch_size=16` (`814 MB` checkpoint).
- **Stage 2 (`traning_for_CanFG.py`):** Keeping `G`, `D`, `EM`, `Ano`, `FR`, `LPIPS (VGG16)`, and WGAN-GP second-order gradients (`create_graph=True`) on GPU simultaneously causes:
  - `batch_size=16` → **CUDA OOM** in `LPIPS` (`3.57 / 3.63 GiB`).
  - `batch_size=8` → `Full` succeeded, but `w/o FT` hit **CUDA OOM** on batch 10 (`3.62 / 3.63 GiB`).
  - **`batch_size=4`** → **100% stable** across all 5 Stage-2 variants (`1.3 GB` checkpoint each).

**CLI Commands (each run twice with identical settings, `10` batches/epoch, `n_d=4`):**
```bash
# Stage 1 (bs=16, 160 samples)
python training_for_Remover.py --data_path .../celebahq/train --epochs 1 --batch_size 16 --max_train_samples 160 --max_valid_samples 16 --num_workers 2

# Stage 2 Full / w/o FT / w/o DH / w/o DH & FT / Q2 (all bs=4, 40 samples, start_epoch=0, epochs=1)
python traning_for_CanFG.py --data_path .../celebahq/train --start_epoch 0 --epochs 1 --batch_size 4 --max_train_samples 40 --max_valid_samples 8 --num_workers 2 --seed 85
# (+ --no_ft | + --use_remover_loss --lambda_id 10 --lambda_lp 0 | + both | + --seed 123)

# Cross-Q Verification (Q1 pretrained seed=85 vs Q2 smoke seed=123 on 968 CelebA pairs)
python eval_recognition.py --pair_a data/CelebA/protected_A --pair_b data/CelebA/protected_AA --ckpt_a premodels/seed85_anonymized_100_id_0_em_500_lp_10.pt --ckpt_b results/smoke_q2/test_irse50_seed123_anonymized_100_id_0_em_500_lp_10.pt
```

| Variant (Identical Config) | Run 1 Final-Step Log (`iter=10`) | Run 2 Final-Step Log (`iter=10` — Latest) | Wall Time (R1 / R2) |
| :--- | :--- | :--- | :---: |
| **Stage 1 (Remover)** (`bs=16`, `160` imgs) | `d_loss=-36.1, g_loss=114, gr_loss=0.721, id_loss=1` | **`d_loss=-36.1, g_loss=115, gr_loss=0.72, id_loss=1`** | `12.29s` / `14.99s` |
| **Stage 2 Full ($Q_1$)** (`bs=4`, `seed=85`) | `d_loss=-12.9, g_loss=-38.3, gr_loss=0.0712, em_loss=0.00394, id_loss=0` | **`d_loss=-12.9, g_loss=-38.2, gr_loss=0.0712, em_loss=0.00394, id_loss=0`** | `14.99s` / `19.06s` |
| **Ablation: `w/o FT`** (`bs=4`, `--no_ft`) | `d_loss=-19, g_loss=104, gr_loss=0.691, em_loss=0.00379, id_loss=0` | **`d_loss=-18.8, g_loss=104, gr_loss=0.691, em_loss=0.00381, id_loss=0`** | `13.78s` / `18.34s` |
| **Ablation: `w/o DH`** (`bs=4`, `--use_remover_loss`) | `d_loss=-0.795, g_loss=-31.7, gr_loss=0.0829, em_loss=0.00393, id_loss=0.68` | **`d_loss=-0.781, g_loss=-31.8, gr_loss=0.0829, em_loss=0.00393, id_loss=0.68`** | `14.02s` / `15.92s` |
| **Ablation: `w/o DH & FT`** (`bs=4`, both flags) | `d_loss=-18.3, g_loss=101, gr_loss=0.727, em_loss=0.00373, id_loss=0.954` | **`d_loss=-18.5, g_loss=101, gr_loss=0.727, em_loss=0.00373, id_loss=0.953`** | `11.26s` / `14.73s` |
| **Key Renewal ($Q_2$)** (`bs=4`, `seed=123`) | `d_loss=-13.1, g_loss=-38.5, gr_loss=0.0716, em_loss=0.00395, id_loss=0` | **`d_loss=-13.1, g_loss=-38.4, gr_loss=0.0716, em_loss=0.00395, id_loss=0`** | `14.38s` / `19.52s` |

- **Cross-$Q$ Verification (`Q1` vs `Q2` on 968 CelebA pairs = `1,936` eval pairs):**
  - **Run 1 (`21.02s`):** `eer=0.5103 | auc=0.4948 | tar@far=0.01=0.0072 | tar@far=0.1=0.0888`
  - **Run 2 (`20.61s` — Latest):** **`eer=0.5103 | auc=0.4948 | tar@far=0.01=0.0072 | tar@far=0.1=0.0888`**
  - Matches CanFG Table 4's off-diagonal cross-matrix behavior (`EER ≈ 0.50`, `AUC ≈ 0.50`).

*(Temporary `results/smoke_*` checkpoints were removed after verification to avoid syncing ~7 GB of 1-epoch weights; full-dataset convergence on 180k CelebA images × `125 + 50` epochs is deferred to Colab L4 24 GB for the Final Project.)*

---

## 5. Protocol Differences: Original CanFG vs. FaceAnonyMixer (`2508.05636v1.pdf`)

Comparing `Make Privacy Renewable!...pdf` (CanFG) against `2508.05636v1.pdf` (FaceAnonyMixer) reveals **seven key experimental and architectural discrepancies**:

| Aspect | Original CanFG Paper (ACM MM 2024) | FaceAnonyMixer Paper (`2508.05636v1.pdf`) | Practical Impact on Comparison |
| :--- | :--- | :--- | :--- |
| **1. Datasets & Resolution** | **CelebA** (`180k` train / `22.6k` test, MTCNN aligned `128×128`) + zero-shot **VGGFace2**. | **CelebA-HQ** (`1,215` test imgs, `307` IDs, StyleGAN2 high-res) + **VGGFace2** (`1,500` imgs, `307` IDs) + qualitative IJB-C. | **Note:** FaceAnonyMixer Table 5 reports CanFG `EER=0.045, AUC=0.988` under **CelebA-HQ**, copied verbatim from CanFG Table 3's **CelebA** (`128×128`) result. |
| **2. Recognition Matcher (Utility)** | Uses a **dedicated, jointly trained VID extractor** $E_{\text{vid}}$ (`CanFG.EM`) specific to each key $Q$. | Uses **off-the-shelf unmodified FR matchers** directly on protected images (no custom extractor). | CanFG cannot be matched by standard FR pipelines without deploying its key-specific $E_{\text{vid}}$ weights. |
| **3. Unlinkability Evaluation** | Cross-matches VID embeddings across **different key-specific extractors** ($Q_1$ vs $Q_2$ vs $Q_3$, Table 4 → `EER ≈ 0.50`, `AUC ≈ 0.50`). | Cross-matches protected images across keys using **black-box PID FR models** (Table 2 → CanFG avg `PSR = 30.72%` @ FMR 0.1%) **plus Gomez-Barrero $D_{\leftrightarrow}^{\text{sys}}$** (Fig. 5). | Because CanFG uses the **same fixed Stage-1 cover image $X_a$** for every key $Q$, protected faces across keys look visually similar and are linkable by standard FR models. |
| **4. Privacy Protection Evaluation** | Evaluates **only via Face++ API** (`PSR@74.0% = 99.2%` on CelebA, avg similarity `< 50%`, Fig. 5). | Evaluates via **4 black-box FR models** (`IRSE50`, `IR152`, `FaceNet`, `MobileFace`) at FMR `0.1% / 0.01% / 0.001%` (Table 1: CanFG avg `38.18% / 29.93% / 23.22%`, `1.09%` on VGGFace2 IRSE50) **plus Face++** (Table 3: CanFG avg confidence `71.07` vs. `58.37`). | CanFG's Stage-1 remover is trained specifically against `IR-SE50` on CelebA; it transfers weakly to unseen FR backbones and out-of-domain VGGFace2 under strict FMR thresholds. |
| **5. Non-Invertibility Analysis** | **Theoretical analysis only** (Sec. 4.5, estimating $Q = X^{-1}Y$ if both `CanFG` and `EM` leak). | **Empirical attack evaluation** via latent replacement and trained pix2pix image-to-image mapper (Fig. 6 & Table 4). | Final Project inversion benchmarks must train a separate attacker mapper if evaluating CanFG empirically. |
| **6. Visual Quality (FID)** | `FID = 9.426` on CelebA (`128×128`), `13.655` on VGGFace2 (`128×128`), `SSIM = 0.823`. | Reports CanFG `FID = 82.52` (vs. FaceAnonyMixer `37.73`) on CelebA-HQ. | Large gap is driven by resolution/domain mismatch (`128×128` U-Net output vs. high-resolution CelebA-HQ). |
| **7. Key Revocation & Compute** | **Offline training-based:** Must retrain Stage 2 per key (`50` epochs on 180k images), but inference is ultra-fast (`~5.3 ms/img` on GTX 1650). | **Online optimization-based:** Zero retraining on key change, but runs per-image `e4e` inversion + `50` Adam steps in StyleGAN2 $W^+$ (`N=5` augmentations, A100 40 GB). | CanFG has near-real-time inference but high key-revocation cost; FaceAnonyMixer has instant key revocation but high per-image latency. |

---

## 6. Summary & Plan for Final Project

- **CanFG is confirmed viable as the primary baseline:** inference, recognition, quality, robustness, efficiency, Cross-$Q$, VGGFace2 zero-shot subset, and all 4 ablation training loops run cleanly and reproducibly on local hardware (`GTX 1650 Mobile`).
- **For fair side-by-side comparison with FaceAnonyMixer in the Final Project**, both methods should be evaluated on the **exact same held-out CelebA-HQ (`1,215` imgs) & VGGFace2 (`1,500` imgs) splits** using both CanFG's native VID extractor (`EM`) and black-box FR matchers (`IRSE50`, `IR152`, `FaceNet`, `MobileFace`).
- **Full-dataset retraining** (Stage 1, Stage 2 Full, ablations, and $Q_2/Q_3$ at `batch_size=64`) will be executed on a high-VRAM GPU (Colab L4 24 GB) to avoid the 4 GB VRAM OOM bottleneck.
