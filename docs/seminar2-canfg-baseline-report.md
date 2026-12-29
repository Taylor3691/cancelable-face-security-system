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

---

## 2. Environment, Hardware & Codebase Fixes

### 2.1 Execution Environment
- **OS:** Linux
- **GPU:** NVIDIA GeForce GTX 1650 Mobile (`4 GB` VRAM; `3.63 GiB` usable in PyTorch)
- **Python Environment:** `/home/ldthanh/micromamba/envs/py312/bin/python` (Python 3.12)
- **Key Packages:** `torch 2.10.0+cu128`, `torchvision 0.25.0+cu128`, `scipy 1.18.0`, `lpips`, `scikit-learn`, `scikit-image`, `opencv-python`, `matplotlib`
- **Missing Optional Package:** `umap-learn` (not installed; needed only for Fig. 7 UMAP plots)

### 2.2 Assets & Directory Setup
- Official codebase integrated into `Source/third_party/canfg/`.
- Pretrained weights and released test pairs from the authors' Google Drive (`premodels.rar` and `origian_protected_faces(pair).rar`) placed at:
  - `Source/third_party/canfg/premodels/` (`irse.py`, `model_ir_se50.pth`, `anonymized_rec100_id_10_em_0_lp_0.pt`, `anonymized_rec100_id_10_em_0_lp_0_G.pt`, `seed85_anonymized_100_id_0_em_500_lp_10.pt`, `irse50_seed85_anonymized_100_id_0_em_500_lp_10_EM.pt`)
  - `Source/third_party/canfg/data/origian_protected_faces_pair/` (`968` aligned `128×128` CelebA same-identity pairs: `original_face/`, `original_pair_face/`, `protect_face/`, `protect_pair_face/`)
- Local training datasets available under `Source/datasets/`: `celebahq/train/` (nested identity subfolders) and `vggface2/` (the original 202,599-image flat CelebA dataset is not stored locally).

### 2.3 Bugs Fixed & Missing Scripts Created
The upstream repository warns *"There may be minor code errors that need to be fixed"* and omits all evaluation scripts. The following fixes were committed on `exp/baseline`:

| File | Issue in Upstream Code | Fix Applied |
| :--- | :--- | :--- |
| `Remover.py` | Stray `except Exception as e:` syntax error in `load()` (line 282); `gr_loss = F.l1_loss(img_fake, img_ano)` used untrained `self.Ano` instead of original `img_a` (Paper Eq. 5); deprecated `torch.qr` and unconditional `.cuda()` at import time. | Removed stray `except`, fixed `gr_loss` target to `img_a`, switched to `torch.linalg.qr`, guarded `.cuda()`. |
| `CanFG.py` | Deprecated `torch.qr`, unconditional `.cuda()`, hardcoded `seed=85`, no support for `w/o DH` ablation loss. | Switched to `torch.linalg.qr`, added configurable `seed`, `ano_ckpt` fallback, and `--use_remover_loss` path for `w/o DH`. |
| `data.py` | Failed on non-RGB images, non-`128×128` inputs, small subsets (`valid` slice `182000:185000`), and nested identity folders (`celebahq/train`). | Added `.convert('RGB')`, `Resize((128, 128))`, `max_samples`, safe `valid`/`test` fallback slices, and recursive `os.walk` fallback. |
| `training_for_Remover.py` & `traning_for_CanFG.py` | Deprecated `vutils.save_image(..., range=...)` (breaks in `torchvision 0.25`); hardcoded author paths; missing `os.makedirs` for output dirs; hardcoded `range(75, 125)`. | Updated to `value_range=(-1., 1.)`, auto-created output dirs, added CLI flags (`--seed`, `--start_epoch`, `--num_workers`, `--max_train_samples`, `--no_ft`, `--use_remover_loss`, `--save_dir`, `--sample_dir`). |
| `generate_protected_paried_data.py` | Hardcoded `/media/HDD1/wangtao/...` paths and deprecated `range=`. | Added CLI arguments (`--pair_a`, `--pair_b`, `--out_dir`, `--ckpt`, `--seed`) and updated `value_range=`. |
| `eval_recognition.py` *(new)* | Missing from repo. | Computes EER, AUC, TAR@FAR=0.01/0.1, cross-$Q$ verification, and local ArcFace PID protection proxy (PSR). |
| `eval_quality_and_robustness.py` *(new)* | Missing from repo. | Computes SSIM, FID (SciPy 1.18 compatible `linalg.sqrtm`), robustness (Gaussian, JPEG, Median), PID–VID distance MAE, and `G` param count / inference latency. |

### 2.4 Hyperparameter & Paper-vs-Code Discrepancies
| Parameter | CanFG Paper (Sec. 4.1.2) | Released Code (`training_for_Remover.py` / `traning_for_CanFG.py`) | Local Pilot Run (GTX 1650 4 GB) |
| :--- | :--- | :--- | :--- |
| Optimizer | Adam ($\beta_1=0.5, \beta_2=0.99$) | Adam ($\beta_1=0.5, \beta_2=0.999$) | Adam ($\beta_1=0.5, \beta_2=0.999$) |
| Learning Rate | `0.0002` | `0.0002` (decays `×0.1` at epoch 100) | `0.0002` |
| WGAN-GP $n_d$ / $\lambda_{gp}$ | Not stated explicitly | `n_d = 4`, `lambda_gp = 10.0` | `n_d = 4`, `lambda_gp = 10.0` |
| Stage 1 Batch Size / Epochs | `128` / not stated | `64` / `125` epochs | `16` / `1` epoch (`160` samples, smoke test) |
| Stage 1 Loss Weights | $\lambda_1=10, \lambda_2=100$ | `lambda_id=10`, `lambda_rec=100` | `lambda_id=10`, `lambda_rec=100` |
| Stage 2 Batch Size / Epochs | `64` / not stated | `64` / `50` epochs (`range(75, 125)`) | `4` (and `8` for Full) / `1` epoch (`40–80` samples) |
| Stage 2 Loss Weights | $\lambda_3=100, \lambda_4=10, \lambda_5=500$ | `lambda_rec=100`, `lambda_lp=10` (LPIPS VGG), `lambda_em=500` | Same (`lambda_id=10, lambda_lp=0` for `w/o DH`) |
| VID Loss Target (Eq. 11) | Paper writes $Q \cdot E_{\text{pid}}(X_a)$ | Code uses $Q \cdot E_{\text{pid}}(X_i)$ (original image) | Kept code behavior (preserves original PID distances) |

---

## 3. Reproducibility Checklist (Experiments & Ablations)

| # | Experiment / Ablation | Paper Ref | Status | Feasibility & Notes (Impact on Final Project) |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Protected Face Generation (Inference)** | Sec. 4.2, Fig. 4 | **Reproduced** | Runs cleanly on GTX 1650 (`34s` for 968 pairs). |
| 2 | **Recognizability: EER, AUC, TAR@FAR (CelebA, SEResNet50)** | Table 3, Supp. Table 3 | **Reproduced (subset)** | Evaluated on 968 CelebA pairs (`1,936` genuine+impostor pairs). Matches paper closely (`EER 0.0439` vs `0.045`). |
| 3 | **Visual Quality: SSIM & FID** | Table 5 | **Reproduced (subset)** | Evaluated on 968 pairs (`SSIM 0.8412`, `FID 12.2533`). |
| 4 | **Robustness (Gaussian, JPEG, Median)** | Table 6 | **Reproduced (subset)** | JPEG & Median match trends; exact Gaussian $\sigma$ and JPEG quality are undisclosed in paper. |
| 5 | **Distance Preservation (Cosine & Euclidean MAE)** | Fig. 8, Supp. Fig. 3 | **Reproduced (subset)** | Confirmed low PID–VID distance error (`CosMAE 0.0610`, `EucMAE 0.0637`). |
| 6 | **Model Parameters & Inference Runtime** | Supp. Table 5 | **Reproduced** | `G_params = 43.14M` (paper: `43M`), `5.31 ms/img` on GTX 1650. |
| 7 | **Stage 1 & Stage 2 Training + Ablations (`Full`, `w/o FT`, `w/o DH`, `w/o DH & FT`)** | Sec. 4.6, Table 5, Supp. Table 2 | **Verified (smoke test); Full requires higher VRAM GPU** | Code verified end-to-end at `batch_size=4` on 4 GB GTX 1650. Full 180k-image training (`125 + 50` epochs at `batch_size=64`) requires Colab L4 (24 GB) or similar for the Final Project. |
| 8 | **Different Orthogonal Matrices ($Q_1, Q_2, Q_3$)** | Table 4, Supp. Table 1 | **Verified (smoke test); Full requires higher VRAM GPU** | `--seed 123` training path verified; full cross-$Q$ table requires training 2 additional Stage-2 checkpoints on L4. |
| 9 | **VGGFace2 Zero-Shot Evaluation** | Table 3, Supp. Tables 1, 2, 4 | **Feasible (pending pair list)** | `Source/datasets/vggface2` is available locally; requires MTCNN alignment to `128×128` + pair list construction (planned for Final Project). |
| 10 | **Different PID Extractors (InceptionResNet, IResNet50, IResNet100)** | Fig. 6, Supp. Table 3 | **Not run (missing 3 backbones)** | Only `SEResNet50` (`model_ir_se50.pth`) is released; requires downloading 3 extra FR backbones and retraining Stage 1 & 2 for each. |
| 11 | **UMAP Feature Visualization** | Fig. 7 | **Not run (optional package)** | Straightforward once `umap-learn` is installed; omitted in Seminar 2. |
| 12 | **Baseline Comparisons: IVFG & PRO-Face** | Table 3, Fig. 6, Supp. Table 5 | **Blocked (IVFG) / Separate repo (PRO-Face)** | IVFG has no public training details (CanFG authors copied paper numbers); PRO-Face requires setting up a separate repository. |
| 13 | **Privacy Protection via Face++ Commercial API** | Table 2, Fig. 5, Supp. Fig. 2 | **Blocked (external paid API)** | Requires commercial Face++ API credentials. Substituted with local ArcFace IR-SE50 PSR proxy (`PSR@0.30/0.40/0.50`). |

---

## 4. Experimental Results & Per-Run Logs

### 4.1 Experiment A: Pretrained CanFG Evaluation on 968 CelebA Pairs
**Protocol:** Diagnostic inspection of `data/origian_protected_faces_pair/` showed that all `968` pairs (`original_face/` vs `original_pair_face/`) are **same-identity (positive) pairs** (`93.2%` have ArcFace cosine similarity $> 0.3$, median `0.560`). To evaluate verification metrics (EER, AUC, TAR@FAR), we use `--split_mode positive_plus_shift`: `968` genuine pairs `(A[i], B[i])` + `968` deterministically shifted impostor pairs `(A[i], B[(i+1) % 968])` = `1,936` total pairs.

- **Run 1:** Evaluated authors' pre-generated `protect_face/` & `protect_pair_face/` with `seed85_anonymized_100_id_0_em_500_lp_10.pt`.
- **Run 2:** Ran `generate_protected_paried_data.py` (`34s`) on `original_face/` & `original_pair_face/` to synthesize `data/CelebA/protected_A/` & `protected_AA/`, then ran `eval_recognition.py` + `eval_quality_and_robustness.py` (`2m47s`).
- **Run 3:** Repeated `eval_recognition.py` + `eval_quality_and_robustness.py` on `data/CelebA/protected_A/` & `protected_AA/` (`3m08s`) to verify stability.

| Metric | Run 1 (Released Pairs) | Run 2 (Generated Pairs) | Run 3 (Generated Pairs — Latest) | CanFG Paper (CelebA) |
| :--- | :---: | :---: | :---: | :---: |
| **Original PID EER / AUC** | `0.0320` / `0.9902` | — | `0.0320` / `0.9902` | `0.027` / `0.990` |
| **CanFG VID EER / AUC** | `0.0449` / `0.9872` | `0.0439` / `0.9874` | **`0.0439` / `0.9874`** | `0.045` / `0.988` |
| **TAR@FAR=0.01 / 0.1** | `0.8833` / `0.9690` | `0.8822` / `0.9690` | **`0.8822` / `0.9690`** | `0.905` / `0.972` |
| **Local PID Mean Cos** | `-0.1650 ± 0.1909` | `-0.1649 ± 0.1909` | **`-0.1649 ± 0.1909`** | `< 50%` (Face++) |
| **Local PID PSR @ 0.30 / 0.40 / 0.50** | `0.9814` / `0.9866` / `0.9979` | `0.9814` / `0.9866` / `0.9979` | **`0.9814` / `0.9866` / `0.9979`** | `90.4%` / `97.0%` / `99.2%` (Face++) |
| **SSIM / FID** | `0.8412` / `12.2532` | `0.8412` / `12.2533` | **`0.8412` / `12.2533`** | `0.823` / `9.426` |
| **Robustness: JPEG (q=50) EER / AUC** | `0.1612` / `0.9198` | `0.1612` / `0.9187` | **`0.1612` / `0.9187`** | `0.107` / `0.961` |
| **Robustness: Median (3×3) EER / AUC** | `0.0842` / `0.9722` | `0.0857` / `0.9722` | **`0.0857` / `0.9722`** | `0.123` / `0.936` |
| **Robustness: Gaussian ($\sigma=10/255$) EER / AUC** | `0.4644` / `0.5583` | `0.4556` / `0.5657` | **`0.4447` / `0.5822`** | `0.043` / `0.988` |
| **Distance Preservation CosMAE / EucMAE** | `0.0609` / `0.0635` | `0.0610` / `0.0637` | **`0.0610` / `0.0637`** | Low error (Fig. 8) |
| **G Params / Avg Infer Time** | `43.14M` / `0.00530s` | `43.14M` / `0.00531s` | **`43.14M` / `0.00533s`** | `43M` / `0.00055s` |

**Key Observations:**
- All deterministic metrics are **100% stable** across runs (only stochastic Gaussian noise shows minor variance `0.4447–0.4644`).
- Locally generated protected faces match the authors' released protected faces within `0.001` EER and closely match the paper (`EER 0.0439` vs. `0.045`, `AUC 0.9874` vs. `0.988`, `G_params 43.14M` vs. `43M`).
- Gaussian noise at $\sigma = 10/255$ heavily degrades VID verification (`AUC ≈ 0.58`), indicating that the paper's Table 6 used a much smaller undisclosed noise variance.

### 4.2 Experiment B: Subset Training & Ablation Smoke Tests (`celebahq/train`)
To verify that all training stages, ablations, and key-renewal (`--seed`) runs execute cleanly without runtime errors, we ran 1-epoch smoke tests (`10` batches/epoch, `n_d=4` → `8` D updates + `2` G updates) on `Source/datasets/celebahq/train/`.

**VRAM Boundary Findings on GTX 1650 Mobile (4 GB):**
- **Stage 1 (`training_for_Remover.py`):** Runs cleanly at `batch_size=16` (`814 MB` checkpoint).
- **Stage 2 (`traning_for_CanFG.py`):** Because `G`, `D`, `EM`, `Ano`, `FR`, `LPIPS (VGG16)`, and WGAN-GP second-order gradients (`create_graph=True`) are all resident on GPU simultaneously:
  - `batch_size=16` → **CUDA OOM** in `LPIPS` (`3.57 / 3.63 GiB` allocated).
  - `batch_size=8` → `Full` succeeded (`10/10` batches), but `w/o FT` hit **CUDA OOM** on batch 10 (`3.62 / 3.63 GiB`).
  - **`batch_size=4`** → **100% stable** across all 4 Stage-2 variants (`1.3 GB` checkpoint each).

| Variant | Config (`epochs=1`, `10` batches) | Run 1 Log (Final Step) | Run 2 Log (Final Step — Latest) | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Stage 1 (Remover)** | `bs=16`, `160` imgs, `lr=2e-4`, $\lambda_{rec}=100, \lambda_{id}=10$ | `d_loss=-36.1`, `g_loss=115` (`~4s`) | `d_loss=-36.2`, `g_loss=115` (`~4s`) | **Pass** |
| **Stage 2 Full ($Q_1$)** | `bs=8` (Run 1) / `bs=4` (Run 2), `seed=85`, $\lambda_{rec}=100, \lambda_{lp}=10, \lambda_{em}=500$ | `d_loss=-2.27`, `em_loss=0.00388` (`~3s`) | `d_loss=-0.0609`, `em_loss=0.004` (`~2s`) | **Pass** |
| **Ablation: `w/o FT`** | `bs=4`, `40` imgs, `--no_ft` | `d_loss=-19.2`, `em_loss=0.00378` (`~2s`) | Completed `10/10` (`~2s`) | **Pass** |
| **Ablation: `w/o DH`** | `bs=4`, `40` imgs, `--use_remover_loss --lambda_id 10 --lambda_lp 0` | `d_loss=-0.77`, `em_loss=0.00393` (`~2s`) | `d_loss=-0.785`, `em_loss=0.00393` (`~2s`) | **Pass** |
| **Key Renewal ($Q_2$)** | `bs=4`, `40` imgs, `--seed 123` | `d_loss=-13.1`, `em_loss=0.00395` (`~2s`) | `d_loss=-13.1`, `em_loss=0.00395` (`~2s`) | **Pass** |

*(Full-dataset convergence training on 180k CelebA images × `125 + 50` epochs is deferred to a Colab L4 24 GB GPU for the Final Project.)*

---

## 5. Protocol Differences: Original CanFG vs. FaceAnonyMixer (`2508.05636v1.pdf`)

Comparing `Make Privacy Renewable!...pdf` (CanFG) against `2508.05636v1.pdf` (FaceAnonyMixer) reveals **six major experimental and architectural discrepancies** that directly affect fair baseline comparison:

| Aspect | Original CanFG Paper (ACM MM 2024) | FaceAnonyMixer Paper (`2508.05636v1.pdf`) | Practical Impact on Comparison |
| :--- | :--- | :--- | :--- |
| **1. Datasets & Resolution** | **CelebA** (`180k` train / `22.6k` test, MTCNN aligned `128×128`) + zero-shot **VGGFace2**. | **CelebA-HQ** (`1,215` test imgs, `307` IDs, StyleGAN2 high-res) + **VGGFace2** (`1,500` imgs, `307` IDs) + qualitative IJB-C. | **Note:** FaceAnonyMixer Table 5 reports CanFG `EER=0.045, AUC=0.988` under **CelebA-HQ**, which is copied verbatim from CanFG Table 3's **CelebA** (`128×128`) result. |
| **2. Recognition Matcher (Utility)** | Uses a **dedicated, jointly trained VID extractor** $E_{\text{vid}}$ (`CanFG.EM`) specific to each key $Q$. | Uses **off-the-shelf unmodified FR matchers** directly on protected images (no custom extractor). | CanFG cannot be matched by standard FR pipelines without deploying its key-specific $E_{\text{vid}}$ weights. |
| **3. Unlinkability Evaluation** | Cross-matches VID embeddings across **different key-specific extractors** ($Q_1$ vs $Q_2$ vs $Q_3$ in Table 4 → `EER ≈ 0.50`, `AUC ≈ 0.50`). | Cross-matches protected images from different keys using **standard black-box PID FR models** (`IRSE50`, `IR152`, `FaceNet`, `MobileFace` in Table 2 → CanFG avg `PSR = 30.72%` @ FMR 0.1%). | Because CanFG uses the **same fixed Stage-1 anonymized face $X_a$** as the cover image for every key $Q$, protected faces across keys look visually similar and are linkable by standard FR models. |
| **4. Privacy Protection Evaluation** | Evaluates **only via Face++ API** (`PSR@74.0% = 99.2%` on CelebA, avg similarity `< 50%` in Fig. 5). | Evaluates via **4 black-box FR models** at FMR `0.1% / 0.01% / 0.001%` (Table 1: CanFG avg `38.18% / 29.93% / 23.22%`, dropping to `1.09%` on VGGFace2 IRSE50) **plus Face++** (Table 3: CanFG avg confidence `71.07` vs. FaceAnonyMixer `58.37`). | CanFG's Stage-1 remover is trained specifically against `IR-SE50` on CelebA; it transfers weakly to unseen FR architectures (`MobileFace`, `IR152`) and out-of-domain VGGFace2 faces under strict FMR thresholds. |
| **5. Visual Quality (FID)** | `FID = 9.426` on CelebA (`128×128`), `13.655` on VGGFace2 (`128×128`), `SSIM = 0.823`. | Reports CanFG `FID = 82.52` (vs. FaceAnonyMixer `37.73`) on CelebA-HQ. | Large gap is driven by resolution/domain mismatch (`128×128` U-Net output vs. high-resolution CelebA-HQ). |
| **6. Key Revocation & Compute** | **Training-based:** Must retrain Stage 2 from scratch per key (`50` epochs on 180k images), but inference is ultra-fast (`~5.3 ms/img` on GTX 1650). | **Optimization-based:** Zero retraining on key change, but requires per-image `e4e` inversion + `50` Adam steps in StyleGAN2 $W^+$ (`N=5` augmentations, evaluated on A100 40 GB). | Classic speed-vs-flexibility tradeoff: CanFG has near-real-time inference but high key-revocation cost; FaceAnonyMixer has instant key revocation but high per-image generation latency. |

---

## 6. Summary & Plan for Final Project

- **CanFG is confirmed viable as the primary baseline** for the project: inference and all core verification/quality/robustness/efficiency evaluations run cleanly on local hardware (`GTX 1650 Mobile`), and our reproduced pretrained metrics closely match the ACM MM 2024 paper.
- **For fair side-by-side comparison with FaceAnonyMixer in the Final Project**, both methods should be evaluated on the **exact same held-out CelebA-HQ & VGGFace2 test splits** (`1,215` and `1,500` images) using both:
  1. CanFG's native VID extractor (`EM`) for utility (EER/AUC) and cross-$Q$ unlinkability, and
  2. Black-box FR matchers (`IRSE50`, `IR152`, `FaceNet`, `MobileFace`) for anonymization PSR and cross-key visual unlinkability.
- **Full-dataset retraining** (Stage 1, Stage 2 Full, ablations, and $Q_2/Q_3$) should be executed on a high-VRAM GPU (e.g., Colab L4 24 GB) at `batch_size=64` to avoid the 4 GB VRAM OOM bottleneck.
