"""Evaluation metrics for FaceAnonyMixer reproduction experiments.

Implements biometric privacy, utility, unlinkability, and image quality metrics
defined in ``notebooks/experiment_plan.md`` (Appendix B):

- ``genuine_impostor_scores``: pairwise cosine scores within or across sets.
- ``threshold_at_fmr``: conservative decision threshold at a target FMR.
- ``psr``: Protection Success Rate (%) paired by ``(id, stem)``.
- ``eer_auc``: Equal Error Rate, AUC, and ROC curve.
- ``d_sys``: Gomez-Barrero et al. (2017) local and global unlinkability.
- ``fid``: Frechet Inception Distance (Heusel et al., 2017) at 256x256.

Only ``numpy``, ``scipy``, and ``sklearn`` are imported at module level;
``torch``, ``torchvision``, ``pytorch_fid``, and ``PIL`` are imported lazily
inside ``fid``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
import warnings

import numpy as np
from scipy import linalg
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import roc_curve

_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
_SCORE_BLOCK_SIZE = 1024
_FID_IMAGE_SIZE = 256
_FID_BATCH_SIZE = 32


def _extract_embedding_set(
    emb_set: Mapping[str, Any],
    *,
    require_stems: bool = False,
    name: str = "embedding_set",
) -> tuple[np.ndarray, list[str], list[str] | None]:
    """Validate an ``EmbeddingSet`` mapping and L2-normalize its embeddings."""
    if not isinstance(emb_set, Mapping):
        raise TypeError(f"{name} must be a mapping (e.g. dict or NpzFile).")
    for key in ("emb", "ids"):
        if key not in emb_set:
            raise KeyError(f"{name} is missing required key '{key}'.")
    if require_stems and "stems" not in emb_set:
        raise KeyError(f"{name} is missing required key 'stems'.")

    emb = np.asarray(emb_set["emb"], dtype=np.float64)
    if emb.ndim != 2 or emb.shape[1] == 0:
        raise ValueError(
            f"{name}['emb'] must be a 2D array with shape (N, D) and D > 0, "
            f"got shape {emb.shape}."
        )
    if not np.all(np.isfinite(emb)):
        raise ValueError(f"{name}['emb'] contains non-finite values.")

    ids_raw = emb_set["ids"]
    if isinstance(ids_raw, (str, bytes)):
        raise TypeError(
            f"{name}['ids'] must be a 1D sequence, not {type(ids_raw).__name__}."
        )
    ids_arr = np.asarray(ids_raw)
    if ids_arr.ndim != 1:
        raise ValueError(f"{name}['ids'] must be 1D, got shape {ids_arr.shape}.")
    ids = [str(x) for x in ids_arr.tolist()]
    if len(ids) != emb.shape[0]:
        raise ValueError(
            f"{name}['ids'] length ({len(ids)}) does not match "
            f"{name}['emb'] rows ({emb.shape[0]})."
        )

    stems: list[str] | None = None
    if "stems" in emb_set:
        stems_raw = emb_set["stems"]
        if isinstance(stems_raw, (str, bytes)):
            raise TypeError(
                f"{name}['stems'] must be a 1D sequence, not {type(stems_raw).__name__}."
            )
        stems_arr = np.asarray(stems_raw)
        if stems_arr.ndim != 1:
            raise ValueError(
                f"{name}['stems'] must be 1D, got shape {stems_arr.shape}."
            )
        stems = [str(x) for x in stems_arr.tolist()]
        if len(stems) != emb.shape[0]:
            raise ValueError(
                f"{name}['stems'] length ({len(stems)}) does not match "
                f"{name}['emb'] rows ({emb.shape[0]})."
            )

    if emb.shape[0] > 0:
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        if np.any(norms == 0.0):
            raise ValueError(f"{name}['emb'] contains a zero-norm embedding.")
        emb = emb / norms

    return emb, ids, stems


def _as_1d_finite_float64(values: Any, name: str) -> np.ndarray:
    """Convert array-like scores to a non-empty, finite 1D float64 array."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def genuine_impostor_scores(
    a: Mapping[str, Any],
    b: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise cosine similarity scores split into genuine and impostor.

    Args:
        a: ``EmbeddingSet`` mapping with keys ``emb`` (shape ``(N, D)``),
            ``ids`` (length ``N``), and optionally ``stems``.
        b: Optional second ``EmbeddingSet`` for cross-set comparisons (e.g.,
            key 1 vs. key 2 for ``d_sys`` in E6). When ``None``, computes all
            unordered pairs ``(i, j)`` with ``i < j`` inside ``a`` (used for
            threshold estimation and EER/AUC in E3). When provided, computes
            all cross-set pairs ``(i, j)`` across ``a x b``.

    Returns:
        Tuple ``(genuine, impostor)`` of 1D ``float64`` arrays containing
        cosine similarity scores in ``[-1, 1]``. ``genuine`` holds same-ID
        pairs (mated); ``impostor`` holds different-ID pairs (non-mated).

    Note:
        Matches ``notebooks/experiment_plan.md``, Appendix B (thresholding, E3, E6).
        Cosine similarity is ``u . v / (||u|| ||v||)``; higher means more similar.
    """
    emb_a, ids_a, _ = _extract_embedding_set(a, require_stems=False, name="a")
    n_a = emb_a.shape[0]

    if b is None:
        if n_a < 2:
            empty = np.empty(0, dtype=np.float64)
            return empty, empty.copy()

        id_map: dict[str, int] = {}
        ids_a_int = np.empty(n_a, dtype=np.int64)
        for idx, ident in enumerate(ids_a):
            code = id_map.get(ident)
            if code is None:
                code = len(id_map)
                id_map[ident] = code
            ids_a_int[idx] = code

        gen_chunks: list[np.ndarray] = []
        imp_chunks: list[np.ndarray] = []
        for i0 in range(0, n_a, _SCORE_BLOCK_SIZE):
            i1 = min(i0 + _SCORE_BLOCK_SIZE, n_a)
            sim = np.clip(emb_a[i0:i1] @ emb_a[i0:n_a].T, -1.0, 1.0)
            row_idx = np.arange(i0, i1)[:, None]
            col_idx = np.arange(i0, n_a)[None, :]
            valid = col_idx > row_idx
            same = ids_a_int[i0:i1, None] == ids_a_int[None, i0:n_a]
            gen_chunks.append(sim[valid & same])
            imp_chunks.append(sim[valid & ~same])

        genuine = (
            np.concatenate(gen_chunks)
            if gen_chunks
            else np.empty(0, dtype=np.float64)
        )
        impostor = (
            np.concatenate(imp_chunks)
            if imp_chunks
            else np.empty(0, dtype=np.float64)
        )
        return genuine, impostor

    emb_b, ids_b, _ = _extract_embedding_set(b, require_stems=False, name="b")
    if emb_a.shape[1] != emb_b.shape[1]:
        raise ValueError(
            f"Embedding dimensions do not match: a has {emb_a.shape[1]}, "
            f"b has {emb_b.shape[1]}."
        )
    n_b = emb_b.shape[0]
    if n_a == 0 or n_b == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy()

    id_map = {}
    ids_a_int = np.empty(n_a, dtype=np.int64)
    for idx, ident in enumerate(ids_a):
        code = id_map.get(ident)
        if code is None:
            code = len(id_map)
            id_map[ident] = code
        ids_a_int[idx] = code
    ids_b_int = np.empty(n_b, dtype=np.int64)
    for idx, ident in enumerate(ids_b):
        code = id_map.get(ident)
        if code is None:
            code = len(id_map)
            id_map[ident] = code
        ids_b_int[idx] = code

    gen_chunks = []
    imp_chunks = []
    for i0 in range(0, n_a, _SCORE_BLOCK_SIZE):
        i1 = min(i0 + _SCORE_BLOCK_SIZE, n_a)
        sim = np.clip(emb_a[i0:i1] @ emb_b.T, -1.0, 1.0)
        same = ids_a_int[i0:i1, None] == ids_b_int[None, :]
        gen_chunks.append(sim[same])
        imp_chunks.append(sim[~same])

    genuine = (
        np.concatenate(gen_chunks)
        if gen_chunks
        else np.empty(0, dtype=np.float64)
    )
    impostor = (
        np.concatenate(imp_chunks)
        if imp_chunks
        else np.empty(0, dtype=np.float64)
    )
    return genuine, impostor


def threshold_at_fmr(impostor: np.ndarray, fmr: float) -> float:
    """Compute a decision threshold guaranteeing empirical FMR <= target ``fmr``.

    A pair is considered a match when ``score >= threshold`` (section 4.1).
    When score ties at the quantile boundary would push empirical FMR above
    ``fmr``, the threshold is nudged to the next representable float strictly
    above the tied value (preserving the bound even for ``float32`` inputs).

    Args:
        impostor: 1D array of impostor similarity scores from a held-out
            threshold set.
        fmr: Target False Match Rate as a fraction in ``(0, 1]`` (e.g.,
            ``1e-3``, ``1e-4``, ``1e-5`` for 0.1%, 0.01%, 0.001%).

    Returns:
        Threshold ``tau`` (float) such that
        ``mean(impostor >= tau) <= fmr``.

    Warns:
        UserWarning: If ``len(impostor) < 1 / fmr``, where empirical estimation
            at the requested FMR is statistically under-sampled.

    Note:
        Matches FaceAnonyMixer Sec. 4 (FMR = 0.1%, 0.01%, 0.001%) and
        ``notebooks/experiment_plan.md``, Appendix B.
    """
    raw = np.asarray(impostor)
    step_dtype = (
        raw.dtype if np.issubdtype(raw.dtype, np.floating) else np.dtype(np.float64)
    )
    scores = _as_1d_finite_float64(raw, "impostor")

    if isinstance(fmr, bool) or not np.isfinite(fmr) or fmr <= 0.0 or fmr > 1.0:
        raise ValueError(f"fmr must be finite and in (0, 1], got {fmr!r}.")

    m = scores.size
    min_required = 1.0 / float(fmr)
    if m < min_required - 1e-12:
        warnings.warn(
            f"Number of impostor pairs ({m}) is smaller than 1/FMR "
            f"({min_required:.1f}); threshold at FMR={fmr:g} may be unreliable.",
            UserWarning,
            stacklevel=2,
        )

    # Largest integer k_max such that k_max / m <= fmr in exact float arithmetic.
    k_max = int(np.floor(m * float(fmr) + 1e-12))
    while k_max > 0 and (k_max / m) > float(fmr):
        k_max -= 1

    sorted_scores = np.sort(scores)
    if k_max == 0:
        return float(
            np.nextafter(
                step_dtype.type(sorted_scores[-1]),
                step_dtype.type(np.inf),
            )
        )
    if k_max >= m:
        return float(sorted_scores[0])

    candidate = sorted_scores[m - k_max]
    n_ge = m - int(np.searchsorted(sorted_scores, candidate, side="left"))
    if n_ge > k_max:
        return float(
            np.nextafter(
                step_dtype.type(candidate),
                step_dtype.type(np.inf),
            )
        )
    return float(candidate)


def psr(
    protected: Mapping[str, Any],
    reference: Mapping[str, Any],
    threshold: float,
) -> float:
    """Compute Protection Success Rate (PSR, %) paired by ``(id, stem)``.

    A pair matches when ``cos(emb_p, emb_r) >= threshold`` and protection
    succeeds when ``cos(emb_p, emb_r) < threshold``:
    ``PSR = 100 * mean(score < threshold)``.

    Args:
        protected: ``EmbeddingSet`` of protected (or reconstructed / key-1)
            face images. Must contain ``emb``, ``ids``, ``stems``.
        reference: ``EmbeddingSet`` of original (or key-2) face images. Must
            have the exact same set of unique ``(id, stem)`` pairs.
        threshold: Cosine similarity decision threshold.

    Returns:
        Protection Success Rate in ``[0.0, 100.0]`` (%).

    Raises:
        ValueError: If either set is empty, contains duplicate ``(id, stem)``
            keys, has mismatched embedding dimensions, or is missing any
            ``(id, stem)`` pair present in the other set.

    Note:
        Matches FaceAnonyMixer Sec. 3.1 / Sec. 4, Tables 1, 2, 4, and 6
        (E1, E5, E7, E11).
    """
    if isinstance(threshold, bool) or not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold!r}.")

    emb_p, ids_p, stems_p = _extract_embedding_set(
        protected, require_stems=True, name="protected"
    )
    emb_r, ids_r, stems_r = _extract_embedding_set(
        reference, require_stems=True, name="reference"
    )
    assert stems_p is not None and stems_r is not None

    if emb_p.shape[0] == 0 or emb_r.shape[0] == 0:
        raise ValueError("protected and reference EmbeddingSets must be non-empty.")
    if emb_p.shape[1] != emb_r.shape[1]:
        raise ValueError(
            f"Embedding dimensions do not match: protected has {emb_p.shape[1]}, "
            f"reference has {emb_r.shape[1]}."
        )

    idx_p: dict[tuple[str, str], int] = {}
    for i, key in enumerate(zip(ids_p, stems_p)):
        if key in idx_p:
            raise ValueError(f"Duplicate (id, stem) pair in protected: {key}.")
        idx_p[key] = i

    idx_r: dict[tuple[str, str], int] = {}
    for i, key in enumerate(zip(ids_r, stems_r)):
        if key in idx_r:
            raise ValueError(f"Duplicate (id, stem) pair in reference: {key}.")
        idx_r[key] = i

    missing_in_ref = set(idx_p) - set(idx_r)
    missing_in_prot = set(idx_r) - set(idx_p)
    if missing_in_ref or missing_in_prot:
        parts = []
        if missing_in_ref:
            sample = sorted(missing_in_ref)[:3]
            parts.append(
                f"{len(missing_in_ref)} pair(s) missing in reference (e.g. {sample})"
            )
        if missing_in_prot:
            sample = sorted(missing_in_prot)[:3]
            parts.append(
                f"{len(missing_in_prot)} pair(s) missing in protected (e.g. {sample})"
            )
        raise ValueError("Mismatched (id, stem) pairs: " + "; ".join(parts) + ".")

    keys = list(idx_p.keys())
    order_p = [idx_p[k] for k in keys]
    order_r = [idx_r[k] for k in keys]
    scores = np.clip(np.sum(emb_p[order_p] * emb_r[order_r], axis=1), -1.0, 1.0)
    return float(np.mean(scores < float(threshold)) * 100.0)


def eer_auc(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, Any]:
    """Compute Equal Error Rate (EER), ROC-AUC, and ROC curve points.

    EER is found as the unique intersection of the piecewise-linear ROC curve
    ``(fpr, tpr)`` with the line ``fpr = 1 - tpr`` (``FMR = FNMR``).

    Args:
        genuine: 1D array of same-identity similarity scores.
        impostor: 1D array of different-identity similarity scores.

    Returns:
        Dict with keys:
            - ``eer`` (float): Equal Error Rate in ``[0.0, 1.0]``.
            - ``auc`` (float): Area Under the ROC Curve in ``[0.0, 1.0]``.
            - ``fpr`` (np.ndarray): False Positive Rates (FMR) along ROC.
            - ``tpr`` (np.ndarray): True Positive Rates (1 - FNMR) along ROC.

    Note:
        Matches FaceAnonyMixer Sec. 4, Table 5, and Fig. 8 (E3).
    """
    gen = _as_1d_finite_float64(genuine, "genuine")
    imp = _as_1d_finite_float64(impostor, "impostor")

    y_true = np.concatenate(
        [np.ones(gen.size, dtype=np.int32), np.zeros(imp.size, dtype=np.int32)]
    )
    y_score = np.concatenate([gen, imp])

    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    roc_auc = float(sk_auc(fpr, tpr))

    # Along ROC, h = fpr - fnr = fpr + tpr - 1 increases monotonically from -1 to +1.
    h = fpr + tpr - 1.0
    zero_idx = np.flatnonzero(h == 0.0)
    if zero_idx.size > 0:
        eer = float(fpr[zero_idx[0]])
    else:
        pos_idx = np.flatnonzero(h > 0.0)
        k = int(pos_idx[0]) - 1
        alpha = -h[k] / (h[k + 1] - h[k])
        eer = float(fpr[k] + alpha * (fpr[k + 1] - fpr[k]))

    eer = float(np.clip(eer, 0.0, 1.0))
    return {
        "eer": eer,
        "auc": roc_auc,
        "fpr": np.asarray(fpr, dtype=np.float64),
        "tpr": np.asarray(tpr, dtype=np.float64),
    }


def d_sys(
    mated: np.ndarray,
    non_mated: np.ndarray,
    omega: float = 1.0,
    bins: int = 100,
) -> dict[str, Any]:
    """Compute Gomez-Barrero et al. (2017) local and global unlinkability.

    Estimates score probability densities ``p(s | mated)`` and
    ``p(s | non-mated)`` over ``bins`` shared equal-width histogram bins
    spanning ``[min(scores), max(scores)]``, then evaluates:

    - ``LR(s) = p(s | mated) / p(s | non-mated)``
    - ``D(s) = 0`` if ``LR(s) * omega <= 1``, else
      ``2 * LR(s) * omega / (1 + LR(s) * omega) - 1``
      (computed stably as ``(omega * p_m - p_nm) / (omega * p_m + p_nm)``)
    - ``D_sys = integral p(s | mated) * D(s) ds``

    Args:
        mated: 1D array of cross-key scores for same-identity pairs.
        non_mated: 1D array of cross-key scores for different-identity pairs.
        omega: Prior odds ratio ``P(H_mated) / P(H_non_mated)`` (> 0, default 1.0).
        bins: Number of equal-width histogram bins (>= 1, default 100).

    Returns:
        Dict with keys:
            - ``d_sys`` (float): Global unlinkability score in ``[0.0, 1.0]``.
            - ``bin_centers`` (np.ndarray): Bin centers, shape ``(bins,)``.
            - ``d_local`` (np.ndarray): Local linkability ``D(s)``, shape ``(bins,)``.
            - ``p_mated`` (np.ndarray): Mated density ``p(s | mated)``, shape ``(bins,)``.
            - ``p_non_mated`` (np.ndarray): Non-mated density ``p(s | non-mated)``,
              shape ``(bins,)``.

    Note:
        Matches Gomez-Barrero et al. (IEEE TIFS, 2017) and FaceAnonyMixer
        Sec. 4.1, Fig. 5 (E6).
    """
    mated_arr = _as_1d_finite_float64(mated, "mated")
    non_mated_arr = _as_1d_finite_float64(non_mated, "non_mated")

    if isinstance(omega, bool) or not np.isfinite(omega) or omega <= 0.0:
        raise ValueError(f"omega must be finite and > 0, got {omega!r}.")
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}.")
    bins_int = int(bins)

    s_min = float(min(mated_arr.min(), non_mated_arr.min()))
    s_max = float(max(mated_arr.max(), non_mated_arr.max()))
    if s_min == s_max:
        s_min -= 0.5
        s_max += 0.5

    bin_edges = np.linspace(s_min, s_max, bins_int + 1)
    bin_width = float(bin_edges[1] - bin_edges[0])
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    p_mated, _ = np.histogram(mated_arr, bins=bin_edges, density=True)
    p_non_mated, _ = np.histogram(non_mated_arr, bins=bin_edges, density=True)
    p_mated = np.asarray(p_mated, dtype=np.float64)
    p_non_mated = np.asarray(p_non_mated, dtype=np.float64)

    # Equivalent to 2 * (LR * omega) / (1 + LR * omega) - 1 without 0/0 or inf/inf.
    weighted_mated = float(omega) * p_mated
    d_local = np.zeros(bins_int, dtype=np.float64)
    active = weighted_mated > p_non_mated
    d_local[active] = (
        weighted_mated[active] - p_non_mated[active]
    ) / (weighted_mated[active] + p_non_mated[active])

    d_sys_val = float(np.clip(np.sum(p_mated * d_local) * bin_width, 0.0, 1.0))
    return {
        "d_sys": d_sys_val,
        "bin_centers": bin_centers,
        "d_local": d_local,
        "p_mated": p_mated,
        "p_non_mated": p_non_mated,
    }


def _list_image_paths(directory: str) -> list[Path]:
    """Recursively list supported image files under ``directory`` in sorted order."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")
    if not root.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {directory}")

    paths = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if len(paths) < 2:
        raise ValueError(
            f"At least 2 images are required to compute FID, found {len(paths)} "
            f"in '{directory}'."
        )
    return paths


def _frechet_distance(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
) -> float:
    """Compute Frechet distance between two multivariate Gaussians.

    Uses the symmetric Bures-Wasserstein identity
    ``Tr((Sigma_1 Sigma_2)^{1/2}) = sum_i sqrt(lambda_i(Sigma_1^{1/2} Sigma_2 Sigma_1^{1/2}))``
    so singular / rank-deficient covariance matrices (e.g. ``N < 2048``) remain
    real, accurate, and free of ``sqrtm`` instability.
    """
    mu1 = np.atleast_1d(np.asarray(mu1, dtype=np.float64))
    mu2 = np.atleast_1d(np.asarray(mu2, dtype=np.float64))
    sigma1 = np.atleast_2d(np.asarray(sigma1, dtype=np.float64))
    sigma2 = np.atleast_2d(np.asarray(sigma2, dtype=np.float64))

    if mu1.shape != mu2.shape or mu1.ndim != 1:
        raise ValueError(
            f"Mean vectors must be 1D with identical shape, got {mu1.shape} and {mu2.shape}."
        )
    d = mu1.shape[0]
    if sigma1.shape != (d, d) or sigma2.shape != (d, d):
        raise ValueError(
            f"Covariance matrices must have shape ({d}, {d}), got "
            f"{sigma1.shape} and {sigma2.shape}."
        )
    if not (
        np.all(np.isfinite(mu1))
        and np.all(np.isfinite(mu2))
        and np.all(np.isfinite(sigma1))
        and np.all(np.isfinite(sigma2))
    ):
        raise ValueError("Gaussian statistics contain non-finite values.")

    s1 = 0.5 * (sigma1 + sigma1.T)
    s2 = 0.5 * (sigma2 + sigma2.T)

    w1, v1 = linalg.eigh(s1)
    tol = max(float(w1[-1]), 0.0) * 1e-12
    mask = w1 > tol
    if np.any(mask):
        # Factor s1 = A A^T using positive eigenmodes so A^T s2 A has rank <= rank(s1),
        # eliminating spurious sqrt(+1e-15) nullspace drift on rank-deficient covariances.
        a = v1[:, mask] * np.sqrt(w1[mask])
        prod = a.T @ s2 @ a
        prod = 0.5 * (prod + prod.T)
        eigs = linalg.eigvalsh(prod)
        tr_covmean = float(np.sum(np.sqrt(np.maximum(eigs, 0.0))))
    else:
        tr_covmean = 0.0

    diff = mu1 - mu2
    fid_val = float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean)
    return max(0.0, fid_val)


def _load_fid_model(device: Any) -> Any:
    """Load ``pytorch-fid`` Inception-v3 (``pt_inception-2015-12-05``, pool3 2048-d)."""
    try:
        from pytorch_fid.inception import InceptionV3
    except ImportError as exc:
        raise ImportError(
            "FID requires the 'pytorch-fid' package (weights pt_inception-2015-12-05). "
            "Install it with: pip install pytorch-fid"
        ) from exc

    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[2048]
    model = InceptionV3(
        [block_idx],
        resize_input=True,
        normalize_input=True,
    )
    model.eval()
    return model.to(device)


def _extract_fid_features(
    image_paths: list[Path],
    model: Any,
    device: Any,
    batch_size: int = _FID_BATCH_SIZE,
) -> np.ndarray:
    """Resize images to 256x256 in ``[0, 1]`` and extract flattened pool3 features.

    Follows ``pytorch-fid`` preprocessing: inputs stay in ``[0, 1]`` at
    ``256x256`` while ``InceptionV3`` handles internal ``299x299`` resizing and
    ``[-1, 1]`` normalization (avoiding double normalization). Outputs of shape
    ``(B, 2048, 1, 1)`` are flattened to ``(B, 2048)``.
    """
    from PIL import Image
    import torch
    from torchvision import transforms

    preprocess = transforms.Compose(
        [
            transforms.Resize(
                (_FID_IMAGE_SIZE, _FID_IMAGE_SIZE),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
        ]
    )

    batches: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(image_paths), batch_size):
            tensors = []
            for path in image_paths[start : start + batch_size]:
                with Image.open(path) as img:
                    tensors.append(preprocess(img.convert("RGB")))
            batch = torch.stack(tensors, dim=0).to(device)
            feats = model(batch)
            if isinstance(feats, (list, tuple)):
                feats = feats[0]
            if feats.ndim == 4:
                if feats.shape[2] != 1 or feats.shape[3] != 1:
                    feats = torch.nn.functional.adaptive_avg_pool2d(feats, (1, 1))
                feats = feats.squeeze(3).squeeze(2)
            elif feats.ndim > 2:
                feats = torch.flatten(feats, start_dim=1)
            batches.append(feats.detach().cpu().numpy().astype(np.float64, copy=False))

    return np.concatenate(batches, axis=0)


def fid(real_dir: str, fake_dir: str) -> float:
    """Compute Frechet Inception Distance (FID) between two image directories.

    Recursively collects images in ``real_dir`` and ``fake_dir``, resizes both
    sets to ``256x256`` (section 4.3) as ``[0, 1]`` tensors, and extracts
    2048-d pool3 features via ``pytorch_fid.inception.InceptionV3`` using the
    reference ``pt_inception-2015-12-05`` weights (``resize_input=True`` for
    internal ``299x299`` resizing and ``normalize_input=True`` for internal
    ``[-1, 1]`` scaling, without double normalization). The ``(B, 2048, 1, 1)``
    outputs are flattened to ``(B, 2048)`` before computing:
    ``FID = ||mu_r - mu_f||_2^2 + Tr(Sigma_r + Sigma_f - 2 (Sigma_r Sigma_f)^{1/2})``.

    Imports ``torch``, ``torchvision``, ``pytorch_fid``, and ``PIL`` inside the
    function so ``utils.metrics`` remains importable without those packages.

    Args:
        real_dir: Directory of aligned original images (flat or nested).
        fake_dir: Directory of protected images (flat or nested).

    Returns:
        Non-negative FID score (float); lower indicates closer visual
        distribution to real faces.

    Raises:
        ImportError: If ``pytorch-fid`` is not installed.

    Note:
        Matches Heusel et al. (NeurIPS 2017) and FaceAnonyMixer Sec. 4.1 (E4).
        The FaceAnonyMixer paper does not specify which FID implementation or
        weight set was used; ``pytorch-fid`` (``pt_inception-2015-12-05``) is
        used here for comparability with standard published FID benchmarks.
    """
    real_paths = _list_image_paths(real_dir)
    fake_paths = _list_image_paths(fake_dir)

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_fid_model(device)

    real_feats = _extract_fid_features(
        real_paths, model, device, batch_size=_FID_BATCH_SIZE
    )
    fake_feats = _extract_fid_features(
        fake_paths, model, device, batch_size=_FID_BATCH_SIZE
    )

    mu_real = np.mean(real_feats, axis=0)
    sigma_real = np.atleast_2d(np.cov(real_feats, rowvar=False))
    mu_fake = np.mean(fake_feats, axis=0)
    sigma_fake = np.atleast_2d(np.cov(fake_feats, rowvar=False))

    return _frechet_distance(mu_real, sigma_real, mu_fake, sigma_fake)
