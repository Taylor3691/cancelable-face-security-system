"""Unit tests for ``Source/utils/metrics.py`` (CPU-only, no weights/network)."""

import inspect
import subprocess
import sys
import warnings

import numpy as np
from PIL import Image
import pytest

import utils.metrics as metrics_mod
from utils.metrics import (
    _frechet_distance,
    d_sys,
    eer_auc,
    fid,
    genuine_impostor_scores,
    psr,
    threshold_at_fmr,
)


# ── Interface & import isolation ──────────────────────────────────────────────


def test_public_signatures_match_spec():
    assert list(inspect.signature(genuine_impostor_scores).parameters) == ["a", "b"]
    assert inspect.signature(genuine_impostor_scores).parameters["b"].default is None

    assert list(inspect.signature(threshold_at_fmr).parameters) == ["impostor", "fmr"]
    assert list(inspect.signature(psr).parameters) == [
        "protected",
        "reference",
        "threshold",
    ]
    assert list(inspect.signature(eer_auc).parameters) == ["genuine", "impostor"]

    d_params = inspect.signature(d_sys).parameters
    assert list(d_params) == ["mated", "non_mated", "omega", "bins"]
    assert d_params["omega"].default == 1.0
    assert d_params["bins"].default == 100

    assert list(inspect.signature(fid).parameters) == ["real_dir", "fake_dir"]


def test_importing_metrics_does_not_import_torch():
    code = (
        "import sys; "
        "import utils.metrics; "
        "assert 'torch' not in sys.modules; "
        "assert 'torchvision' not in sys.modules; "
        "assert 'pytorch_fid' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(metrics_mod.Path(__file__).resolve().parent.parent / "Source"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ── genuine_impostor_scores ───────────────────────────────────────────────────


def test_genuine_impostor_scores_within_set_hand_computed():
    # 4 unit vectors in R^2: two of person A, two of person B.
    emb = np.array(
        [
            [1.0, 0.0],  # A0
            [0.6, 0.8],  # A1  -> cos(A0, A1) = 0.6
            [0.0, 1.0],  # B0  -> cos(A0, B0) = 0.0, cos(A1, B0) = 0.8
            [-1.0, 0.0],  # B1 -> cos(B0, B1) = 0.0, cos(A0, B1) = -1.0, cos(A1, B1) = -0.6
        ],
        dtype=np.float32,
    )
    emb_set = {"emb": emb, "ids": ["A", "A", "B", "B"], "stems": ["0", "1", "0", "1"]}

    genuine, impostor = genuine_impostor_scores(emb_set)
    assert genuine.dtype == np.float64
    assert impostor.dtype == np.float64
    np.testing.assert_allclose(np.sort(genuine), [0.0, 0.6], atol=1e-6)
    np.testing.assert_allclose(np.sort(impostor), [-1.0, -0.6, 0.0, 0.8], atol=1e-6)


def test_genuine_impostor_scores_cross_set_hand_computed():
    a = {
        "emb": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "ids": ["id1", "id2"],
        "stems": ["s1", "s1"],
    }
    b = {
        "emb": np.array([[0.8, 0.6], [1.0, 0.0], [0.0, -1.0]], dtype=np.float32),
        "ids": ["id1", "id2", "id2"],
        "stems": ["s1", "s1", "s2"],
    }
    mated, non_mated = genuine_impostor_scores(a, b)
    # Mated: (id1, id1) -> 0.8; (id2, id2_0) -> 0.0; (id2, id2_1) -> -1.0
    # Non-mated: (id1, id2_0) -> 1.0; (id1, id2_1) -> 0.0; (id2, id1) -> 0.6
    np.testing.assert_allclose(np.sort(mated), [-1.0, 0.0, 0.8], atol=1e-6)
    np.testing.assert_allclose(np.sort(non_mated), [0.0, 0.6, 1.0], atol=1e-6)


def test_genuine_impostor_scores_chunking_matches_bruteforce(monkeypatch):
    rng = np.random.default_rng(7)
    emb_a = rng.normal(size=(9, 8)).astype(np.float32)
    emb_a /= np.linalg.norm(emb_a, axis=1, keepdims=True)
    ids_a = ["p0", "p0", "p1", "p1", "p1", "p2", "p3", "p3", "p4"]
    a = {"emb": emb_a, "ids": ids_a, "stems": [str(i) for i in range(9)]}

    emb_b = rng.normal(size=(7, 8)).astype(np.float32)
    emb_b /= np.linalg.norm(emb_b, axis=1, keepdims=True)
    ids_b = ["p0", "p1", "p2", "p2", "p4", "p5", "p5"]
    b = {"emb": emb_b, "ids": ids_b, "stems": [str(i) for i in range(7)]}

    monkeypatch.setattr(metrics_mod, "_SCORE_BLOCK_SIZE", 2)
    gen_w, imp_w = genuine_impostor_scores(a)
    gen_c, imp_c = genuine_impostor_scores(a, b)

    # Brute-force within-set reference
    ea64 = emb_a.astype(np.float64)
    ea64 /= np.linalg.norm(ea64, axis=1, keepdims=True)
    exp_gen_w, exp_imp_w = [], []
    for i in range(len(ids_a)):
        for j in range(i + 1, len(ids_a)):
            s = float(np.clip(ea64[i] @ ea64[j], -1.0, 1.0))
            (exp_gen_w if ids_a[i] == ids_a[j] else exp_imp_w).append(s)
    np.testing.assert_allclose(np.sort(gen_w), np.sort(exp_gen_w), atol=1e-12)
    np.testing.assert_allclose(np.sort(imp_w), np.sort(exp_imp_w), atol=1e-12)

    # Brute-force cross-set reference
    eb64 = emb_b.astype(np.float64)
    eb64 /= np.linalg.norm(eb64, axis=1, keepdims=True)
    exp_gen_c, exp_imp_c = [], []
    for i in range(len(ids_a)):
        for j in range(len(ids_b)):
            s = float(np.clip(ea64[i] @ eb64[j], -1.0, 1.0))
            (exp_gen_c if ids_a[i] == ids_b[j] else exp_imp_c).append(s)
    np.testing.assert_allclose(np.sort(gen_c), np.sort(exp_gen_c), atol=1e-12)
    np.testing.assert_allclose(np.sort(imp_c), np.sort(exp_imp_c), atol=1e-12)


def test_genuine_impostor_scores_edge_cases_and_validation(tmp_path):
    # Single sample -> empty arrays
    single = {"emb": np.array([[3.0, 4.0]], dtype=np.float32), "ids": ["a"], "stems": ["0"]}
    g, im = genuine_impostor_scores(single)
    assert g.size == 0 and im.size == 0

    # Unnormalized vectors are normalized automatically; NpzFile works directly
    npz_path = tmp_path / "emb.npz"
    np.savez(
        npz_path,
        emb=np.array([[2.0, 0.0], [0.0, 5.0]], dtype=np.float32),
        ids=np.array(["a", "b"]),
        stems=np.array(["0", "0"]),
    )
    with np.load(npz_path) as data:
        g2, im2 = genuine_impostor_scores(data)
    assert g2.size == 0
    np.testing.assert_allclose(im2, [0.0], atol=1e-12)

    # Zero-norm vector raises
    with pytest.raises(ValueError, match="zero-norm"):
        genuine_impostor_scores({"emb": np.array([[0.0, 0.0], [1.0, 0.0]]), "ids": ["a", "b"]})

    # Dimension mismatch raises
    with pytest.raises(ValueError, match="dimensions"):
        genuine_impostor_scores(
            {"emb": np.array([[1.0, 0.0]]), "ids": ["a"]},
            {"emb": np.array([[1.0, 0.0, 0.0]]), "ids": ["a"]},
        )


# ── threshold_at_fmr ──────────────────────────────────────────────────────────


def test_threshold_at_fmr_no_ties_exact():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        t10 = threshold_at_fmr(scores, 0.1)
        t20 = threshold_at_fmr(scores, 0.2)
        t100 = threshold_at_fmr(scores, 1.0)
    assert len(rec) == 0
    assert t10 == pytest.approx(1.0)
    assert t20 == pytest.approx(0.9)
    assert t100 == pytest.approx(0.1)
    assert np.mean(scores >= t10) == pytest.approx(0.1)
    assert np.mean(scores >= t20) == pytest.approx(0.2)
    assert np.mean(scores >= t100) == pytest.approx(1.0)


def test_threshold_at_fmr_ties_at_boundary_never_exceeds_fmr():
    # Three tied scores at 0.8 straddle the top-20% boundary.
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.8, 0.8, 1.0])
    thr = threshold_at_fmr(scores, 0.2)
    emp_fmr = float(np.mean(scores >= thr))
    assert emp_fmr <= 0.2
    assert emp_fmr == pytest.approx(0.1)
    assert thr > 0.8 and thr < 1.0

    # At FMR = 0.4, all 4 scores >= 0.8 fit within the budget, so thr == 0.8.
    thr_40 = threshold_at_fmr(scores, 0.4)
    assert thr_40 == pytest.approx(0.8)
    assert float(np.mean(scores >= thr_40)) == pytest.approx(0.4)

    # All scores identical
    tied_all = np.full(10, 0.5)
    thr_all = threshold_at_fmr(tied_all, 0.2)
    assert float(np.mean(tied_all >= thr_all)) == 0.0
    assert thr_all > 0.5


def test_threshold_at_fmr_float32_ties_nep50_safe():
    # Under NumPy 2.x NEP 50, comparing float32 array with Python float casts
    # the Python float to float32. Ensure empirical FMR still never exceeds target.
    scores_f32 = np.array([0.8, 0.8, 0.8, 0.9], dtype=np.float32)
    thr = threshold_at_fmr(scores_f32, 0.5)
    emp_fmr = float(np.mean(scores_f32 >= thr))
    assert emp_fmr <= 0.5
    assert emp_fmr == pytest.approx(0.25)


def test_threshold_at_fmr_warns_when_undersampled_and_stays_conservative():
    scores = np.linspace(0.0, 0.9, 50)
    with pytest.warns(UserWarning, match="smaller than 1/FMR"):
        thr = threshold_at_fmr(scores, 0.01)  # needs >= 100 pairs
    assert float(np.mean(scores >= thr)) == 0.0
    assert thr > 0.9


def test_threshold_at_fmr_monotonic_with_decreasing_fmr():
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.8, 0.8, 1.0])
    fmrs = [1.0, 0.5, 0.4, 0.3, 0.2, 0.1]
    thresholds = [threshold_at_fmr(scores, f) for f in fmrs]
    for prev, curr in zip(thresholds, thresholds[1:]):
        assert curr >= prev
    for f, t in zip(fmrs, thresholds):
        assert float(np.mean(scores >= t)) <= f


def test_threshold_at_fmr_invalid_inputs():
    with pytest.raises(ValueError):
        threshold_at_fmr(np.array([]), 0.1)
    with pytest.raises(ValueError):
        threshold_at_fmr(np.array([0.1, np.nan]), 0.1)
    with pytest.raises(ValueError):
        threshold_at_fmr(np.array([0.1, 0.2]), 0.0)
    with pytest.raises(ValueError):
        threshold_at_fmr(np.array([0.1, 0.2]), 1.1)
    with pytest.raises(ValueError):
        threshold_at_fmr(np.array([0.1, 0.2]), True)


# ── psr ───────────────────────────────────────────────────────────────────────


def test_psr_four_image_hand_computed_and_order_invariant():
    # Reference: all [1, 0]. Protected: known cosines 0.9, 0.5, 0.4, -0.2 in shuffled order.
    ref = {
        "emb": np.array([[1.0, 0.0]] * 4, dtype=np.float32),
        "ids": ["p1", "p1", "p2", "p3"],
        "stems": ["img1", "img2", "img1", "img1"],
    }

    def vec_with_cos(c: float) -> list[float]:
        return [c, float(np.sqrt(max(0.0, 1.0 - c * c)))]

    prot = {
        "emb": np.array(
            [
                vec_with_cos(-0.2),  # (p3, img1)
                vec_with_cos(0.5),  # (p1, img2)
                vec_with_cos(0.9),  # (p1, img1)
                vec_with_cos(0.4),  # (p2, img1)
            ],
            dtype=np.float32,
        ),
        "ids": ["p3", "p1", "p1", "p2"],
        "stems": ["img1", "img2", "img1", "img1"],
    }

    # At threshold = 0.5: score == 0.5 is a match (>= threshold), so only 0.4 and -0.2 succeed -> 50%.
    assert psr(prot, ref, threshold=0.5) == pytest.approx(50.0)
    # At threshold = 0.51: 0.5, 0.4, -0.2 succeed -> 75%.
    assert psr(prot, ref, threshold=0.51) == pytest.approx(75.0)
    # At threshold = 0.95: all 4 succeed -> 100%.
    assert psr(prot, ref, threshold=0.95) == pytest.approx(100.0)
    # At threshold = -0.5: 0 succeed -> 0%.
    assert psr(prot, ref, threshold=-0.5) == pytest.approx(0.0)


def test_psr_raises_on_missing_or_duplicate_pairs():
    ref = {
        "emb": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "ids": ["p1", "p2"],
        "stems": ["a", "b"],
    }
    missing_in_prot = {
        "emb": np.array([[1.0, 0.0]], dtype=np.float32),
        "ids": ["p1"],
        "stems": ["a"],
    }
    with pytest.raises(ValueError, match="missing in protected"):
        psr(missing_in_prot, ref, threshold=0.5)

    extra_in_prot = {
        "emb": np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32),
        "ids": ["p1", "p2", "p3"],
        "stems": ["a", "b", "c"],
    }
    with pytest.raises(ValueError, match="missing in reference"):
        psr(extra_in_prot, ref, threshold=0.5)

    dup_prot = {
        "emb": np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        "ids": ["p1", "p1"],
        "stems": ["a", "a"],
    }
    with pytest.raises(ValueError, match="Duplicate"):
        psr(dup_prot, ref, threshold=0.5)


# ── eer_auc ───────────────────────────────────────────────────────────────────


def test_eer_auc_perfect_separation_and_inversion_and_overlap():
    # Perfectly separated -> EER = 0.0, AUC = 1.0
    res_sep = eer_auc(np.array([0.8, 0.9, 1.0]), np.array([-0.2, 0.0, 0.2]))
    assert set(res_sep.keys()) == {"eer", "auc", "fpr", "tpr"}
    assert res_sep["eer"] == pytest.approx(0.0)
    assert res_sep["auc"] == pytest.approx(1.0)
    assert res_sep["fpr"][0] == 0.0 and res_sep["fpr"][-1] == 1.0
    assert res_sep["tpr"][0] == 0.0 and res_sep["tpr"][-1] == 1.0

    # Completely inverted -> EER = 1.0, AUC = 0.0
    res_inv = eer_auc(np.array([-0.2, 0.0, 0.2]), np.array([0.8, 0.9, 1.0]))
    assert res_inv["eer"] == pytest.approx(1.0)
    assert res_inv["auc"] == pytest.approx(0.0)

    # Identical distributions -> EER = 0.5, AUC = 0.5
    same = np.array([0.1, 0.3, 0.5, 0.7])
    res_same = eer_auc(same, same)
    assert res_same["eer"] == pytest.approx(0.5)
    assert res_same["auc"] == pytest.approx(0.5)


def test_eer_auc_hand_computed_partial_overlap():
    # Horizontal crossing: ROC vertices (0, 0) -> (0, 2/3) -> (1/2, 2/3) -> (1/2, 1) -> (1, 1)
    # Crosses fpr = 1 - tpr at fpr = 1/3, tpr = 2/3 -> EER = 1/3; AUC = 0.5*2/3 + 0.5*1 = 5/6.
    res_h = eer_auc(np.array([0.4, 0.8, 0.9]), np.array([0.1, 0.5]))
    assert res_h["eer"] == pytest.approx(1.0 / 3.0)
    assert res_h["auc"] == pytest.approx(5.0 / 6.0)

    # Vertical crossing: ROC vertices (0, 0) -> (0, 1/3) -> (1/2, 1/3) -> (1/2, 1) -> (1, 1)
    # Crosses fpr = 1 - tpr at fpr = 1/2, tpr = 1/2 -> EER = 1/2; AUC = 0.5*1/3 + 0.5*1 = 2/3.
    res_v = eer_auc(np.array([0.6, 0.7, 0.9]), np.array([0.1, 0.8]))
    assert res_v["eer"] == pytest.approx(0.5)
    assert res_v["auc"] == pytest.approx(2.0 / 3.0)


def test_eer_auc_invalid_inputs():
    with pytest.raises(ValueError):
        eer_auc(np.array([]), np.array([0.1]))
    with pytest.raises(ValueError):
        eer_auc(np.array([0.5]), np.array([np.inf]))


# ── d_sys ─────────────────────────────────────────────────────────────────────


def test_d_sys_identical_and_completely_separated():
    rng = np.random.default_rng(42)
    base = rng.normal(loc=0.1, scale=0.15, size=2000)

    # Identical distributions -> D_sys = 0.0
    res_id = d_sys(base, base, omega=1.0, bins=100)
    assert set(res_id.keys()) == {
        "d_sys",
        "bin_centers",
        "d_local",
        "p_mated",
        "p_non_mated",
    }
    assert res_id["d_sys"] == pytest.approx(0.0, abs=1e-12)
    assert np.all(res_id["d_local"] == 0.0)
    assert res_id["bin_centers"].shape == (100,)

    # Completely separated distributions -> D_sys == 1.0 (or ~1.0)
    mated_sep = rng.normal(loc=0.8, scale=0.03, size=2000)
    non_mated_sep = rng.normal(loc=0.0, scale=0.03, size=2000)
    res_sep = d_sys(mated_sep, non_mated_sep, omega=1.0, bins=100)
    assert res_sep["d_sys"] == pytest.approx(1.0, abs=1e-2)

    # Disjoint uniform intervals -> exact 1.0
    res_disjoint = d_sys(np.linspace(0.6, 0.9, 500), np.linspace(0.0, 0.3, 500), bins=50)
    assert res_disjoint["d_sys"] == pytest.approx(1.0, abs=1e-12)


def test_d_sys_hand_computed_two_bin_formula():
    # Bin 0 ([0.25, 0.5)): p_m prop 1/4, p_nm prop 3/4 -> LR = 1/3
    # Bin 1 ([0.5, 0.75]): p_m prop 3/4, p_nm prop 1/4 -> LR = 3
    mated = np.array([0.25, 0.75, 0.75, 0.75])
    non_mated = np.array([0.25, 0.25, 0.25, 0.75])

    # omega = 1.0: D0 = 0, D1 = 2*3/(1+3) - 1 = 0.5 -> D_sys = 0.75 * 0.5 = 0.375
    res1 = d_sys(mated, non_mated, omega=1.0, bins=2)
    assert res1["d_sys"] == pytest.approx(0.375)
    np.testing.assert_allclose(res1["d_local"], [0.0, 0.5])

    # omega = 2.0: Bin 0 LR*omega = 2/3 <= 1 -> D0 = 0; Bin 1 LR*omega = 6 -> D1 = 5/7
    # D_sys = 0.75 * (5/7) = 15/28
    res2 = d_sys(mated, non_mated, omega=2.0, bins=2)
    assert res2["d_sys"] == pytest.approx(15.0 / 28.0)
    np.testing.assert_allclose(res2["d_local"], [0.0, 5.0 / 7.0])


def test_d_sys_constant_identical_scores_no_nan():
    const = np.full(10, 0.5)
    res = d_sys(const, const, omega=1.0, bins=20)
    assert res["d_sys"] == pytest.approx(0.0)
    assert np.all(np.isfinite(res["d_local"]))
    assert np.all(np.isfinite(res["p_mated"]))


def test_d_sys_invalid_inputs():
    with pytest.raises(ValueError):
        d_sys(np.array([]), np.array([0.1]))
    with pytest.raises(ValueError):
        d_sys(np.array([0.1]), np.array([0.2]), omega=0.0)
    with pytest.raises(ValueError):
        d_sys(np.array([0.1]), np.array([0.2]), bins=0)
    with pytest.raises(ValueError):
        d_sys(np.array([0.1]), np.array([0.2]), bins=True)


# ── fid & _frechet_distance ───────────────────────────────────────────────────


def test_frechet_distance_hand_computed():
    mu1 = np.array([1.0, 2.0])
    mu2 = np.array([4.0, 6.0])
    eye = np.eye(2)

    # Identical Gaussians -> 0.0
    assert _frechet_distance(mu1, eye, mu1, eye) == pytest.approx(0.0, abs=1e-12)

    # Mean shift only: ||(3, 4)||^2 = 25.0
    assert _frechet_distance(mu1, eye, mu2, eye) == pytest.approx(25.0, abs=1e-12)

    # Diagonal covariances: sum (sqrt(a_i) - sqrt(b_i))^2 = (2 - 3)^2 + (3 - 1)^2 = 5.0
    s1 = np.diag([4.0, 9.0])
    s2 = np.diag([9.0, 1.0])
    assert _frechet_distance(mu1, s1, mu1, s2) == pytest.approx(5.0, abs=1e-12)


def test_frechet_distance_singular_rank_deficient_covariances():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(10, 64))
    y = rng.normal(loc=0.5, size=(10, 64))
    mu_x, s_x = x.mean(axis=0), np.cov(x, rowvar=False)
    mu_y, s_y = y.mean(axis=0), np.cov(y, rowvar=False)

    assert _frechet_distance(mu_x, s_x, mu_x, s_x) == pytest.approx(0.0, abs=1e-9)
    d_xy = _frechet_distance(mu_x, s_x, mu_y, s_y)
    d_yx = _frechet_distance(mu_y, s_y, mu_x, s_x)
    assert d_xy > 0.0
    assert d_xy == pytest.approx(d_yx, rel=1e-9)


def _save_solid_images(root, colors, size=(64, 64)):
    for idx, rgb in enumerate(colors):
        subdir = root / f"id_{idx % 2}"
        subdir.mkdir(parents=True, exist_ok=True)
        arr = np.full((size[1], size[0], 3), rgb, dtype=np.uint8)
        Image.fromarray(arr).save(subdir / f"img_{idx}.png")


def test_fid_end_to_end_with_mock_model(monkeypatch, tmp_path):
    import torch

    seen_shapes = []
    seen_ranges = []

    class FakeInception(torch.nn.Module):
        def forward(self, x):
            seen_shapes.append(tuple(x.shape))
            seen_ranges.append((float(x.min()), float(x.max())))
            # Mimic pytorch-fid InceptionV3: return [tensor] with shape (B, C, 1, 1).
            mean = x.mean(dim=(2, 3))
            std = x.std(dim=(2, 3), unbiased=False)
            feats = torch.cat([mean, std], dim=1)
            return [feats.unsqueeze(-1).unsqueeze(-1)]

    monkeypatch.setattr(metrics_mod, "_load_fid_model", lambda device: FakeInception())
    monkeypatch.setattr(metrics_mod, "_FID_BATCH_SIZE", 3)

    real_dir = tmp_path / "real"
    same_dir = tmp_path / "same_other_res"
    diff_dir = tmp_path / "diff"

    real_colors = [(0, 40, 60), (40, 60, 80), (60, 80, 100), (80, 100, 255)]
    diff_colors = [(200, 30, 30), (220, 40, 20), (240, 50, 10), (180, 20, 40)]

    _save_solid_images(real_dir, real_colors, size=(64, 64))
    _save_solid_images(same_dir, real_colors, size=(320, 320))
    _save_solid_images(diff_dir, diff_colors, size=(128, 128))

    # Identical solid images (even from different source resolutions) -> FID == 0.0
    fid_same = fid(str(real_dir), str(same_dir))
    assert fid_same == pytest.approx(0.0, abs=1e-6)
    # 4 images resized to 256x256 with batch size 3 -> (3, 3, 256, 256) and (1, 3, 256, 256).
    assert seen_shapes == [
        (3, 3, 256, 256),
        (1, 3, 256, 256),
        (3, 3, 256, 256),
        (1, 3, 256, 256),
    ]
    # Inputs must stay in [0, 1] (no double normalization); first batch includes 0, second includes 255.
    assert all(0.0 <= lo and hi <= 1.0 for lo, hi in seen_ranges)
    assert seen_ranges[0][0] == pytest.approx(0.0, abs=1e-6)
    assert seen_ranges[1][1] == pytest.approx(1.0, abs=1e-6)

    # Distinct color distributions -> FID > 0.0
    fid_diff = fid(str(real_dir), str(diff_dir))
    assert fid_diff > 0.1


def test_fid_flattens_2048_pool3_output_including_single_image_batch(tmp_path):
    import torch

    class FakePool3Inception(torch.nn.Module):
        def forward(self, x):
            assert x.shape[1:] == (3, 256, 256)
            assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
            b = x.shape[0]
            return [torch.ones((b, 2048, 1, 1), dtype=torch.float32)]

    img_dir = tmp_path / "imgs"
    _save_solid_images(img_dir, [(10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120)])
    paths = metrics_mod._list_image_paths(str(img_dir))
    feats = metrics_mod._extract_fid_features(
        paths, FakePool3Inception(), torch.device("cpu"), batch_size=3
    )
    assert feats.shape == (4, 2048)
    assert feats.dtype == np.float64


def test_load_fid_model_wiring_and_missing_package_error(monkeypatch):
    import types
    import torch

    # Missing pytorch-fid raises ImportError with install command.
    monkeypatch.setitem(sys.modules, "pytorch_fid", None)
    monkeypatch.setitem(sys.modules, "pytorch_fid.inception", None)
    with pytest.raises(ImportError, match=r"pip install pytorch-fid"):
        metrics_mod._load_fid_model(torch.device("cpu"))

    # Present pytorch-fid is instantiated with pool3 (2048), resize_input=True, normalize_input=True.
    captured = {}

    class StubInceptionV3(torch.nn.Module):
        BLOCK_INDEX_BY_DIM = {64: 0, 192: 1, 768: 2, 2048: 3}

        def __init__(self, output_blocks, resize_input=True, normalize_input=True):
            super().__init__()
            captured["output_blocks"] = list(output_blocks)
            captured["resize_input"] = resize_input
            captured["normalize_input"] = normalize_input

    fake_pkg = types.ModuleType("pytorch_fid")
    fake_pkg.__path__ = []
    fake_inc = types.ModuleType("pytorch_fid.inception")
    fake_inc.InceptionV3 = StubInceptionV3
    fake_pkg.inception = fake_inc

    monkeypatch.setitem(sys.modules, "pytorch_fid", fake_pkg)
    monkeypatch.setitem(sys.modules, "pytorch_fid.inception", fake_inc)

    model = metrics_mod._load_fid_model(torch.device("cpu"))
    assert captured == {
        "output_blocks": [3],
        "resize_input": True,
        "normalize_input": True,
    }
    assert model.training is False


def test_fid_validation_errors(tmp_path):
    missing = tmp_path / "does_not_exist"
    one_img_dir = tmp_path / "one_img"
    _save_solid_images(one_img_dir, [(10, 20, 30)])

    with pytest.raises(FileNotFoundError):
        fid(str(missing), str(one_img_dir))
    with pytest.raises(ValueError, match="At least 2 images"):
        fid(str(one_img_dir), str(one_img_dir))
