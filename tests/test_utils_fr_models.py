"""Unit tests for ``Source/utils/fr_models.py`` (Task T4).

All tests run purely on CPU without GPU, network access, real datasets, or
pretrained weight files. Heavy optional libraries (``clip``, ``facenet_pytorch``,
``gdown``) are mocked or omitted.
"""

from __future__ import annotations

import hashlib
import inspect
import os
from pathlib import Path
import sys
import types
import zipfile

import cv2
import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from utils import fr_models


# ── Helpers / fakes ───────────────────────────────────────────────────────────

def _make_rgb_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (128, 128)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    Image.fromarray(arr, mode="RGB").save(path)


class _DeterministicFakeModel(nn.Module):
    """Unnormalized linear-ish feature extractor producing distinct vectors per input."""

    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.calls: list[tuple[int, ...]] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls.append(tuple(x.shape))
        # Produce non-unit-norm deterministic embeddings from channel means & spatial moments
        b = x.shape[0]
        c_mean = x.mean(dim=(2, 3))  # (B, 3)
        c_std = x.std(dim=(2, 3))    # (B, 3)
        base = torch.cat([c_mean, c_std], dim=1)  # (B, 6)
        reps = (self.out_dim + 5) // 6
        feats = base.repeat(1, reps)[:, : self.out_dim]
        # Scale by 7.5 + offset so raw vectors are definitely not unit norm
        return feats * 7.5 + torch.arange(1, self.out_dim + 1, dtype=x.dtype, device=x.device)


class _FakeMTCNN:
    """Fake MTCNN detector whose detections can be controlled per image."""

    def __init__(self, fail_on_red_below: int = -1) -> None:
        self.fail_on_red_below = fail_on_red_below
        self.calls = 0

    def detect(self, img: Image.Image, landmarks: bool = True):
        self.calls += 1
        arr = np.asarray(img)
        if int(arr[..., 0].mean()) < self.fail_on_red_below:
            return None, [None], None
        w, h = img.size
        boxes = np.array([[w * 0.15, h * 0.15, w * 0.85, h * 0.85]], dtype=np.float32)
        probs = np.array([0.99], dtype=np.float32)
        pts = np.array(
            [[
                [w * 0.35, h * 0.40],
                [w * 0.65, h * 0.40],
                [w * 0.50, h * 0.55],
                [w * 0.38, h * 0.72],
                [w * 0.62, h * 0.72],
            ]],
            dtype=np.float32,
        )
        return (boxes, probs, pts) if landmarks else (boxes, probs)


# ── Interface & spec checks ───────────────────────────────────────────────────

def test_public_interface_and_constants():
    assert fr_models.FR_NAMES == ("irse50", "ir152", "facenet", "mobileface")
    assert set(fr_models.MODEL_SPECS.keys()) == set(fr_models.FR_NAMES)
    assert set(fr_models.WEIGHT_SOURCES.keys()) == set(fr_models.FR_NAMES)

    # Check exact callable signatures from docs/orca_spec.md §4.2
    sig_dl = inspect.signature(fr_models.download_fr_weights)
    req_dl = [
        p.name for p in sig_dl.parameters.values()
        if p.default is inspect.Parameter.empty
    ]
    assert req_dl == []

    sig_emb = inspect.signature(fr_models.embed_folder)
    pos_params = [
        p.name for p in sig_emb.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    assert pos_params == ["root", "model", "cache"]
    assert sig_emb.parameters["cache"].default is None

    # IRSE50 overlap flag is documented explicitly
    assert fr_models.MODEL_SPECS["irse50"]["reuses_arcface_loss_weights"] is True
    for other in ("ir152", "facenet", "mobileface"):
        assert fr_models.MODEL_SPECS[other]["reuses_arcface_loss_weights"] is False


def test_preprocessing_sizes_and_normalization():
    black = Image.fromarray(np.zeros((200, 200, 3), dtype=np.uint8), mode="RGB")
    white = Image.fromarray(np.full((200, 200, 3), 255, dtype=np.uint8), mode="RGB")

    for name in ("irse50", "ir152", "mobileface"):
        t_black = fr_models.preprocess_face(black, name)
        t_white = fr_models.preprocess_face(white, name)
        assert t_black.shape == (3, 112, 112)
        assert t_black.dtype == torch.float32
        assert torch.allclose(t_black, torch.full_like(t_black, -1.0), atol=1e-6)
        assert torch.allclose(t_white, torch.full_like(t_white, 1.0), atol=1e-6)

    t_fn_black = fr_models.preprocess_face(black, "facenet")
    t_fn_white = fr_models.preprocess_face(white, "facenet")
    assert t_fn_black.shape == (3, 160, 160)
    assert t_fn_black.dtype == torch.float32
    assert torch.allclose(t_fn_black, torch.full_like(t_fn_black, -127.5 / 128.0), atol=1e-6)
    assert torch.allclose(t_fn_white, torch.full_like(t_fn_white, 127.5 / 128.0), atol=1e-6)


# ── Embedding extraction, L2 norm, id/stem order, caching, fallback ───────────

@pytest.mark.parametrize("model_name", fr_models.FR_NAMES)
def test_embed_folder_l2_norm_ordering_and_cache(tmp_path: Path, model_name: str, monkeypatch: pytest.MonkeyPatch):
    # Create folders intentionally out of sorted order
    data_root = tmp_path / "imgs"
    _make_rgb_image(data_root / "id_b" / "img_02.jpg", (200, 50, 50))
    _make_rgb_image(data_root / "id_b" / "img_01.jpg", (180, 70, 60))
    _make_rgb_image(data_root / "id_a" / "b_face.jpg", (210, 120, 40))
    _make_rgb_image(data_root / "id_a" / "a_face.jpg", (230, 190, 80))
    # Stray non-image file and root-level file should be ignored
    (data_root / "id_a" / "notes.txt").write_text("ignore", encoding="utf-8")
    (data_root / "readme.txt").write_text("ignore", encoding="utf-8")

    fake_model = _DeterministicFakeModel(out_dim=16)
    fake_mtcnn = _FakeMTCNN()
    monkeypatch.setattr(fr_models, "load_fr_model", lambda m, **kw: fake_model)
    monkeypatch.setattr(fr_models, "_create_mtcnn_detector", lambda dev: fake_mtcnn)

    cache_file = tmp_path / "cache" / f"{model_name}.npz"
    res = fr_models.embed_folder(str(data_root), model_name, cache=str(cache_file))

    assert res["ids"] == ["id_a", "id_a", "id_b", "id_b"]
    assert res["stems"] == ["a_face", "b_face", "img_01", "img_02"]
    assert res["fallback_count"] == 0
    assert res["emb"].dtype == np.float32
    assert res["emb"].shape == (4, 16)

    # Every embedding row must be L2-normalized to unit length
    norms = np.linalg.norm(res["emb"], axis=1)
    np.testing.assert_allclose(norms, np.ones(4, dtype=np.float32), atol=1e-6)

    # Expected model input spatial size was passed to model
    expected_hw = fr_models.MODEL_SPECS[model_name]["input_size"]
    assert fake_model.calls == [(4, 3, expected_hw[0], expected_hw[1])]
    assert cache_file.is_file()

    # Cache hit: must NOT re-run model or detector, and must match bit-for-bit
    def _boom(*args, **kwargs):
        raise AssertionError("Should not invoke model/detector on cache hit")

    monkeypatch.setattr(fr_models, "load_fr_model", _boom)
    monkeypatch.setattr(fr_models, "_create_mtcnn_detector", _boom)
    cached = fr_models.embed_folder(str(data_root), model_name, cache=str(cache_file))

    assert cached["ids"] == res["ids"]
    assert cached["stems"] == res["stems"]
    assert cached["fallback_count"] == res["fallback_count"]
    assert cached["emb"].dtype == np.float32
    np.testing.assert_array_equal(cached["emb"], res["emb"])


def test_embed_folder_cache_model_mismatch_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_root = tmp_path / "imgs"
    _make_rgb_image(data_root / "id1" / "001.jpg", (200, 100, 100))

    monkeypatch.setattr(fr_models, "load_fr_model", lambda m, **kw: _DeterministicFakeModel(8))
    monkeypatch.setattr(fr_models, "_create_mtcnn_detector", lambda dev: _FakeMTCNN())

    cache_file = tmp_path / "emb.npz"
    fr_models.embed_folder(str(data_root), "irse50", cache=str(cache_file))

    with pytest.raises(ValueError, match="model mismatch"):
        fr_models.embed_folder(str(data_root), "ir152", cache=str(cache_file))


def test_embed_folder_cache_fingerprint_rejects_different_images_and_legacy_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(fr_models, "load_fr_model", lambda m, **kw: _DeterministicFakeModel(8))
    monkeypatch.setattr(fr_models, "_create_mtcnn_detector", lambda dev: _FakeMTCNN())

    # 1. Two different folders with identical (id, stem) layout but different image bytes
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    _make_rgb_image(dir_a / "p1" / "001.jpg", (220, 40, 40))
    _make_rgb_image(dir_a / "p1" / "002.jpg", (40, 220, 40))
    _make_rgb_image(dir_b / "p1" / "001.jpg", (220, 40, 40))
    _make_rgb_image(dir_b / "p1" / "002.jpg", (40, 40, 220))

    cache_file = tmp_path / "shared.npz"
    res_a = fr_models.embed_folder(str(dir_a), "irse50", cache=str(cache_file))

    # Touching mtime without changing content must STILL hit cache (mtime is ignored)
    p = dir_a / "p1" / "001.jpg"
    os.utime(p, (p.stat().st_atime + 1234, p.stat().st_mtime + 1234))
    res_a_hit = fr_models.embed_folder(str(dir_a), "irse50", cache=str(cache_file))
    np.testing.assert_array_equal(res_a_hit["emb"], res_a["emb"])

    # Calling with dir_b sharing the same cache path MUST raise, not return dir_a's result
    with pytest.raises(ValueError, match="image content hash mismatch"):
        fr_models.embed_folder(str(dir_b), "irse50", cache=str(cache_file))

    # 2. Modifying one image inside dir_a MUST raise
    _make_rgb_image(dir_a / "p1" / "002.jpg", (123, 210, 77))
    with pytest.raises(ValueError, match="image content hash mismatch"):
        fr_models.embed_folder(str(dir_a), "irse50", cache=str(cache_file))

    # 3. Changing (id, stem) list MUST raise
    dir_c = tmp_path / "dir_c"
    _make_rgb_image(dir_c / "p1" / "001.jpg", (220, 40, 40))
    with pytest.raises(ValueError, match=r"\(id, stem\) list mismatch"):
        fr_models.embed_folder(str(dir_c), "irse50", cache=str(cache_file))

    # 4. Legacy cache missing fingerprint fields MUST be rejected
    legacy_cache = tmp_path / "legacy.npz"
    np.savez(
        legacy_cache,
        emb=np.ones((1, 8), dtype=np.float32),
        ids=np.asarray(["p1"], dtype=str),
        stems=np.asarray(["001"], dtype=str),
        model=np.asarray("irse50", dtype=str),
    )
    with pytest.raises(ValueError, match="missing required fingerprint fields"):
        fr_models.embed_folder(str(dir_c), "irse50", cache=str(legacy_cache))

    # 5. Preprocessing version mismatch MUST raise
    cache_v = tmp_path / "preproc.npz"
    fr_models.embed_folder(str(dir_c), "irse50", cache=str(cache_v))
    monkeypatch.setattr(fr_models, "PREPROCESS_VERSION", "v999_changed")
    with pytest.raises(ValueError, match="preprocessing version mismatch"):
        fr_models.embed_folder(str(dir_c), "irse50", cache=str(cache_v))


def test_embed_folder_cache_weight_sha256_mismatch_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_root = tmp_path / "imgs"
    _make_rgb_image(data_root / "p1" / "001.jpg", (180, 150, 120))

    wdir = tmp_path / "weights"
    wdir.mkdir()
    wfile = wdir / fr_models.WEIGHT_SOURCES["irse50"]["filename"]
    wfile.write_bytes(b"weights-version-1")

    monkeypatch.setattr(fr_models, "load_fr_model", lambda m, **kw: _DeterministicFakeModel(8))
    monkeypatch.setattr(fr_models, "_create_mtcnn_detector", lambda dev: _FakeMTCNN())

    cache_file = tmp_path / "wcache.npz"
    fr_models.embed_folder(
        str(data_root), "irse50", cache=str(cache_file), weights_dir=str(wdir)
    )

    # Replace weight file content -> weight SHA-256 mismatch must raise
    wfile.write_bytes(b"weights-version-2")
    with pytest.raises(ValueError, match="weight SHA-256 mismatch"):
        fr_models.embed_folder(
            str(data_root), "irse50", cache=str(cache_file), weights_dir=str(wdir)
        )


def test_mtcnn_center_crop_fallback_counted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    data_root = tmp_path / "imgs"
    # Two images fail detection (red mean < 100), one succeeds (red mean >= 100)
    _make_rgb_image(data_root / "p1" / "001.jpg", (20, 40, 60), size=(150, 100))
    _make_rgb_image(data_root / "p1" / "002.jpg", (180, 140, 120), size=(150, 100))
    _make_rgb_image(data_root / "p2" / "001.jpg", (10, 10, 10), size=(100, 150))

    monkeypatch.setattr(fr_models, "load_fr_model", lambda m, **kw: _DeterministicFakeModel(8))
    monkeypatch.setattr(fr_models, "_create_mtcnn_detector", lambda dev: _FakeMTCNN(fail_on_red_below=100))

    res = fr_models.embed_folder(str(data_root), "irse50")
    assert res["fallback_count"] == 2
    assert res["emb"].shape == (3, 8)
    np.testing.assert_allclose(np.linalg.norm(res["emb"], axis=1), np.ones(3), atol=1e-6)
    captured = capsys.readouterr().out
    assert "2/3" in captured


def test_mtcnn_100_percent_fallback_warns_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    data_root = tmp_path / "all_fail"
    _make_rgb_image(data_root / "p1" / "001.jpg", (10, 20, 30))
    _make_rgb_image(data_root / "p1" / "002.jpg", (15, 25, 35))

    monkeypatch.setattr(fr_models, "load_fr_model", lambda m, **kw: _DeterministicFakeModel(8))
    monkeypatch.setattr(fr_models, "_create_mtcnn_detector", lambda dev: _FakeMTCNN(fail_on_red_below=255))

    with pytest.warns(UserWarning, match="100%"):
        res = fr_models.embed_folder(str(data_root), "irse50")
    assert res["fallback_count"] == 2
    assert "100%" in capsys.readouterr().out


def test_mtcnn_real_exception_propagates_with_image_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    data_root = tmp_path / "err_imgs"
    bad_img = data_root / "p1" / "broken_sample.jpg"
    _make_rgb_image(bad_img, (150, 150, 150))

    class _CrashingDetector:
        def detect(self, img, landmarks=True):
            raise RuntimeError("synthetic CUDA OOM")

    monkeypatch.setattr(fr_models, "load_fr_model", lambda m, **kw: _DeterministicFakeModel(8))
    monkeypatch.setattr(fr_models, "_create_mtcnn_detector", lambda dev: _CrashingDetector())

    with pytest.raises(RuntimeError, match="broken_sample.jpg") as exc_info:
        fr_models.embed_folder(str(data_root), "irse50")
    assert "synthetic CUDA OOM" in str(exc_info.value)


def test_umeyama_5pt_similarity_known_transform_and_alignment():
    # Ground-truth forward transform mapping canonical 112x112 landmarks -> source image coordinates
    theta = np.deg2rad(25.0)
    scale_fwd = 1.6
    rot_fwd = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    t_fwd = np.array([45.0, 30.0], dtype=np.float64)

    ref_pts = fr_models._ARCFACE_REF_5PTS.astype(np.float64)
    src_pts = (scale_fwd * (ref_pts @ rot_fwd.T)) + t_fwd

    mat = fr_models._umeyama_similarity_2d(src_pts, ref_pts)
    assert mat is not None and mat.shape == (2, 3)

    # Expected inverse similarity transform: x_ref = (1/s) * R^T @ (x_src - t)
    expected_lin = (1.0 / scale_fwd) * rot_fwd.T
    expected_t = -(expected_lin @ t_fwd)
    np.testing.assert_allclose(mat[:, :2], expected_lin, atol=1e-5)
    np.testing.assert_allclose(mat[:, 2], expected_t, atol=1e-4)

    # Verify all 5 points map back to canonical ArcFace coordinates
    mapped = (src_pts @ mat[:, :2].T) + mat[:, 2]
    np.testing.assert_allclose(mapped, ref_pts, atol=1e-4)

    # Verify Umeyama uses least squares across all 5 noisy points with proper rotation (det=+1)
    noisy_src = src_pts + np.array(
        [[0.8, -0.5], [-0.4, 0.7], [0.3, 0.2], [-0.6, -0.4], [0.2, 0.5]],
        dtype=np.float64,
    )
    mat_noisy = fr_models._umeyama_similarity_2d(noisy_src, ref_pts)
    assert mat_noisy is not None
    lin = mat_noisy[:, :2].astype(np.float64)
    est_scale = np.sqrt(np.linalg.det(lin))
    est_rot = lin / est_scale
    np.testing.assert_allclose(est_rot.T @ est_rot, np.eye(2), atol=1e-6)
    assert np.isclose(np.linalg.det(est_rot), 1.0, atol=1e-6)

    # End-to-end align_face_mtcnn test: place 5 distinct bright dots at src_pts on a canvas
    # and check they warp onto the canonical ref_pts positions in the 112x112 output.
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    for x_p, y_p in src_pts:
        cv2.circle(canvas, (int(round(x_p)), int(round(y_p))), radius=4, color=(255, 255, 255), thickness=-1)

    class _KnownLandmarkDetector:
        def detect(self, img, landmarks=True):
            boxes = np.array([[10.0, 10.0, 240.0, 240.0]], dtype=np.float32)
            probs = np.array([0.99], dtype=np.float32)
            pts = src_pts.astype(np.float32)[None, :, :]
            return boxes, probs, pts

    aligned_img, used_fallback = fr_models.align_face_mtcnn(
        Image.fromarray(canvas, mode="RGB"), "irse50", _KnownLandmarkDetector()
    )
    assert not used_fallback
    assert aligned_img.size == (112, 112)
    aligned_arr = np.asarray(aligned_img)
    for x_r, y_r in ref_pts:
        assert aligned_arr[int(round(y_r)), int(round(x_r)), 0] > 200


def test_embed_folder_validation_errors(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown FR model"):
        fr_models.embed_folder(str(tmp_path), "unknown_model")

    with pytest.raises(FileNotFoundError):
        fr_models.embed_folder(str(tmp_path / "missing"), "irse50")

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError, match="No images found"):
        fr_models.embed_folder(str(empty_dir), "irse50")

    # Duplicate (id, stem) with different extensions must fail loudly
    dup_dir = tmp_path / "dup"
    _make_rgb_image(dup_dir / "p1" / "same.jpg", (100, 100, 100))
    _make_rgb_image(dup_dir / "p1" / "same.png", (100, 100, 100))
    with pytest.raises(ValueError, match="Duplicate"):
        fr_models.embed_folder(str(dup_dir), "irse50")


# ── Model architectures & weights_only=True loading ───────────────────────────

def test_mobilefacenet_and_backbone_forward_cpu(tmp_path: Path):
    # 1. MobileFaceNet: save state_dict -> load via load_fr_model(..., weights_only=True)
    mfn = fr_models.MobileFaceNet(embedding_size=512).eval()
    ckpt_path = tmp_path / "mobile_face.pth"
    torch.save(mfn.state_dict(), ckpt_path)

    loaded_mfn = fr_models.load_fr_model("mobileface", weight_path=str(ckpt_path), device="cpu")
    assert not loaded_mfn.training
    assert all(not p.requires_grad for p in loaded_mfn.parameters())

    x = torch.randn(2, 3, 112, 112)
    with torch.no_grad():
        y_orig = mfn(x)
        y_loaded = loaded_mfn(x)
    assert y_loaded.shape == (2, 512)
    assert torch.allclose(y_orig, y_loaded, atol=1e-6)
    assert torch.allclose(torch.norm(y_loaded, p=2, dim=1), torch.ones(2), atol=1e-5)

    # 2. Backbone from Source/lib/id_loss.py works even without `clip` installed
    Backbone = fr_models._import_backbone_cls()
    ir50 = Backbone(input_size=112, num_layers=50, mode="ir_se", drop_ratio=0.6).eval()
    ir152 = Backbone(input_size=112, num_layers=152, mode="ir", drop_ratio=0.4).eval()
    with torch.no_grad():
        out50 = ir50(x)
        out152 = ir152(x[:1])
    assert out50.shape == (2, 512)
    assert out152.shape == (1, 512)
    assert torch.allclose(torch.norm(out50, p=2, dim=1), torch.ones(2), atol=1e-5)
    assert torch.allclose(torch.norm(out152, p=2, dim=1), torch.ones(1), atol=1e-5)


def test_load_fr_model_uses_weights_only_and_handles_facenet_and_module_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    load_kwargs_seen: list[dict] = []
    real_torch_load = torch.load

    def _spy_load(*args, **kwargs):
        load_kwargs_seen.append(dict(kwargs))
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _spy_load)

    # Realistic fake facenet_pytorch.InceptionResnetV1:
    # Only defines `self.logits` when `classify and num_classes is not None`
    # (when `pretrained is None`).
    class _FakeInceptionResnetV1(nn.Module):
        def __init__(self, pretrained=None, classify=False, num_classes=None):
            super().__init__()
            assert pretrained is None
            self.fc = nn.Linear(4, 8)
            if classify and num_classes is not None:
                self.logits = nn.Linear(8, num_classes)

        def forward(self, x):
            return self.fc(x)

    fake_pkg = types.ModuleType("facenet_pytorch")
    fake_pkg.InceptionResnetV1 = _FakeInceptionResnetV1  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "facenet_pytorch", fake_pkg)

    # Checkpoint trained with classification head (contains logits.weight & logits.bias)
    ref_with_logits = _FakeInceptionResnetV1(pretrained=None, classify=True, num_classes=8631)
    assert hasattr(ref_with_logits, "logits")
    # Wrap with "module." prefix to also test DataParallel stripping
    prefixed_sd = {f"module.{k}": v for k, v in ref_with_logits.state_dict().items()}
    ckpt = tmp_path / "facenet.pt"
    torch.save({"state_dict": prefixed_sd}, ckpt)

    loaded = fr_models.load_fr_model("facenet", weight_path=str(ckpt), device="cpu")
    assert load_kwargs_seen and load_kwargs_seen[-1].get("weights_only") is True
    assert not loaded.training
    assert all(not p.requires_grad for p in loaded.parameters())
    assert not hasattr(loaded, "logits")
    assert torch.equal(loaded.fc.weight, ref_with_logits.fc.weight)

    # Any unexpected key other than logits.weight / logits.bias must still fail strict=True
    bad_sd = dict(prefixed_sd)
    bad_sd["unexpected.weight"] = torch.zeros(2, 2)
    bad_ckpt = tmp_path / "facenet_bad.pt"
    torch.save(bad_sd, bad_ckpt)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        fr_models.load_fr_model("facenet", weight_path=str(bad_ckpt), device="cpu")


# ── download_fr_weights (mocked network, no real downloads) ───────────────────

def test_download_fr_weights_mocked_and_sha_verified(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    payloads = {
        "irse50": b"fake-irse50-bytes",
        "facenet": b"fake-facenet-bytes",
        "ir152": b"fake-ir152-bytes",
        "mobileface": b"fake-mobileface-bytes",
    }
    shas = {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()}

    # Override expected SHA-256 on a copy of WEIGHT_SOURCES for offline verification
    patched_sources = {k: dict(v) for k, v in fr_models.WEIGHT_SOURCES.items()}
    patched_sources["irse50"]["sha256"] = shas["irse50"]
    patched_sources["facenet"]["sha256"] = shas["facenet"]
    monkeypatch.setattr(fr_models, "WEIGHT_SOURCES", patched_sources)

    def _fake_urlretrieve(url: str, filename: str):
        if "ir_se50" in url:
            Path(filename).write_bytes(payloads["irse50"])
        elif "vggface2" in url:
            Path(filename).write_bytes(payloads["facenet"])
        else:
            raise AssertionError(f"Unexpected URL: {url}")
        return filename, None

    monkeypatch.setattr(fr_models.urllib.request, "urlretrieve", _fake_urlretrieve)

    # Mock gdown creating a valid zip with assets/models/{ir152.pth,mobile_face.pth}
    fake_gdown = types.ModuleType("gdown")

    def _fake_gdown_download(id: str, output: str, quiet: bool = False):
        with zipfile.ZipFile(output, "w") as zf:
            zf.writestr("assets/models/ir152.pth", payloads["ir152"])
            zf.writestr("assets/models/mobile_face.pth", payloads["mobileface"])
            zf.writestr("__MACOSX/assets/models/ir152.pth", b"macos-junk")
        return output

    fake_gdown.download = _fake_gdown_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gdown", fake_gdown)

    weights_dir = tmp_path / "fr_weights"
    info = fr_models.download_fr_weights(weights_dir=str(weights_dir))

    assert tuple(info.keys()) == fr_models.FR_NAMES
    for name in fr_models.FR_NAMES:
        assert Path(info[name]["path"]).is_file()
        assert info[name]["sha256"] == shas[name]
        assert info[name]["url"]
        assert info[name]["license"]

    # Second call should reuse local files without calling network again
    def _no_network(*args, **kwargs):
        raise AssertionError("Network should not be called when weights already exist")

    monkeypatch.setattr(fr_models.urllib.request, "urlretrieve", _no_network)
    fake_gdown.download = _no_network  # type: ignore[attr-defined]

    info2 = fr_models.download_fr_weights(weights_dir=str(weights_dir))
    for name in fr_models.FR_NAMES:
        assert info2[name]["path"] == info[name]["path"]
        assert info2[name]["sha256"] == shas[name]


def test_download_fr_weights_sha_mismatch_raises_and_cleans_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def _bad_urlretrieve(url: str, filename: str):
        Path(filename).write_bytes(b"corrupted-payload")
        return filename, None

    monkeypatch.setattr(fr_models.urllib.request, "urlretrieve", _bad_urlretrieve)

    weights_dir = tmp_path / "bad_weights"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        fr_models.download_fr_weights(weights_dir=str(weights_dir))

    # Temporary file must be removed and destination file must not exist
    assert not any(weights_dir.glob("*.tmp"))
    assert not (weights_dir / fr_models.WEIGHT_SOURCES["irse50"]["filename"]).exists()
