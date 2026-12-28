"""Unit tests for ``Source/utils/fr_models.py`` (Task T4).

All tests run purely on CPU without GPU, network access, real datasets, or
pretrained weight files. Heavy optional libraries (``clip``, ``facenet_pytorch``,
``gdown``) are mocked or omitted.
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
import sys
import types
import zipfile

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

    with pytest.raises(ValueError, match="irse50"):
        fr_models.embed_folder(str(data_root), "ir152", cache=str(cache_file))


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

    # Fake facenet_pytorch.InceptionResnetV1 so test needs no external package
    class _FakeInceptionResnetV1(nn.Module):
        def __init__(self, pretrained=None, classify=False, num_classes=None):
            super().__init__()
            assert pretrained is None
            assert classify is False
            self.fc = nn.Linear(4, 8)
            if num_classes is not None:
                self.logits = nn.Linear(8, num_classes)

        def forward(self, x):
            return self.fc(x)

    fake_pkg = types.ModuleType("facenet_pytorch")
    fake_pkg.InceptionResnetV1 = _FakeInceptionResnetV1  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "facenet_pytorch", fake_pkg)

    ref = _FakeInceptionResnetV1(pretrained=None, classify=False, num_classes=8631)
    # Wrap with "module." prefix to test DataParallel stripping
    prefixed_sd = {f"module.{k}": v for k, v in ref.state_dict().items()}
    ckpt = tmp_path / "facenet.pt"
    torch.save({"state_dict": prefixed_sd}, ckpt)

    loaded = fr_models.load_fr_model("facenet", weight_path=str(ckpt), device="cpu")
    assert load_kwargs_seen and load_kwargs_seen[-1].get("weights_only") is True
    assert not loaded.training
    assert all(not p.requires_grad for p in loaded.parameters())
    assert hasattr(loaded, "logits") and loaded.logits.out_features == 8631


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
