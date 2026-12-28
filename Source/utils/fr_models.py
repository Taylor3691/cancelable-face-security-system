"""Face recognition (FR) evaluation models and folder embedding utilities.

Implements the four black-box / surrogate FR models evaluated in
FaceAnonyMixer (arXiv:2508.05636v1, Sec. 4 "Face Recognition Models"):

- ``irse50``: IR-SE50 ArcFace backbone (112x112, RGB in [-1, 1], 512-d).
  **Note:** Uses the same ``TreB1eN/InsightFace_Pytorch`` ``model_ir_se50.pth``
  checkpoint as ``IDLoss`` (``L_anon``) in ``Source/lib/id_loss.py``; only
  preprocessing differs (MTCNN alignment here vs. fixed crop in ``IDLoss``).
- ``ir152``: IR-152 ArcFace backbone (112x112, RGB in [-1, 1], 512-d) from
  ``ZhaoJ9014/face.evoLVe`` / ``Backbone`` in ``Source/lib/id_loss.py``.
- ``facenet``: InceptionResnetV1 pretrained on VGGFace2 (160x160, RGB
  standardized via ``(x * 255 - 127.5) / 128.0``, 512-d) from
  ``timesler/facenet-pytorch``.
- ``mobileface``: MobileFaceNet (112x112, RGB in [-1, 1], 512-d) from
  ``TreB1eN/InsightFace_Pytorch``.

All images (original and protected) are aligned identically using MTCNN
(Zhang et al., 2016) with automatic center-crop fallback when no face is
detected; fallback counts are tracked and reported.

Heavy dependencies (``facenet_pytorch``, ``gdown``) and ``lib`` modules are
imported lazily inside functions so this module can be imported and tested on
CPU without GPU, network access, or optional packages.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable
import urllib.request
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms


# ── Public constants ──────────────────────────────────────────────────────────

FR_NAMES: tuple[str, ...] = ("irse50", "ir152", "facenet", "mobileface")

DEFAULT_WEIGHTS_DIR = os.path.join("models", "pretrained", "fr")

_IMAGE_EXTS = (".jpg", ".jpeg", ".png")
_BILINEAR = getattr(Image, "Resampling", Image).BILINEAR

# Canonical 5-point ArcFace / InsightFace reference landmarks for 112x112 crops
# (left eye, right eye, nose tip, left mouth corner, right mouth corner).
_ARCFACE_REF_5PTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Per-model preprocessing and architectural specification.
# Every model takes RGB images converted to float32 in [0, 1] then normalized
# channel-wise as (x - mean) / std.
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "irse50": {
        "input_size": (112, 112),
        "color_order": "RGB",
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "embedding_dim": 512,
        "alignment": "mtcnn_5pt_similarity",
        "architecture": "Backbone(input_size=112, num_layers=50, mode='ir_se', drop_ratio=0.6)",
        "reuses_arcface_loss_weights": True,
    },
    "ir152": {
        "input_size": (112, 112),
        "color_order": "RGB",
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "embedding_dim": 512,
        "alignment": "mtcnn_5pt_similarity",
        "architecture": "Backbone(input_size=112, num_layers=152, mode='ir', drop_ratio=0.4)",
        "reuses_arcface_loss_weights": False,
    },
    "facenet": {
        "input_size": (160, 160),
        "color_order": "RGB",
        # Equivalent to facenet_pytorch.fixed_image_standardization: (x*255 - 127.5) / 128.0
        "mean": (127.5 / 255.0, 127.5 / 255.0, 127.5 / 255.0),
        "std": (128.0 / 255.0, 128.0 / 255.0, 128.0 / 255.0),
        "embedding_dim": 512,
        "alignment": "mtcnn_bbox_crop",
        "architecture": "facenet_pytorch.InceptionResnetV1(pretrained=None, classify=False, num_classes=8631)",
        "reuses_arcface_loss_weights": False,
    },
    "mobileface": {
        "input_size": (112, 112),
        "color_order": "RGB",
        "mean": (0.5, 0.5, 0.5),
        "std": (0.5, 0.5, 0.5),
        "embedding_dim": 512,
        "alignment": "mtcnn_5pt_similarity",
        "architecture": "MobileFaceNet(embedding_size=512)",
        "reuses_arcface_loss_weights": False,
    },
}

# Verified public weight sources (URLs confirmed reachable without downloading
# weights on local machines; SHA-256 recorded only where publicly verified).
# For ir152 and mobileface, no standalone direct Hugging Face / GitHub Release
# checkpoint matching the AMT-GAN / CLIP2Protect / face.evoLVe state_dict was
# found; both are distributed inside the verified Google Drive `assets.zip`
# bundles from DiffProtect (510 MB) and AMT-GAN (1.2 GB).
_BUNDLE_GDRIVE_MIRRORS: tuple[dict[str, str], ...] = (
    {
        "name": "joellliu/DiffProtect assets.zip (510 MB)",
        "file_id": "19_Y0jR789BGciogjjoGtWNEv-5QBiCB7",
        "url": "https://drive.google.com/file/d/19_Y0jR789BGciogjjoGtWNEv-5QBiCB7/view?usp=sharing",
    },
    {
        "name": "CGCL-codes/AMT-GAN assets.zip (1.2 GB)",
        "file_id": "1Vuek5-YTZlYGoeoqyM5DlvnaXMeii4O8",
        "url": "https://drive.google.com/file/d/1Vuek5-YTZlYGoeoqyM5DlvnaXMeii4O8/view?usp=sharing",
    },
)

WEIGHT_SOURCES: dict[str, dict[str, Any]] = {
    "irse50": {
        "filename": "irse50.pth",
        "source_type": "direct",
        "urls": (
            "https://huggingface.co/lithiumice/insightface/resolve/main/InsightFace_Pytorch+model_ir_se50.pth",
            "https://huggingface.co/matbee/model_ir_se50_pytorch/resolve/main/model_ir_se50.pth",
        ),
        "sha256": "a035c768259b98ab1ce0e646312f48b9e1e218197a0f80ac6765e88f8b6ddf28",
        "license": "MIT (TreB1eN/InsightFace_Pytorch; MS1M-ArcFace training data terms apply separately)",
        "reuses_arcface_loss_weights": True,
    },
    "ir152": {
        "filename": "ir152.pth",
        "source_type": "gdrive_zip",
        "archive_member": "ir152.pth",
        "urls": tuple(m["url"] for m in _BUNDLE_GDRIVE_MIRRORS),
        "sha256": None,  # Not published upstream; computed after download on Colab
        "license": "MIT (ZhaoJ9014/face.evoLVe & CGCL-codes/AMT-GAN; MS-Celeb-1M training data terms apply separately)",
        "reuses_arcface_loss_weights": False,
    },
    "facenet": {
        "filename": "20180402-114759-vggface2.pt",
        "source_type": "direct",
        "urls": (
            "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt",
            "https://huggingface.co/py-feat/facenet/resolve/main/facenet_20180402_114759_vggface2.pth",
        ),
        "sha256": "281cebca8662831adb987a874bdcb36e73f5b1c6dc5ee5878f305e985625d99b",
        "license": "MIT (timesler/facenet-pytorch port of David Sandberg checkpoint; VGGFace2 data terms apply separately)",
        "reuses_arcface_loss_weights": False,
    },
    "mobileface": {
        "filename": "mobile_face.pth",
        "source_type": "gdrive_zip",
        "archive_member": "mobile_face.pth",
        "urls": tuple(m["url"] for m in _BUNDLE_GDRIVE_MIRRORS),
        "sha256": None,  # Not published upstream; computed after download on Colab
        "license": "MIT (TreB1eN/InsightFace_Pytorch via DiffProtect/AMT-GAN bundle; MS1M data terms apply separately)",
        "reuses_arcface_loss_weights": False,
    },
}


# ── MobileFaceNet architecture (TreB1eN/InsightFace_Pytorch) ──────────────────

def _l2_norm_tensor(x: torch.Tensor, axis: int = 1) -> torch.Tensor:
    """L2-normalize a 2D tensor along ``axis`` with numerical guard."""
    norm = torch.norm(x, p=2, dim=axis, keepdim=True).clamp(min=1e-12)
    return torch.div(x, norm)


class _Flatten(nn.Module):
    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        return x.view(x.size(0), -1)


class _ConvBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel: tuple[int, int] = (1, 1),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_c, out_c, kernel_size=kernel, groups=groups,
            stride=stride, padding=padding, bias=False,
        )
        self.bn = nn.BatchNorm2d(out_c)
        self.prelu = nn.PReLU(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.prelu(self.bn(self.conv(x)))


class _LinearBlock(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        kernel: tuple[int, int] = (1, 1),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_c, out_c, kernel_size=kernel, groups=groups,
            stride=stride, padding=padding, bias=False,
        )
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class _DepthWise(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        residual: bool = False,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (2, 2),
        padding: tuple[int, int] = (1, 1),
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = _ConvBlock(in_c, out_c=groups, kernel=(1, 1), padding=(0, 0), stride=(1, 1))
        self.conv_dw = _ConvBlock(groups, groups, groups=groups, kernel=kernel, padding=padding, stride=stride)
        self.project = _LinearBlock(groups, out_c, kernel=(1, 1), padding=(0, 0), stride=(1, 1))
        self.residual = residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.project(self.conv_dw(self.conv(x)))
        return (x + out) if self.residual else out


class _Residual(nn.Module):
    def __init__(
        self,
        c: int,
        num_block: int,
        groups: int,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        self.model = nn.Sequential(
            *[
                _DepthWise(
                    c, c, residual=True, kernel=kernel,
                    padding=padding, stride=stride, groups=groups,
                )
                for _ in range(num_block)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MobileFaceNet(nn.Module):
    """MobileFaceNet backbone matching ``TreB1eN/InsightFace_Pytorch``.

    Follows Chen et al. (CCBR 2018, ref. [4] in FaceAnonyMixer) and matches
    the ``mobile_face.pth`` state_dict used in AMT-GAN / CLIP2Protect /
    DiffProtect.

    Args:
        embedding_size: Output embedding dimension (default ``512``).

    Inputs:
        x: Float tensor of shape ``(B, 3, 112, 112)`` normalized to ``[-1, 1]``.

    Returns:
        L2-normalized float tensor of shape ``(B, embedding_size)``.
    """

    def __init__(self, embedding_size: int = 512) -> None:
        super().__init__()
        self.conv1 = _ConvBlock(3, 64, kernel=(3, 3), stride=(2, 2), padding=(1, 1))
        self.conv2_dw = _ConvBlock(64, 64, kernel=(3, 3), stride=(1, 1), padding=(1, 1), groups=64)
        self.conv_23 = _DepthWise(64, 64, kernel=(3, 3), stride=(2, 2), padding=(1, 1), groups=128)
        self.conv_3 = _Residual(64, num_block=4, groups=128, kernel=(3, 3), stride=(1, 1), padding=(1, 1))
        self.conv_34 = _DepthWise(64, 128, kernel=(3, 3), stride=(2, 2), padding=(1, 1), groups=256)
        self.conv_4 = _Residual(128, num_block=6, groups=256, kernel=(3, 3), stride=(1, 1), padding=(1, 1))
        self.conv_45 = _DepthWise(128, 128, kernel=(3, 3), stride=(2, 2), padding=(1, 1), groups=512)
        self.conv_5 = _Residual(128, num_block=2, groups=256, kernel=(3, 3), stride=(1, 1), padding=(1, 1))
        self.conv_6_sep = _ConvBlock(128, 512, kernel=(1, 1), stride=(1, 1), padding=(0, 0))
        self.conv_6_dw = _LinearBlock(512, 512, groups=512, kernel=(7, 7), stride=(1, 1), padding=(0, 0))
        self.conv_6_flatten = _Flatten()
        self.linear = nn.Linear(512, embedding_size, bias=False)
        self.bn = nn.BatchNorm1d(embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2_dw(out)
        out = self.conv_23(out)
        out = self.conv_3(out)
        out = self.conv_34(out)
        out = self.conv_4(out)
        out = self.conv_45(out)
        out = self.conv_5(out)
        out = self.conv_6_sep(out)
        out = self.conv_6_dw(out)
        out = self.conv_6_flatten(out)
        out = self.linear(out)
        out = self.bn(out)
        return _l2_norm_tensor(out)


# ── Internal helpers ──────────────────────────────────────────────────────────

def _validate_model_name(model: str) -> None:
    if model not in FR_NAMES:
        raise ValueError(
            f"Unknown FR model {model!r}. Expected one of {FR_NAMES}."
        )


def _sha256_file(path: str) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_backbone_cls() -> type[nn.Module]:
    """Import ``Backbone`` from ``Source/lib/id_loss.py`` without requiring ``clip``.

    ``lib/__init__.py`` eagerly imports ``attr_loss.py`` which imports ``clip``.
    When ``clip`` is absent (e.g. CPU test environments), fall back to loading
    ``lib/id_loss.py`` directly by path.
    """
    try:
        from lib.id_loss import Backbone  # type: ignore[import-not-found]
        return Backbone
    except ModuleNotFoundError:
        id_loss_path = Path(__file__).resolve().parent.parent / "lib" / "id_loss.py"
        if not id_loss_path.is_file():
            raise
        spec = importlib.util.spec_from_file_location("_faceanon_id_loss", str(id_loss_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load Backbone from {id_loss_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Backbone


def _download_direct(urls: tuple[str, ...], dest_path: str, expected_sha256: str | None) -> tuple[str, str]:
    """Download a file from the first working mirror, verify SHA-256, and atomically move into place."""
    os.makedirs(os.path.dirname(dest_path) or ".", exist_ok=True)
    last_exc: Exception | None = None
    for url in urls:
        tmp_path = f"{dest_path}.tmp"
        try:
            urllib.request.urlretrieve(url, tmp_path)
            actual = _sha256_file(tmp_path)
            if expected_sha256 is not None and actual.lower() != expected_sha256.lower():
                os.remove(tmp_path)
                raise ValueError(
                    f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
                )
            os.replace(tmp_path, dest_path)
            return url, actual
        except Exception as exc:
            last_exc = exc
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    raise RuntimeError(
        f"Failed to download {os.path.basename(dest_path)} from mirrors {urls}: {last_exc}"
    ) from last_exc


def _download_gdrive_zip_members(
    needed_members: dict[str, str],
    weights_dir: str,
) -> tuple[str, dict[str, str]]:
    """Download DiffProtect/AMT-GAN ``assets.zip`` via ``gdown`` and extract requested ``.pth`` members.

    Args:
        needed_members: Mapping from archive member basename (e.g. ``'ir152.pth'``)
            to destination file path.
        weights_dir: Directory used for temporary download storage.

    Returns:
        Tuple ``(source_url, {member_basename: sha256_hex})``.
    """
    try:
        import gdown  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Downloading ir152.pth / mobile_face.pth from Google Drive requires 'gdown'. "
            "Install it on Colab with `pip install gdown`, or manually place the weights in "
            f"'{weights_dir}'."
        ) from exc

    os.makedirs(weights_dir, exist_ok=True)
    last_exc: Exception | None = None
    for mirror in _BUNDLE_GDRIVE_MIRRORS:
        tmp_zip = os.path.join(weights_dir, ".tmp_fr_assets.zip")
        try:
            out = gdown.download(id=mirror["file_id"], output=tmp_zip, quiet=False)
            if not out or not os.path.isfile(tmp_zip):
                raise RuntimeError(f"gdown returned no file for {mirror['name']}")
            sha_by_member: dict[str, str] = {}
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                names = zf.namelist()
                for member_basename, dest_path in needed_members.items():
                    matches = [
                        n for n in names
                        if not n.endswith("/")
                        and "__MACOSX" not in Path(n).parts
                        and os.path.basename(n) == member_basename
                    ]
                    if not matches:
                        raise FileNotFoundError(
                            f"Archive from {mirror['name']} does not contain '{member_basename}'."
                        )
                    tmp_out = f"{dest_path}.tmp"
                    try:
                        with zf.open(matches[0], "r") as src, open(tmp_out, "wb") as dst:
                            shutil.copyfileobj(src, dst)
                        sha_by_member[member_basename] = _sha256_file(tmp_out)
                        os.replace(tmp_out, dest_path)
                    except Exception:
                        if os.path.exists(tmp_out):
                            os.remove(tmp_out)
                        raise
            return mirror["url"], sha_by_member
        except Exception as exc:
            last_exc = exc
        finally:
            if os.path.exists(tmp_zip):
                os.remove(tmp_zip)

    raise RuntimeError(
        "Failed to download ir152 / mobileface weights from Google Drive mirrors "
        f"({[m['url'] for m in _BUNDLE_GDRIVE_MIRRORS]}). Last error: {last_exc}. "
        f"You can manually download assets.zip and copy {list(needed_members.keys())} "
        f"into '{weights_dir}'."
    ) from last_exc


def _extract_state_dict(raw_ckpt: Any) -> dict[str, torch.Tensor]:
    """Normalize a checkpoint loaded with ``weights_only=True`` into a plain ``state_dict``."""
    if not isinstance(raw_ckpt, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(raw_ckpt).__name__}.")
    state = raw_ckpt.get("state_dict", raw_ckpt)
    if not isinstance(state, dict):
        raise TypeError(f"Expected 'state_dict' to be dict, got {type(state).__name__}.")
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        new_k = k[len("module."):] if k.startswith("module.") else k
        cleaned[new_k] = v
    return cleaned


def _resolve_weight_path(model: str, weights_dir: str) -> str:
    """Resolve expected local weight file path for ``model``."""
    _validate_model_name(model)
    candidate = os.path.join(weights_dir, WEIGHT_SOURCES[model]["filename"])
    if os.path.isfile(candidate):
        return candidate
    if model == "irse50" and os.path.normpath(weights_dir) == os.path.normpath(DEFAULT_WEIGHTS_DIR):
        for existing in (
            os.path.join("models", "pretrained", "arcface", "model_ir_se50.pth"),
            os.path.join("models", "pretrained", "e4e", "model_ir_se50.pth"),
        ):
            if os.path.isfile(existing):
                return existing
    raise FileNotFoundError(
        f"Weight file for FR model '{model}' not found at '{candidate}'. "
        "Run download_fr_weights() first."
    )


def load_fr_model(
    model: str,
    *,
    weights_dir: str = DEFAULT_WEIGHTS_DIR,
    weight_path: str | None = None,
    device: str | None = None,
) -> nn.Module:
    """Instantiate one of the 4 FR models and load weights via ``torch.load(..., weights_only=True)``.

    Args:
        model: One of ``FR_NAMES`` (``'irse50'``, ``'ir152'``, ``'facenet'``, ``'mobileface'``).
        weights_dir: Directory containing downloaded FR weights.
        weight_path: Optional explicit checkpoint path overriding ``weights_dir``.
        device: Target PyTorch device (defaults to ``'cuda'`` if available else ``'cpu'``).

    Returns:
        Model in ``eval()`` mode on ``device`` with gradients disabled.

    Ref:
        FaceAnonyMixer (arXiv:2508.05636v1), Sec. 4 "Face Recognition Models".
    """
    _validate_model_name(model)
    ckpt_path = weight_path or _resolve_weight_path(model, weights_dir)
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = _extract_state_dict(raw)

    if model == "irse50":
        Backbone = _import_backbone_cls()
        net: nn.Module = Backbone(input_size=112, num_layers=50, mode="ir_se", drop_ratio=0.6)
        net.load_state_dict(state_dict, strict=True)
    elif model == "ir152":
        Backbone = _import_backbone_cls()
        net = Backbone(input_size=112, num_layers=152, mode="ir", drop_ratio=0.4)
        net.load_state_dict(state_dict, strict=True)
    elif model == "mobileface":
        net = MobileFaceNet(embedding_size=512)
        net.load_state_dict(state_dict, strict=True)
    else:  # facenet
        try:
            from facenet_pytorch import InceptionResnetV1  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Loading 'facenet' requires 'facenet-pytorch'. "
                "Install it on Colab with `pip install facenet-pytorch --no-deps`."
            ) from exc
        if "logits.weight" in state_dict:
            num_classes = int(state_dict["logits.weight"].shape[0])
            net = InceptionResnetV1(pretrained=None, classify=False, num_classes=num_classes)
        else:
            net = InceptionResnetV1(pretrained=None, classify=False, num_classes=None)
        net.load_state_dict(state_dict, strict=True)

    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net.to(target_device)


def _center_crop_resize(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Square center-crop an RGB PIL image and resize to ``(width, height)``."""
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    cropped = img.crop((left, top, left + side, top + side))
    return cropped.resize((size[1], size[0]), _BILINEAR)


def _create_mtcnn_detector(device: str) -> Any:
    """Lazily create a ``facenet_pytorch.MTCNN`` detector for face alignment."""
    try:
        from facenet_pytorch import MTCNN  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "MTCNN alignment requires 'facenet-pytorch'. "
            "Install it on Colab with `pip install facenet-pytorch --no-deps`."
        ) from exc
    return MTCNN(keep_all=False, select_largest=True, device=device)


def align_face_mtcnn(
    img: Image.Image,
    model: str,
    detector: Any,
) -> tuple[Image.Image, bool]:
    """Align and crop a face image using MTCNN, with center-crop fallback.

    Applies identical alignment logic to both original and protected images
    (FaceAnonyMixer, Sec. 4 "Face Recognition Models", MTCNN [44]):
    - For 112x112 InsightFace/face.evoLVe models (``irse50``, ``ir152``,
      ``mobileface``): 5-point similarity transform to canonical ArcFace
      landmarks (falling back to MTCNN bounding-box crop if landmarks are
      degenerate).
    - For 160x160 ``facenet``: tight MTCNN bounding-box crop resized to
      160x160 (matching ``facenet-pytorch`` VGGFace2 preprocessing).
    - When MTCNN detects no face (or fails): square center-crop resized to
      the model's input size, returning ``used_fallback=True``.

    Args:
        img: Input RGB ``PIL.Image.Image``.
        model: One of ``FR_NAMES``.
        detector: Object exposing ``detect(img, landmarks=True)`` returning
            ``(boxes, probs, landmarks)`` as in ``facenet_pytorch.MTCNN``.

    Returns:
        Tuple ``(aligned_pil_image, used_fallback)``.
    """
    _validate_model_name(model)
    spec = MODEL_SPECS[model]
    h_out, w_out = spec["input_size"]
    rgb_img = img.convert("RGB")

    boxes = landmarks = None
    try:
        boxes, _probs, landmarks = detector.detect(rgb_img, landmarks=True)
    except Exception:
        boxes = landmarks = None

    if boxes is None or len(boxes) == 0 or boxes[0] is None:
        return _center_crop_resize(rgb_img, (h_out, w_out)), True

    boxes_arr = np.asarray(boxes, dtype=np.float32)
    areas = np.maximum(0.0, boxes_arr[:, 2] - boxes_arr[:, 0]) * np.maximum(
        0.0, boxes_arr[:, 3] - boxes_arr[:, 1]
    )
    best_idx = int(np.argmax(areas))
    box = boxes_arr[best_idx]

    if spec["alignment"] == "mtcnn_5pt_similarity" and landmarks is not None:
        lm_arr = np.asarray(landmarks, dtype=np.float32)
        if lm_arr.ndim == 3 and best_idx < lm_arr.shape[0] and lm_arr[best_idx].shape == (5, 2):
            src_pts = lm_arr[best_idx]
            if np.all(np.isfinite(src_pts)):
                dst_pts = _ARCFACE_REF_5PTS.copy()
                if (h_out, w_out) != (112, 112):
                    dst_pts[:, 0] *= w_out / 112.0
                    dst_pts[:, 1] *= h_out / 112.0
                mat, _ = cv2.estimateAffinePartial2D(
                    src_pts, dst_pts, method=cv2.LMEDS
                )
                if mat is not None and np.all(np.isfinite(mat)):
                    warped = cv2.warpAffine(
                        np.asarray(rgb_img),
                        mat,
                        (w_out, h_out),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                    return Image.fromarray(warped, mode="RGB"), False

    # Bounding-box crop (canonical for FaceNet, or fallback when 5pt warp is degenerate).
    img_w, img_h = rgb_img.size
    x1 = max(0, min(img_w - 1, int(np.floor(box[0]))))
    y1 = max(0, min(img_h - 1, int(np.floor(box[1]))))
    x2 = max(x1 + 1, min(img_w, int(np.ceil(box[2]))))
    y2 = max(y1 + 1, min(img_h, int(np.ceil(box[3]))))
    if x2 <= x1 or y2 <= y1:
        return _center_crop_resize(rgb_img, (h_out, w_out)), True
    cropped = rgb_img.crop((x1, y1, x2, y2)).resize((w_out, h_out), _BILINEAR)
    return cropped, False


def preprocess_face(aligned_img: Image.Image, model: str) -> torch.Tensor:
    """Convert an aligned RGB face image into a normalized ``(3, H, W)`` float32 tensor.

    Applies the exact input size and per-channel normalization in ``MODEL_SPECS[model]``:
    - ``irse50``, ``ir152``, ``mobileface``: 112x112, ``(x - 0.5) / 0.5`` (range ``[-1, 1]``).
    - ``facenet``: 160x160, ``(x * 255 - 127.5) / 128.0`` (``fixed_image_standardization``).

    Args:
        aligned_img: RGB ``PIL.Image.Image`` (resized if needed).
        model: One of ``FR_NAMES``.

    Returns:
        Normalized float32 tensor of shape ``(3, H, W)``.
    """
    _validate_model_name(model)
    spec = MODEL_SPECS[model]
    h_out, w_out = spec["input_size"]
    rgb_img = aligned_img.convert("RGB")
    if rgb_img.size != (w_out, h_out):
        rgb_img = rgb_img.resize((w_out, h_out), _BILINEAR)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=spec["mean"], std=spec["std"]),
    ])
    return tf(rgb_img)


def _scan_identity_folder(root: str) -> list[tuple[str, str, str]]:
    """Scan ``<root>/<id>/*.{jpg,jpeg,png}`` in deterministic sorted order.

    Returns:
        List of ``(identity_id, stem, full_path)`` sorted by ``(identity_id, filename)``.
    """
    if not os.path.exists(root):
        raise FileNotFoundError(f"Image root directory does not exist: {root!r}")
    if not os.path.isdir(root):
        raise NotADirectoryError(f"Image root is not a directory: {root!r}")

    entries: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for id_name in sorted(os.listdir(root)):
        id_dir = os.path.join(root, id_name)
        if not os.path.isdir(id_dir):
            continue
        for fname in sorted(os.listdir(id_dir)):
            fpath = os.path.join(id_dir, fname)
            if not os.path.isfile(fpath):
                continue
            if not fname.lower().endswith(_IMAGE_EXTS):
                continue
            stem = Path(fname).stem
            pair = (id_name, stem)
            if pair in seen_pairs:
                raise ValueError(
                    f"Duplicate (id, stem) pair {pair!r} found under {id_dir!r}."
                )
            seen_pairs.add(pair)
            entries.append((id_name, stem, fpath))

    if not entries:
        raise ValueError(
            f"No images found under {root!r} matching '<root>/<id>/*.jpg'."
        )
    return entries


def _l2_normalize_np(emb: np.ndarray) -> np.ndarray:
    """L2-normalize rows of an ``(N, D)`` array as ``float32``: ``e_hat = e / ||e||_2``."""
    emb_f32 = np.asarray(emb, dtype=np.float32)
    if emb_f32.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array (N, D), got shape {emb_f32.shape}.")
    norms = np.linalg.norm(emb_f32, axis=1, keepdims=True)
    norms = np.maximum(norms, np.float32(1e-12))
    return (emb_f32 / norms).astype(np.float32)


def _save_embedding_cache(
    cache_path: str,
    emb: np.ndarray,
    ids: list[str],
    stems: list[str],
    model: str,
    fallback_count: int,
) -> None:
    """Atomically persist an ``EmbeddingSet`` to a ``.npz`` archive without pickling."""
    parent = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".emb_cache_", suffix=".npz", dir=parent)
    os.close(fd)
    try:
        with open(tmp_path, "wb") as f:
            np.savez(
                f,
                emb=np.asarray(emb, dtype=np.float32),
                ids=np.asarray(ids, dtype=str),
                stems=np.asarray(stems, dtype=str),
                model=np.asarray(model, dtype=str),
                fallback_count=np.asarray(int(fallback_count), dtype=np.int64),
            )
        os.replace(tmp_path, cache_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _load_embedding_cache(cache_path: str, expected_model: str) -> dict[str, Any]:
    """Load and validate an ``EmbeddingSet`` saved by ``_save_embedding_cache``."""
    with np.load(cache_path, allow_pickle=False) as data:
        if "model" in data:
            cached_model = str(data["model"].item())
            if cached_model != expected_model:
                raise ValueError(
                    f"Cache {cache_path!r} was generated for model {cached_model!r}, "
                    f"not {expected_model!r}."
                )
        emb = np.asarray(data["emb"], dtype=np.float32)
        ids = [str(x) for x in data["ids"].tolist()]
        stems = [str(x) for x in data["stems"].tolist()]
        fallback_count = int(data["fallback_count"].item()) if "fallback_count" in data else 0

    if emb.ndim != 2 or emb.shape[0] != len(ids) or len(ids) != len(stems):
        raise ValueError(f"Corrupted embedding cache {cache_path!r}: mismatched lengths.")
    return {
        "emb": emb,
        "ids": ids,
        "stems": stems,
        "fallback_count": fallback_count,
    }


# ── Public API (docs/orca_spec.md §4.2) ───────────────────────────────────────

def download_fr_weights(weights_dir: str = DEFAULT_WEIGHTS_DIR) -> dict:
    """Download pretrained weights for all 4 FR models and verify/compute SHA-256.

    Intended to run on Colab (not on local low-VRAM machines). Downloads:
    - ``irse50``: direct HTTPS from Hugging Face (or reuses existing
      ``models/pretrained/arcface/model_ir_se50.pth`` from ``download_pretrained.py``),
      verified against known SHA-256.
    - ``facenet``: direct HTTPS from official ``timesler/facenet-pytorch``
      GitHub Release v2.2.9 (mirror: ``py-feat/facenet``), verified against
      known SHA-256.
    - ``ir152`` and ``mobileface``: extracted from verified Google Drive
      ``assets.zip`` bundle (``joellliu/DiffProtect``, fallback
      ``CGCL-codes/AMT-GAN``) via ``gdown``; SHA-256 is computed after download.

    Args:
        weights_dir: Target directory for FR checkpoints
            (default: ``'models/pretrained/fr'``).

    Returns:
        Dict mapping each model name in ``FR_NAMES`` to a metadata dict with
        keys ``path`` (str), ``sha256`` (str), ``url`` (str), ``license`` (str),
        and ``reuses_arcface_loss_weights`` (bool).

    Ref:
        ``docs/orca_spec.md`` §4.2 and §5 (T4); FaceAnonyMixer Sec. 4.
    """
    os.makedirs(weights_dir, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}

    # 1. Direct-download models (irse50, facenet)
    for name in ("irse50", "facenet"):
        meta = WEIGHT_SOURCES[name]
        dest_path = os.path.join(weights_dir, meta["filename"])
        expected_sha = meta["sha256"]

        # Reuse existing ArcFace IR-SE50 weights downloaded by download_pretrained.py
        if (
            name == "irse50"
            and not os.path.isfile(dest_path)
            and os.path.normpath(weights_dir) == os.path.normpath(DEFAULT_WEIGHTS_DIR)
        ):
            for existing in (
                os.path.join("models", "pretrained", "arcface", "model_ir_se50.pth"),
                os.path.join("models", "pretrained", "e4e", "model_ir_se50.pth"),
            ):
                if os.path.isfile(existing):
                    actual_sha = _sha256_file(existing)
                    results[name] = {
                        "path": existing,
                        "sha256": actual_sha,
                        "url": "reused from download_pretrained.py (lib.config.ARCFACE / E4E)",
                        "license": meta["license"],
                        "reuses_arcface_loss_weights": True,
                    }
                    break
            if name in results:
                continue

        if os.path.isfile(dest_path):
            actual_sha = _sha256_file(dest_path)
            if expected_sha is not None and actual_sha.lower() != expected_sha.lower():
                raise ValueError(
                    f"Existing weight file {dest_path!r} failed SHA-256 check: "
                    f"expected {expected_sha}, got {actual_sha}."
                )
            used_url = meta["urls"][0]
        else:
            used_url, actual_sha = _download_direct(meta["urls"], dest_path, expected_sha)

        results[name] = {
            "path": dest_path,
            "sha256": actual_sha,
            "url": used_url,
            "license": meta["license"],
            "reuses_arcface_loss_weights": bool(meta["reuses_arcface_loss_weights"]),
        }

    # 2. Bundle-download models (ir152, mobileface)
    needed_members: dict[str, str] = {}
    member_to_name: dict[str, str] = {}
    for name in ("ir152", "mobileface"):
        meta = WEIGHT_SOURCES[name]
        dest_path = os.path.join(weights_dir, meta["filename"])
        if os.path.isfile(dest_path):
            results[name] = {
                "path": dest_path,
                "sha256": _sha256_file(dest_path),
                "url": meta["urls"][0],
                "license": meta["license"],
                "reuses_arcface_loss_weights": False,
            }
        else:
            needed_members[meta["archive_member"]] = dest_path
            member_to_name[meta["archive_member"]] = name

    if needed_members:
        bundle_url, sha_by_member = _download_gdrive_zip_members(needed_members, weights_dir)
        for member_basename, sha in sha_by_member.items():
            name = member_to_name[member_basename]
            meta = WEIGHT_SOURCES[name]
            results[name] = {
                "path": needed_members[member_basename],
                "sha256": sha,
                "url": bundle_url,
                "license": meta["license"],
                "reuses_arcface_loss_weights": False,
            }

    return {name: results[name] for name in FR_NAMES}


def embed_folder(
    root: str,
    model: str,
    cache: str | None = None,
    *,
    batch_size: int = 32,
    device: str | None = None,
    weights_dir: str = DEFAULT_WEIGHTS_DIR,
    model_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    detector: Any | None = None,
) -> dict:
    """Extract L2-normalized FR embeddings for all images in ``<root>/<id>/*.jpg``.

    Applies MTCNN alignment (with center-crop fallback counted in
    ``fallback_count``), model-specific normalization (see ``MODEL_SPECS``),
    batched forward inference, and row-wise L2 normalization
    (``e_hat = e / ||e||_2``). If ``cache`` is provided and exists, loads and
    returns the cached ``.npz`` ``EmbeddingSet`` directly.

    Args:
        root: Directory containing one subfolder per identity (``<root>/<id>/*.jpg``).
            For aligned original datasets pass ``<dataset_root>/train``; for
            protected datasets pass ``experiments/<hash>/data``.
        model: FR model key in ``FR_NAMES`` (``'irse50'``, ``'ir152'``,
            ``'facenet'``, ``'mobileface'``).
        cache: Optional path to a ``.npz`` cache file. Loaded if already
            present; otherwise written atomically after extraction.
        batch_size: Inference batch size (default ``32``).
        device: PyTorch device string (defaults to ``'cuda'`` if available else ``'cpu'``).
        weights_dir: Directory containing downloaded FR checkpoints.
        model_fn: Optional pre-loaded callable/module ``(B, 3, H, W) -> (B, D)``
            (primarily for testing or reusing a loaded model across folders).
        detector: Optional MTCNN-compatible detector exposing
            ``detect(img, landmarks=True)``.

    Returns:
        ``EmbeddingSet`` dict with keys:
        - ``emb``: ``np.ndarray`` of shape ``(N, D)``, dtype ``float32``, L2-normalized.
        - ``ids``: ``list[str]`` of length ``N`` (identity folder names, sorted).
        - ``stems``: ``list[str]`` of length ``N`` (filename stems without extension).
        - ``fallback_count``: ``int`` count of images where MTCNN detected no face
          and center-crop fallback was used.

    Ref:
        ``docs/orca_spec.md`` §4.1–4.2 and §5 (T4); FaceAnonyMixer Sec. 4.
    """
    _validate_model_name(model)
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")

    if cache is not None and os.path.isfile(cache):
        return _load_embedding_cache(cache, expected_model=model)

    entries = _scan_identity_folder(root)
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    fr_model = model_fn if model_fn is not None else load_fr_model(
        model, weights_dir=weights_dir, device=target_device
    )
    mtcnn = detector if detector is not None else _create_mtcnn_detector(target_device)

    ids: list[str] = []
    stems: list[str] = []
    tensors: list[torch.Tensor] = []
    fallback_count = 0

    for id_name, stem, fpath in entries:
        with Image.open(fpath) as raw_img:
            aligned, used_fallback = align_face_mtcnn(raw_img, model=model, detector=mtcnn)
        if used_fallback:
            fallback_count += 1
        tensors.append(preprocess_face(aligned, model=model))
        ids.append(id_name)
        stems.append(stem)

    if fallback_count > 0:
        print(
            f"[fr_models:{model}] MTCNN failed to detect a face in "
            f"{fallback_count}/{len(entries)} images under '{root}'; "
            "used center-crop fallback."
        )

    emb_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start:start + batch_size], dim=0).to(target_device)
            out = fr_model(batch)
            if isinstance(out, (tuple, list)):
                out = out[0]
            emb_chunks.append(out.detach().cpu().numpy().astype(np.float32))

    emb = _l2_normalize_np(np.concatenate(emb_chunks, axis=0))

    if cache is not None:
        _save_embedding_cache(
            cache,
            emb=emb,
            ids=ids,
            stems=stems,
            model=model,
            fallback_count=fallback_count,
        )

    return {
        "emb": emb,
        "ids": ids,
        "stems": stems,
        "fallback_count": fallback_count,
    }
