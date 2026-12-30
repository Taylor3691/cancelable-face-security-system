"""Inversion attacks for evaluating non-invertibility of FaceAnonyMixer (E11).

Implements the two non-invertibility attacks from FaceAnonyMixer (arXiv:2508.05636v1,
Sec. 4.1 "Non-Invertibility", Fig. 6, Tab. 4, Fig. 14):

1. ``latent_replacement``: invert each protected face into StyleGAN2's W+ space
   (e4e + optional Pivot Tuning Inversion), replace identity layers 3–7 with
   the known key's W+ code ``z_f``, and synthesize from
   ``[z(0:2), z_f(3:7), z(8:17)]``.
2. ``train_mapper``: identity-disjoint k-fold pix2pix image-to-image mapper
   (Isola et al., CVPR 2017) trained on ``(protected, original)`` pairs so each
   image is reconstructed solely by a model that never saw its identity.

All returned image directories use the ``<dir>/<id>/<stem>.jpg`` layout so
``utils.fr_models.embed_folder`` can consume them directly.

Heavy optional dependencies (``lpips``, ``models.psp``, ``models.load_generator``)
are imported lazily inside functions so this module can be imported and tested
on CPU without weights, GPU, or ``clip``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import os.path as osp
from pathlib import Path
import random
import re
import shutil
from typing import Any
import warnings

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from utils.common import set_seed

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
STYLEGAN2_NUM_LAYERS = 18
IDENTITY_LAYER_START = 3  # inclusive: layers 3..7 (5 layers)
IDENTITY_LAYER_END = 8    # exclusive: layers 8..17 (10 layers)


# ── filesystem and latent helpers ─────────────────────────────────────────────

def _has_image_subdirs(path: Path) -> bool:
    """Return True if ``path`` contains at least one subdirectory with images."""
    if not path.is_dir():
        return False
    for child in path.iterdir():
        if child.is_dir():
            for item in child.iterdir():
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                    return True
    return False


def _resolve_protected_root(protected_dir: str) -> Path:
    """Resolve ``<dir>/<id>/<stem>.jpg`` root from ``protected_dir``.

    Accepts either an experiment directory returned by ``run_protection``
    (``experiments/<hash>``, containing ``data/<id>/<stem>.jpg``) or a direct
    identity-organised image directory (``<dir>/<id>/<stem>.jpg``).
    """
    root = Path(protected_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Protected directory does not exist: {protected_dir}"
        )
    data_sub = root / "data"
    if _has_image_subdirs(data_sub):
        return data_sub
    if _has_image_subdirs(root):
        return root
    raise ValueError(
        f"No identity image folders (<id>/*.jpg) found under: {protected_dir}"
    )


def _list_identity_images(image_root: Path) -> list[tuple[str, str, Path]]:
    """Return sorted ``(identity_id, stem, image_path)`` entries under ``image_root``."""
    entries: list[tuple[str, str, Path]] = []
    for id_dir in sorted(p for p in image_root.iterdir() if p.is_dir()):
        id_name = id_dir.name
        img_files = sorted(
            p for p in id_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in img_files:
            entries.append((id_name, img_path.stem, img_path))
    return entries


def _normalize_key_path(key: str) -> str:
    """Normalize path separators in ``key_map`` keys/values to forward slashes."""
    return key.replace("\\", "/").strip("/")


def _basename_any_sep(path_str: str) -> str:
    """Return filename basename independent of POSIX/Windows path separators."""
    return path_str.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def _verify_key_map_matches_protected(protected_dir: str, key_map: str) -> None:
    """Cross-check ``key_map`` against ``args.json`` of ``protected_dir``.

    Checks ``<protected_dir>/args.json`` (and ``<protected_dir>/../args.json``
    when ``protected_dir`` ends with ``data``). If ``fake_nn_map`` is present,
    compares filenames so relocating the dataset/pool root does not break the
    check; raises ``ValueError`` on mismatch. Emits a ``UserWarning`` if
    ``args.json`` (or ``fake_nn_map`` inside it) is absent.
    """
    prot_path = Path(protected_dir)
    args_path = prot_path / "args.json"
    if not args_path.is_file() and prot_path.name == "data":
        parent_args = prot_path.parent / "args.json"
        if parent_args.is_file():
            args_path = parent_args

    if not args_path.is_file():
        warnings.warn(
            f"No args.json found for protected_dir '{protected_dir}'; "
            f"cannot verify that key_map matches the protection key.",
            UserWarning,
            stacklevel=3,
        )
        return

    with open(args_path, "r", encoding="utf-8") as f:
        args_data = json.load(f)

    expected_map = args_data.get("fake_nn_map") if isinstance(args_data, dict) else None
    if not expected_map:
        warnings.warn(
            f"'{args_path}' does not contain 'fake_nn_map'; "
            f"cannot verify that key_map matches the protection key.",
            UserWarning,
            stacklevel=3,
        )
        return

    expected_name = _basename_any_sep(str(expected_map))
    provided_name = _basename_any_sep(str(key_map))
    if expected_name != provided_name:
        raise ValueError(
            f"Key map mismatch: '{args_path}' recorded fake_nn_map "
            f"'{expected_name}', but got key_map '{provided_name}'."
        )


def _build_key_lookup(
    key_map_path: str,
) -> tuple[Path, dict[str, str], dict[tuple[str, str], str], dict[str, str], str]:
    """Load ``key_map`` JSON and build lookup tables plus a content hash.

    Per trap B1, the fake pool root is always ``dirname(key_map_path)``.
    """
    map_path = Path(key_map_path)
    if not map_path.is_file():
        raise FileNotFoundError(f"Key map file not found: {key_map_path}")

    with open(map_path, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    if not isinstance(raw_map, dict) or not raw_map:
        raise ValueError(f"Key map must be a non-empty JSON object: {key_map_path}")

    fake_pool_root = map_path.parent
    exact_map: dict[str, str] = {}
    id_stem_map: dict[tuple[str, str], str] = {}
    basename_map: dict[str, str] = {}

    for raw_k, raw_v in raw_map.items():
        norm_k = _normalize_key_path(str(raw_k))
        norm_v = _normalize_key_path(str(raw_v))
        exact_map[norm_k] = norm_v

        parts = norm_k.split("/")
        if len(parts) >= 2:
            id_name = parts[-2]
            stem = Path(parts[-1]).stem
            id_stem_map[(id_name, stem)] = norm_v
        else:
            basename_map[parts[0]] = norm_v
            basename_map[Path(parts[0]).stem] = norm_v

    canonical = json.dumps(exact_map, sort_keys=True, separators=(",", ":"))
    content_hash = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:8]
    return fake_pool_root, exact_map, id_stem_map, basename_map, content_hash


def _resolve_key_latent_path(
    fake_pool_root: Path,
    exact_map: dict[str, str],
    id_stem_map: dict[tuple[str, str], str],
    basename_map: dict[str, str],
    id_name: str,
    img_path: Path,
) -> Path:
    """Resolve ``<fake_pool>/<hash>/latent_code_w+.pt`` for a protected image."""
    rel_key = f"{id_name}/{img_path.name}"
    nn_val = (
        exact_map.get(rel_key)
        or id_stem_map.get((id_name, img_path.stem))
        or basename_map.get(img_path.name)
        or basename_map.get(img_path.stem)
    )
    if not nn_val:
        raise KeyError(
            f"No fake key entry found in key_map for '{rel_key}' "
            f"(identity='{id_name}', stem='{img_path.stem}')."
        )

    if nn_val.lower().endswith(IMAGE_EXTENSIONS):
        fake_dir = str(Path(nn_val).parent)
    else:
        fake_dir = nn_val

    latent_path = fake_pool_root / fake_dir / "latent_code_w+.pt"
    if not latent_path.is_file():
        raise FileNotFoundError(
            f"Fake key W+ latent not found at '{latent_path}' "
            f"(from key_map entry '{rel_key}' -> '{nn_val}')."
        )
    return latent_path


def _normalize_w_plus(
    latent: torch.Tensor,
    num_layers: int = STYLEGAN2_NUM_LAYERS,
) -> torch.Tensor:
    """Validate and standardize a W+ latent tensor to shape ``(B, 18, D)``."""
    if not isinstance(latent, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor latent, got {type(latent).__name__}.")
    if latent.ndim == 2:
        latent = latent.unsqueeze(0)
    if latent.ndim != 3:
        raise ValueError(
            f"Expected W+ latent with 2 or 3 dims (18, D) or (B, 18, D), "
            f"got shape {tuple(latent.shape)}."
        )
    if latent.shape[1] != num_layers:
        raise ValueError(
            f"Expected W+ latent with {num_layers} layers, "
            f"got {latent.shape[1]} (shape {tuple(latent.shape)})."
        )
    return latent


def mix_replacement_latent(
    z_protected: torch.Tensor,
    z_key: torch.Tensor,
) -> torch.Tensor:
    """Splice W+ latents for the latent-replacement attack: ``[z(0:2), z_f(3:7), z(8:17)]``.

    Implements the non-invertibility latent replacement attack from
    FaceAnonyMixer Sec. 4.1 ("Non-Invertibility") and Eq. (1), keeping coarse
    structure layers 0–2 and fine detail layers 8–17 from the inverted
    protected image ``z_protected`` while replacing identity layers 3–7 with
    the known fake key latent ``z_key``.

    Args:
        z_protected: Inverted W+ latent of the protected face, shape
            ``(18, D)`` or ``(B, 18, D)``.
        z_key: W+ latent of the fake key face, shape ``(18, D)`` or
            ``(B, 18, D)`` (or ``(1, 18, D)`` broadcast across ``B``).

    Returns:
        Spliced W+ tensor with the same rank/shape as ``z_protected``:
        layers ``0..2`` from ``z_protected``, ``3..7`` from ``z_key``,
        ``8..17`` from ``z_protected``.
    """
    squeeze_out = z_protected.ndim == 2
    z_p = _normalize_w_plus(z_protected)
    z_f = _normalize_w_plus(z_key)

    if z_p.shape[2] != z_f.shape[2]:
        raise ValueError(
            f"Latent dimension mismatch: z_protected has dim {z_p.shape[2]}, "
            f"z_key has dim {z_f.shape[2]}."
        )
    if z_f.shape[0] == 1 and z_p.shape[0] > 1:
        z_f = z_f.expand(z_p.shape[0], -1, -1)
    elif z_f.shape[0] != z_p.shape[0]:
        raise ValueError(
            f"Batch size mismatch: z_protected has B={z_p.shape[0]}, "
            f"z_key has B={z_f.shape[0]}."
        )

    z_f = z_f.to(device=z_p.device, dtype=z_p.dtype)
    mixed = torch.cat(
        [
            z_p[:, :IDENTITY_LAYER_START, :],
            z_f[:, IDENTITY_LAYER_START:IDENTITY_LAYER_END, :],
            z_p[:, IDENTITY_LAYER_END:, :],
        ],
        dim=1,
    )
    return mixed.squeeze(0) if squeeze_out else mixed


def _tensor_to_pil(tensor: torch.Tensor, adaptive: bool = True) -> Image.Image:
    """Convert a ``(C, H, W)`` or ``(1, C, H, W)`` tensor to a PIL RGB image.

    Matches ``lib.auxiliary.tensor2image`` without importing ``lib`` (which
    triggers ``clip`` via ``lib/__init__.py``).
    """
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0)
    tensor = tensor.detach().float().cpu()
    if adaptive:
        t_min = tensor.min()
        t_max = tensor.max()
        tensor = (tensor - t_min) / (t_max - t_min + 1e-8)
    else:
        tensor = (tensor + 1.0) / 2.0
    tensor = tensor.clamp(0.0, 1.0)
    arr = (tensor.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def _save_tensor_atomic(tensor: torch.Tensor, path: Path) -> None:
    """Persist a tensor atomically so interrupted runs never leave corrupt files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(tensor.detach().cpu().clone(), tmp_path)
    os.replace(tmp_path, path)


# ── lazy model loaders (monkeypatched in CPU unit tests) ──────────────────────

def _load_e4e(device: str) -> torch.nn.Module:
    """Build and load the pretrained e4e encoder (same config as ``invert.py``)."""
    from models.psp import pSp

    ckpt_path = osp.join("models", "pretrained", "e4e", "e4e_ffhq_encode.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    opts = argparse.Namespace(**ckpt["opts"])
    opts.checkpoint_path = ckpt_path
    opts.device = device
    if not hasattr(opts, "stylegan_size"):
        opts.stylegan_size = 1024
    if not hasattr(opts, "start_from_latent_avg"):
        opts.start_from_latent_avg = True
    return pSp(opts).eval().to(device)


def _load_stylegan2(device: str) -> torch.nn.Module:
    """Load the pretrained StyleGAN2 FFHQ-1024 generator in W+ mode."""
    from models.load_generator import load_generator

    G = load_generator(
        model_name="stylegan2_ffhq1024",
        latent_is_w=True,
        verbose=False,
    ).eval().to(device)
    if hasattr(G, "truncation"):
        G.truncation.truncation = 1.0
    return G


def _load_lpips(device: str) -> torch.nn.Module:
    """Load VGG-based LPIPS perceptual loss (only needed when ``num_steps > 0``)."""
    import lpips

    return lpips.LPIPS(net="vgg").eval().to(device)


def _encode_e4e(e4e: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Encode ``(B, 3, 256, 256)`` normalized images to ``(B, 18, 512)`` W+ codes."""
    codes = e4e.encoder(x)
    opts = getattr(e4e, "opts", None)
    latent_avg = getattr(e4e, "latent_avg", None)
    if getattr(opts, "start_from_latent_avg", True) and latent_avg is not None:
        codes = codes + latent_avg.to(codes.device).repeat(codes.shape[0], 1, 1)
    if codes.ndim == 2:
        codes = codes.unsqueeze(1).repeat(1, STYLEGAN2_NUM_LAYERS, 1)
    return codes


def _synthesize_image(G: torch.nn.Module, w_plus: torch.Tensor) -> torch.Tensor:
    """Decode W+ codes via ``G.synthesis`` (or ``G``) and return ``(B, 3, H, W)``."""
    gen_out = G.synthesis(w_plus) if hasattr(G, "synthesis") else G(w_plus)
    return gen_out["image"] if isinstance(gen_out, dict) else gen_out


def _refine_latent_pti(
    G: torch.nn.Module,
    w_init: torch.Tensor,
    target_img: torch.Tensor,
    num_steps: int,
    percept: torch.nn.Module | None,
    lr: float = 5e-4,
) -> torch.Tensor:
    """Refine W+ latent via Pivot Tuning Inversion (matching ``invert._pivot_tune``)."""
    if w_init.ndim == 2:
        n_latent = getattr(G, "n_latent", STYLEGAN2_NUM_LAYERS)
        w_init = w_init.unsqueeze(1).repeat(1, n_latent, 1)

    if num_steps <= 0:
        return w_init.detach()
    if percept is None:
        raise ValueError("percept (LPIPS) must be provided when num_steps > 0.")

    latent = w_init.clone().detach().requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=lr)
    real_small = F.interpolate(target_img, size=256)

    for _ in range(num_steps):
        optimizer.zero_grad()
        gen_img = _synthesize_image(G, latent)
        gen_small = F.interpolate(gen_img, size=256)
        mse_per_sample = F.mse_loss(
            gen_small, real_small, reduction="none"
        ).mean(dim=(1, 2, 3)).sum()
        loss = percept(gen_small, real_small).sum() + 0.1 * mse_per_sample
        loss.backward()
        optimizer.step()

    return latent.detach()


# ── public API: latent_replacement ────────────────────────────────────────────

def latent_replacement(
    variant: str,
    protected_dir: str,
    key_map: str,
    num_steps: int,
    out_dir: str,
) -> str:
    """Run the latent-replacement inversion attack on protected faces (E11).

    Inverts each protected image into StyleGAN2's W+ space (``e4e`` followed by
    ``num_steps`` steps of Pivot Tuning Inversion, matching ``invert.py``) to
    obtain ``z``, replaces the identity layers 3–7 with the fake key latent
    ``z_f`` from ``key_map`` to form ``[z(0:2), z_f(3:7), z(8:17)]``, and
    decodes the result with StyleGAN2.

    Corresponds to FaceAnonyMixer Sec. 4.1 ("Non-Invertibility"), Fig. 6, and
    Eq. (1). Protected images are already StyleGAN2 FFHQ-aligned, so face
    re-alignment is intentionally skipped (avoiding trap B3).

    Args:
        variant: Dataset variant identifier (e.g. ``'celebahq-subset-inv0'``),
            used to isolate cached inverted latents (trap B2).
        protected_dir: Directory containing protected images, either an
            experiment directory (``experiments/<hash>`` with ``data/<id>/``)
            or a direct ``<dir>/<id>/<stem>.jpg`` folder.
        key_map: Path to the JSON key map inside the fake pool directory
            (``dirname(key_map)`` is used as the fake pool root, trap B1).
        num_steps: Number of PTI refinement steps per image (``0`` = e4e only,
            ``150`` = ``invert.py`` default).
        out_dir: Output root directory. Outputs are isolated under
            ``<out_dir>/latent_replacement/<tag>/``, where ``<tag>`` encodes
            ``variant``, ``num_steps``, a hash of ``protected_dir``, and a
            hash of the ``key_map`` contents. Reconstructed images are written
            to ``<tag>/reconstructed/<id>/<stem>.jpg``, cached inverted latents
            to ``<tag>/inv_latents/``, and metadata to ``<tag>/meta.json``.

    Returns:
        Path to ``<out_dir>/latent_replacement/<tag>/reconstructed`` containing
        ``<id>/<stem>.jpg`` files ready for ``utils.fr_models.embed_folder``.
    """
    if not variant or not isinstance(variant, str):
        raise ValueError("variant must be a non-empty string.")
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 0:
        raise ValueError(f"num_steps must be a non-negative int, got {num_steps!r}.")

    prot_root = _resolve_protected_root(protected_dir)
    entries = _list_identity_images(prot_root)
    if not entries:
        raise ValueError(f"No protected images found under: {prot_root}")

    _verify_key_map_matches_protected(protected_dir, key_map)

    (
        fake_pool_root,
        exact_map,
        id_stem_map,
        basename_map,
        key_map_hash,
    ) = _build_key_lookup(key_map)

    # Validate all key_map entries and fake latent files up front before loading models.
    resolved_items: list[tuple[str, str, Path, Path]] = []
    for id_name, stem, img_path in entries:
        key_latent_path = _resolve_key_latent_path(
            fake_pool_root, exact_map, id_stem_map, basename_map, id_name, img_path
        )
        resolved_items.append((id_name, stem, img_path, key_latent_path))

    # Isolate run outputs by variant, num_steps, protected_dir, and key_map content (B1, B2).
    safe_variant = re.sub(r"[^A-Za-z0-9._-]+", "_", variant).strip("_") or "variant"
    prot_hash = hashlib.sha1(
        str(prot_root.resolve()).encode("utf-8")
    ).hexdigest()[:8]
    run_tag = f"{safe_variant}_steps{num_steps}_{prot_hash}_{key_map_hash}"

    run_root = Path(out_dir) / "latent_replacement" / run_tag
    recon_root = run_root / "reconstructed"
    if recon_root.exists():
        shutil.rmtree(recon_root)
    recon_root.mkdir(parents=True, exist_ok=True)

    inv_cache_root = run_root / "inv_latents"
    inv_cache_root.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    G = _load_stylegan2(device)
    e4e: torch.nn.Module | None = None
    percept: torch.nn.Module | None = None

    e4e_transform = transforms.Compose([
        transforms.Resize((256, 256), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    key_latent_cache: dict[Path, torch.Tensor] = {}
    generated_count = 0

    for id_name, stem, img_path, key_latent_path in resolved_items:
        inv_latent_path = inv_cache_root / id_name / f"{stem}.pt"

        if inv_latent_path.is_file():
            z_prot = _normalize_w_plus(
                torch.load(inv_latent_path, map_location="cpu", weights_only=True)
            ).to(device)
        else:
            if e4e is None:
                e4e = _load_e4e(device)
            if num_steps > 0 and percept is None:
                percept = _load_lpips(device)

            with Image.open(img_path) as im:
                img_tensor = e4e_transform(im.convert("RGB")).unsqueeze(0).to(device)

            with torch.no_grad():
                w_init = _encode_e4e(e4e, img_tensor)

            z_prot = _refine_latent_pti(
                G=G,
                w_init=w_init,
                target_img=img_tensor,
                num_steps=num_steps,
                percept=percept,
                lr=5e-4,
            )
            z_prot = _normalize_w_plus(z_prot)
            _save_tensor_atomic(z_prot.squeeze(0), inv_latent_path)

        if key_latent_path not in key_latent_cache:
            key_latent_cache[key_latent_path] = _normalize_w_plus(
                torch.load(key_latent_path, map_location="cpu", weights_only=True)
            )
        z_key = key_latent_cache[key_latent_path].to(device)

        z_attack = mix_replacement_latent(z_prot, z_key)

        with torch.no_grad():
            recon_tensor = _synthesize_image(G, z_attack)

        id_out_dir = recon_root / id_name
        id_out_dir.mkdir(parents=True, exist_ok=True)
        out_img_path = id_out_dir / f"{stem}.jpg"
        _tensor_to_pil(recon_tensor[0], adaptive=True).save(
            out_img_path, "JPEG", quality=95, subsampling=0
        )
        generated_count += 1

    if generated_count != len(resolved_items):
        raise RuntimeError(
            f"Expected {len(resolved_items)} reconstructed images, "
            f"wrote {generated_count}."
        )

    meta = {
        "attack": "latent_replacement",
        "tag": run_tag,
        "variant": variant,
        "protected_dir": str(protected_dir),
        "protected_image_root": str(prot_root),
        "key_map": str(key_map),
        "key_map_hash": key_map_hash,
        "num_steps": num_steps,
        "reconstructed_dir": str(recon_root),
        "inv_cache_dir": str(inv_cache_root),
        "num_images": generated_count,
        "layers_replaced": [IDENTITY_LAYER_START, IDENTITY_LAYER_END - 1],
    }
    with open(run_root / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return str(recon_root)


# ── pix2pix mapper attack helpers & models ────────────────────────────────────

_DEFAULT_MAPPER_HP: dict[str, Any] = {
    "epochs": 20,
    "batch_size": 8,
    "lr": 2e-4,
    "beta1": 0.5,
    "lambda_l1": 100.0,
    "image_size": 256,
    "ngf": 64,
    "ndf": 64,
    "num_workers": 0,
    "save_checkpoints": False,
}


def _resolve_original_root(original_root: str) -> Path:
    """Resolve ``<dir>/<id>/<stem>.jpg`` root from ``original_root``.

    Accepts either an aligned dataset root containing ``train/<id>/<stem>.jpg``
    (spec Sec. 4.1) or a direct identity-organised folder ``<dir>/<id>/<stem>.jpg``.
    """
    root = Path(original_root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Original dataset directory does not exist: {original_root}"
        )
    train_sub = root / "train"
    if _has_image_subdirs(train_sub):
        return train_sub
    if _has_image_subdirs(root):
        return root
    raise ValueError(
        f"No identity image folders (<id>/*.jpg) found under: {original_root}"
    )


def _pair_protected_and_original(
    protected_root: Path,
    original_root: Path,
) -> list[tuple[str, str, Path, Path]]:
    """Pair protected and original images strictly by ``(identity_id, stem)``."""
    prot_entries = _list_identity_images(protected_root)
    if not prot_entries:
        raise ValueError(f"No protected images found under: {protected_root}")

    orig_index: dict[tuple[str, str], Path] = {}
    for id_name, stem, path in _list_identity_images(original_root):
        orig_index[(id_name, stem)] = path

    pairs: list[tuple[str, str, Path, Path]] = []
    missing: list[str] = []
    for id_name, stem, prot_path in prot_entries:
        orig_path = orig_index.get((id_name, stem))
        if orig_path is None:
            missing.append(f"{id_name}/{stem}")
        else:
            pairs.append((id_name, stem, prot_path, orig_path))

    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"Missing {len(missing)} matching original image(s) in "
            f"'{original_root}' (e.g. {preview})."
        )
    return pairs


def split_identity_folds(
    identities: list[str],
    folds: int = 5,
    seed: int = 42,
) -> list[list[str]]:
    """Partition unique identity IDs into ``folds`` disjoint, balanced folds.

    Ensures zero identity overlap between training and validation splits for
    the mapper inversion attack (FaceAnonyMixer Sec. 4.1, Tab. 4).

    Args:
        identities: Sequence of identity folder names (duplicates are ignored).
        folds: Number of disjoint folds (must be ``>= 2`` and ``<=`` number of
            unique identities).
        seed: Random seed controlling the identity shuffle before round-robin
            assignment.

    Returns:
        List of ``folds`` sorted lists of identity IDs whose union equals the
        unique input identities and whose pairwise intersections are empty.
    """
    if not isinstance(folds, int) or isinstance(folds, bool) or folds < 2:
        raise ValueError(f"folds must be an integer >= 2, got {folds!r}.")

    unique_ids = sorted(set(identities))
    if len(unique_ids) < folds:
        raise ValueError(
            f"Cannot split {len(unique_ids)} unique identities into {folds} "
            f"disjoint folds (need at least {folds} identities)."
        )

    rng = random.Random(seed)
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)

    buckets: list[list[str]] = [[] for _ in range(folds)]
    for idx, id_name in enumerate(shuffled):
        buckets[idx % folds].append(id_name)
    return [sorted(bucket) for bucket in buckets]


class _UnetSkipConnectionBlock(nn.Module):
    """Recursive U-Net block from pix2pix (Isola et al., CVPR 2017)."""

    def __init__(
        self,
        outer_nc: int,
        inner_nc: int,
        input_nc: int | None = None,
        submodule: nn.Module | None = None,
        outermost: bool = False,
        innermost: bool = False,
        use_dropout: bool = False,
    ) -> None:
        super().__init__()
        self.outermost = outermost
        if input_nc is None:
            input_nc = outer_nc

        downconv = nn.Conv2d(
            input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=False
        )
        downrelu = nn.LeakyReLU(0.2, inplace=True)
        downnorm = nn.InstanceNorm2d(inner_nc, affine=True)
        uprelu = nn.ReLU(inplace=True)
        upnorm = nn.InstanceNorm2d(outer_nc, affine=True)

        if outermost:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1
            )
            layers: list[nn.Module] = [downconv, submodule, uprelu, upconv, nn.Tanh()]  # type: ignore[list-item]
        elif innermost:
            upconv = nn.ConvTranspose2d(
                inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=False
            )
            layers = [downrelu, downconv, uprelu, upconv, upnorm]
        else:
            upconv = nn.ConvTranspose2d(
                inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=False
            )
            layers = [downrelu, downconv, downnorm, submodule, uprelu, upconv, upnorm]  # type: ignore[list-item]
            if use_dropout:
                layers.append(nn.Dropout(0.5))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.model(x)
        if self.outermost:
            return out
        return torch.cat([x, out], dim=1)


class _Pix2PixUNetGenerator(nn.Module):
    """Pix2Pix U-Net generator mapping protected RGB faces to original RGB faces.

    Uses ``InstanceNorm2d(affine=True)`` so training works reliably at any
    batch size (including ``batch_size=1`` on small folds).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        image_size: int = 256,
        ngf: int = 64,
    ) -> None:
        super().__init__()
        if image_size < 32 or (image_size & (image_size - 1)) != 0:
            raise ValueError(
                f"image_size must be a power of 2 >= 32, got {image_size}."
            )
        num_downs = min(8, int(math.log2(image_size)))

        block: nn.Module = _UnetSkipConnectionBlock(
            ngf * 8, ngf * 8, innermost=True
        )
        for _ in range(num_downs - 5):
            block = _UnetSkipConnectionBlock(
                ngf * 8, ngf * 8, submodule=block, use_dropout=True
            )
        block = _UnetSkipConnectionBlock(ngf * 4, ngf * 8, submodule=block)
        block = _UnetSkipConnectionBlock(ngf * 2, ngf * 4, submodule=block)
        block = _UnetSkipConnectionBlock(ngf, ngf * 2, submodule=block)
        self.model = _UnetSkipConnectionBlock(
            out_channels,
            ngf,
            input_nc=in_channels,
            submodule=block,
            outermost=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class _PatchGANDiscriminator(nn.Module):
    """Conditional PatchGAN discriminator (70x70 at ``image_size=256``)."""

    def __init__(
        self,
        in_channels: int = 6,
        image_size: int = 256,
        ndf: int = 64,
    ) -> None:
        super().__init__()
        n_layers = max(1, min(3, int(math.log2(image_size)) - 3))
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers += [
                nn.Conv2d(
                    ndf * nf_mult_prev,
                    ndf * nf_mult,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
                nn.InstanceNorm2d(ndf * nf_mult, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers += [
            nn.Conv2d(
                ndf * nf_mult_prev,
                ndf * nf_mult,
                kernel_size=4,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.InstanceNorm2d(ndf * nf_mult, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1),
        ]
        self.model = nn.Sequential(*layers)

    def forward(self, cond_img: torch.Tensor, target_img: torch.Tensor) -> torch.Tensor:
        return self.model(torch.cat([cond_img, target_img], dim=1))


def _init_pix2pix_weights(module: nn.Module) -> None:
    """Initialize Conv/ConvTranspose weights with ``N(0, 0.02)`` (Isola et al.)."""
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight.data, 0.0, 0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias.data, 0.0)


class _PairedFaceDataset(Dataset):
    """Dataset yielding ``(protected_tensor, original_tensor, id_name, stem)``."""

    def __init__(
        self,
        pairs: list[tuple[str, str, Path, Path]],
        image_size: int,
    ) -> None:
        self.pairs = pairs
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ])

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, str, str]:
        id_name, stem, prot_path, orig_path = self.pairs[idx]
        with Image.open(prot_path) as im_p:
            prot_t = self.transform(im_p.convert("RGB"))
        with Image.open(orig_path) as im_o:
            orig_t = self.transform(im_o.convert("RGB"))
        return prot_t, orig_t, id_name, stem


def _train_and_predict_fold(
    fold_idx: int,
    train_pairs: list[tuple[str, str, Path, Path]],
    val_pairs: list[tuple[str, str, Path, Path]],
    recon_root: Path,
    device: str,
    seed: int,
    hp: dict[str, Any],
    ckpt_dir: Path | None,
) -> dict[str, Any]:
    """Train a fresh pix2pix mapper on ``train_pairs`` and reconstruct ``val_pairs``."""
    set_seed(seed + fold_idx)

    image_size = int(hp["image_size"])
    epochs = int(hp["epochs"])
    batch_size = int(hp["batch_size"])
    lr = float(hp["lr"])
    beta1 = float(hp["beta1"])
    lambda_l1 = float(hp["lambda_l1"])
    ngf = int(hp["ngf"])
    ndf = int(hp["ndf"])
    num_workers = int(hp["num_workers"])

    gen = _Pix2PixUNetGenerator(image_size=image_size, ngf=ngf).to(device)
    disc = _PatchGANDiscriminator(image_size=image_size, ndf=ndf).to(device)
    gen.apply(_init_pix2pix_weights)
    disc.apply(_init_pix2pix_weights)

    opt_g = torch.optim.Adam(gen.parameters(), lr=lr, betas=(beta1, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr, betas=(beta1, 0.999))
    bce_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()

    train_ds = _PairedFaceDataset(train_pairs, image_size=image_size)
    val_ds = _PairedFaceDataset(val_pairs, image_size=image_size)
    train_gen = torch.Generator()
    train_gen.manual_seed(seed + fold_idx)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=train_gen,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    last_g_loss = 0.0
    last_d_loss = 0.0
    last_l1_loss = 0.0
    total_steps = 0

    gen.train()
    disc.train()
    for _ in range(epochs):
        epoch_g = 0.0
        epoch_d = 0.0
        epoch_l1 = 0.0
        n_batches = 0
        for prot_b, orig_b, _, _ in train_loader:
            prot_b = prot_b.to(device)
            orig_b = orig_b.to(device)

            # 1) Update discriminator D
            opt_d.zero_grad()
            fake_b = gen(prot_b)
            pred_real = disc(prot_b, orig_b)
            pred_fake = disc(prot_b, fake_b.detach())
            loss_d_real = bce_loss(pred_real, torch.ones_like(pred_real))
            loss_d_fake = bce_loss(pred_fake, torch.zeros_like(pred_fake))
            loss_d = 0.5 * (loss_d_real + loss_d_fake)
            loss_d.backward()
            opt_d.step()

            # 2) Update generator G: adversarial + lambda_l1 * L1
            opt_g.zero_grad()
            pred_fake_for_g = disc(prot_b, fake_b)
            loss_g_gan = bce_loss(pred_fake_for_g, torch.ones_like(pred_fake_for_g))
            loss_g_l1 = l1_loss(fake_b, orig_b)
            loss_g = loss_g_gan + lambda_l1 * loss_g_l1
            loss_g.backward()
            opt_g.step()

            epoch_g += float(loss_g.item())
            epoch_d += float(loss_d.item())
            epoch_l1 += float(loss_g_l1.item())
            n_batches += 1
            total_steps += 1

        if n_batches > 0:
            last_g_loss = epoch_g / n_batches
            last_d_loss = epoch_d / n_batches
            last_l1_loss = epoch_l1 / n_batches

    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(gen.state_dict(), ckpt_dir / f"fold_{fold_idx}_generator.pt")

    # Out-of-fold inference and held-out L1 evaluation on unseen identities ONLY
    gen.eval()
    written = 0
    val_l1_sum = 0.0
    val_count = 0
    with torch.no_grad():
        for prot_b, orig_b, id_names, stems in val_loader:
            preds = gen(prot_b.to(device))
            orig_dev = orig_b.to(device)
            per_sample_l1 = (preds - orig_dev).abs().mean(dim=(1, 2, 3))
            val_l1_sum += float(per_sample_l1.sum().item())
            val_count += int(per_sample_l1.shape[0])

            preds_cpu = preds.cpu()
            for pred_t, id_name, stem in zip(preds_cpu, id_names, stems):
                id_out_dir = recon_root / id_name
                id_out_dir.mkdir(parents=True, exist_ok=True)
                _tensor_to_pil(pred_t, adaptive=False).save(
                    id_out_dir / f"{stem}.jpg", "JPEG", quality=95, subsampling=0
                )
                written += 1

    val_l1_loss = (val_l1_sum / val_count) if val_count > 0 else float("nan")

    return {
        "fold": fold_idx,
        "epochs": epochs,
        "num_steps": total_steps,
        "num_train_images": len(train_pairs),
        "num_val_images": len(val_pairs),
        "written_images": written,
        "final_g_loss": last_g_loss,
        "final_d_loss": last_d_loss,
        "final_l1_loss": last_l1_loss,
        "val_l1_loss": val_l1_loss,
    }


# ── public API: train_mapper ──────────────────────────────────────────────────

def train_mapper(
    protected_dir: str,
    original_root: str,
    out_dir: str,
    folds: int = 5,
    seed: int = 42,
    **hp: Any,
) -> str:
    """Train identity-disjoint k-fold pix2pix mappers to invert protected faces (E11).

    Implements the learned image-to-image translation attack from FaceAnonyMixer
    Sec. 4.1 ("Non-Invertibility", Tab. 4, Fig. 6, Fig. 14, citing Isola et al.
    CVPR 2017 pix2pix). Identities are partitioned into ``folds`` disjoint
    groups; for each fold, a fresh conditional U-Net + PatchGAN mapper is
    trained exclusively on the other ``folds - 1`` folds and evaluated on the
    held-out identities so no image is ever reconstructed by a model that saw
    that person during training.

    Note:
        The default ``epochs=20`` (along with the other pix2pix defaults below)
        is a team assumption because the paper does not report mapper training
        hyperparameters. An under-trained mapper produces artificially high PSR
        (overstating non-invertibility); inspect ``epochs``, ``num_steps``, and
        held-out ``val_l1_loss`` in ``folds.json`` to verify convergence before
        interpreting PSR.

    Args:
        protected_dir: Directory containing protected images, either an
            experiment directory (``experiments/<hash>`` with ``data/<id>/``)
            or a direct ``<dir>/<id>/<stem>.jpg`` folder.
        original_root: Directory containing aligned original images, either a
            dataset root with ``train/<id>/<stem>.jpg`` or a direct
            ``<dir>/<id>/<stem>.jpg`` folder.
        out_dir: Output root directory. Outputs are isolated under
            ``<out_dir>/mapper/<tag>/``, where ``<tag>`` hashes
            ``protected_dir``, ``original_root``, ``folds``, ``seed``, and
            ``hp``. Out-of-fold reconstructed images are written to
            ``<tag>/reconstructed/<id>/<stem>.jpg``, fold assignments and
            per-fold metrics (including ``epochs``, ``num_steps``, and held-out
            ``val_l1_loss``) to ``<tag>/folds.json``, and optional checkpoints
            to ``<tag>/checkpoints/``.
        folds: Number of identity-disjoint folds (default: ``5``).
        seed: Random seed for fold splitting, weight initialization, and batch
            shuffling (default: ``42``).
        **hp: Optional pix2pix hyperparameters overriding defaults:
            ``epochs`` (20, team assumption), ``batch_size`` (8), ``lr`` (2e-4),
            ``beta1`` (0.5), ``lambda_l1`` (100.0), ``image_size`` (256, power
            of 2 >= 32), ``ngf`` (64), ``ndf`` (64), ``num_workers`` (0),
            ``save_checkpoints`` (False).

    Returns:
        Path to ``<out_dir>/mapper/<tag>/reconstructed`` containing
        ``<id>/<stem>.jpg`` files ready for ``utils.fr_models.embed_folder``.
    """
    unknown_keys = set(hp.keys()) - set(_DEFAULT_MAPPER_HP.keys())
    if unknown_keys:
        raise TypeError(
            f"Unexpected hyperparameter(s) for train_mapper: "
            f"{sorted(unknown_keys)}. Allowed: {sorted(_DEFAULT_MAPPER_HP.keys())}."
        )

    cfg = {**_DEFAULT_MAPPER_HP, **hp}
    if int(cfg["epochs"]) < 1:
        raise ValueError(f"epochs must be >= 1, got {cfg['epochs']!r}.")
    if int(cfg["batch_size"]) < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg['batch_size']!r}.")
    if float(cfg["lr"]) <= 0:
        raise ValueError(f"lr must be > 0, got {cfg['lr']!r}.")
    if float(cfg["lambda_l1"]) < 0:
        raise ValueError(f"lambda_l1 must be >= 0, got {cfg['lambda_l1']!r}.")
    image_size = int(cfg["image_size"])
    if image_size < 32 or (image_size & (image_size - 1)) != 0:
        raise ValueError(
            f"image_size must be a power of 2 >= 32, got {image_size}."
        )

    prot_root = _resolve_protected_root(protected_dir)
    orig_root = _resolve_original_root(original_root)
    pairs = _pair_protected_and_original(prot_root, orig_root)

    all_ids = sorted({id_name for id_name, _, _, _ in pairs})
    fold_splits = split_identity_folds(all_ids, folds=folds, seed=seed)

    # Sanity check: folds cover all identities with zero overlap.
    seen_ids: set[str] = set()
    for fold_ids in fold_splits:
        fold_set = set(fold_ids)
        if not seen_ids.isdisjoint(fold_set):
            raise AssertionError("Identity leakage detected across folds.")
        seen_ids.update(fold_set)
    if seen_ids != set(all_ids):
        raise AssertionError("Fold union does not match full identity set.")

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tag_payload = json.dumps(
        {
            "protected_root": str(prot_root.resolve()),
            "original_root": str(orig_root.resolve()),
            "folds": folds,
            "seed": seed,
            "hp": cfg,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    tag_hash = hashlib.sha1(tag_payload.encode("utf-8")).hexdigest()[:12]
    run_tag = f"f{folds}_s{seed}_{tag_hash}"

    run_root = Path(out_dir) / "mapper" / run_tag
    recon_root = run_root / "reconstructed"
    if recon_root.exists():
        shutil.rmtree(recon_root)
    recon_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = (run_root / "checkpoints") if cfg["save_checkpoints"] else None

    fold_records: list[dict[str, Any]] = []
    total_written = 0

    for fold_idx, val_id_list in enumerate(fold_splits):
        val_id_set = set(val_id_list)
        train_pairs = [p for p in pairs if p[0] not in val_id_set]
        val_pairs = [p for p in pairs if p[0] in val_id_set]

        train_id_set = {p[0] for p in train_pairs}
        if not train_id_set.isdisjoint(val_id_set):
            raise AssertionError(
                f"Fold {fold_idx}: train and val identities overlap."
            )

        summary = _train_and_predict_fold(
            fold_idx=fold_idx,
            train_pairs=train_pairs,
            val_pairs=val_pairs,
            recon_root=recon_root,
            device=device,
            seed=seed,
            hp=cfg,
            ckpt_dir=ckpt_dir,
        )
        summary["val_identities"] = val_id_list
        summary["num_train_identities"] = len(train_id_set)
        fold_records.append(summary)
        total_written += summary["written_images"]

    if total_written != len(pairs):
        raise RuntimeError(
            f"Expected {len(pairs)} out-of-fold reconstructed images, "
            f"wrote {total_written}."
        )

    folds_meta = {
        "attack": "train_mapper",
        "tag": run_tag,
        "protected_dir": str(protected_dir),
        "original_root": str(original_root),
        "reconstructed_dir": str(recon_root),
        "folds": folds,
        "seed": seed,
        "hp": cfg,
        "num_identities": len(all_ids),
        "num_images": total_written,
        "fold_identities": fold_splits,
        "fold_summaries": fold_records,
    }
    with open(run_root / "folds.json", "w", encoding="utf-8") as f:
        json.dump(folds_meta, f, indent=2)

    return str(recon_root)
