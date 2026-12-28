"""Inversion attacks for evaluating non-invertibility of FaceAnonyMixer (E11).

Implements the two non-invertibility attacks from FaceAnonyMixer (arXiv:2508.05636v1,
Sec. 4.1 "Non-Invertibility", Fig. 6, Tab. 4, Fig. 14):

1. ``latent_replacement``: invert each protected face into StyleGAN2's W+ space
   (e4e + optional Pivot Tuning Inversion), replace identity layers 3–7 with
   the known key's W+ code ``z_f``, and synthesize from
   ``[z(0:2), z_f(3:7), z(8:17)]``.
2. ``train_mapper``: identity-disjoint k-fold pix2pix image-to-image mapper
   trained on (protected, original) pairs (added in a follow-up step).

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
import os
import os.path as osp
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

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


def _build_key_lookup(
    key_map_path: str,
) -> tuple[Path, dict[str, str], dict[tuple[str, str], str], dict[str, str]]:
    """Load ``key_map`` JSON and build lookup tables for resolving fake keys.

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

    return fake_pool_root, exact_map, id_stem_map, basename_map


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
        out_dir: Output root directory. Reconstructed images are written to
            ``<out_dir>/reconstructed/<id>/<stem>.jpg``, cached inverted
            latents to ``<out_dir>/inv_latents/``, and metadata to
            ``<out_dir>/meta.json``.

    Returns:
        Path to ``<out_dir>/reconstructed`` containing ``<id>/<stem>.jpg``
        files ready for ``utils.fr_models.embed_folder``.
    """
    if not variant or not isinstance(variant, str):
        raise ValueError("variant must be a non-empty string.")
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 0:
        raise ValueError(f"num_steps must be a non-negative int, got {num_steps!r}.")

    prot_root = _resolve_protected_root(protected_dir)
    entries = _list_identity_images(prot_root)
    if not entries:
        raise ValueError(f"No protected images found under: {prot_root}")

    fake_pool_root, exact_map, id_stem_map, basename_map = _build_key_lookup(key_map)

    # Validate all key_map entries and fake latent files up front before loading models.
    resolved_items: list[tuple[str, str, Path, Path]] = []
    for id_name, stem, img_path in entries:
        key_latent_path = _resolve_key_latent_path(
            fake_pool_root, exact_map, id_stem_map, basename_map, id_name, img_path
        )
        resolved_items.append((id_name, stem, img_path, key_latent_path))

    out_root = Path(out_dir)
    recon_root = out_root / "reconstructed"
    recon_root.mkdir(parents=True, exist_ok=True)

    # Isolate inverted latent cache by variant, num_steps, and protected_dir (trap B2).
    safe_variant = re.sub(r"[^A-Za-z0-9._-]+", "_", variant).strip("_") or "variant"
    prot_hash = hashlib.sha1(
        str(prot_root.resolve()).encode("utf-8")
    ).hexdigest()[:8]
    inv_cache_root = out_root / "inv_latents" / f"{safe_variant}_steps{num_steps}_{prot_hash}"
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
        "variant": variant,
        "protected_dir": str(protected_dir),
        "protected_image_root": str(prot_root),
        "key_map": str(key_map),
        "num_steps": num_steps,
        "reconstructed_dir": str(recon_root),
        "inv_cache_dir": str(inv_cache_root),
        "num_images": generated_count,
        "layers_replaced": [IDENTITY_LAYER_START, IDENTITY_LAYER_END - 1],
    }
    with open(out_root / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return str(recon_root)
