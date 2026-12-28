"""Unit tests for ``Source/utils/attack.py`` (CPU-only, no weights/network)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch
import torch.nn as nn

from utils import attack
from utils.attack import (
    _PatchGANDiscriminator,
    _Pix2PixUNetGenerator,
    latent_replacement,
    mix_replacement_latent,
    split_identity_folds,
    train_mapper,
)


# ── fake lightweight models for CPU-only testing ──────────────────────────────

class _FakeE4E(nn.Module):
    """Deterministic fake e4e encoder returning distinct W+ codes per image."""

    def __init__(self, latent_dim: int = 512):
        super().__init__()
        self.latent_dim = latent_dim
        self.opts = type("Opts", (), {"start_from_latent_avg": True})()
        self.latent_avg = torch.full((1, 18, latent_dim), 0.25)
        self.calls = 0

    def encoder(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        batch = x.shape[0]
        # Deterministic per-image mean value encoded across layers 0..17
        base = x.mean(dim=(1, 2, 3)).view(batch, 1, 1)
        layer_idx = torch.arange(18, dtype=x.dtype, device=x.device).view(1, 18, 1)
        return base + layer_idx * 10.0 + torch.zeros(
            batch, 18, self.latent_dim, dtype=x.dtype, device=x.device
        )


class _FakeGenerator(nn.Module):
    """Differentiable fake StyleGAN2 generator recording every synthesis input."""

    def __init__(self, resolution: int = 32, latent_dim: int = 512):
        super().__init__()
        self.n_latent = 18
        self.resolution = resolution
        self.proj = nn.Linear(latent_dim, 3)
        self.recorded_latents: list[torch.Tensor] = []

    def synthesis(self, w_plus: torch.Tensor) -> dict[str, torch.Tensor]:
        self.recorded_latents.append(w_plus.detach().cpu().clone())
        # Collapse W+ into a constant-color RGB tensor while staying differentiable
        rgb = torch.tanh(self.proj(w_plus.mean(dim=1)))  # (B, 3)
        img = rgb.unsqueeze(-1).unsqueeze(-1).expand(
            -1, -1, self.resolution, self.resolution
        )
        return {"image": img}


class _FakeLPIPS(nn.Module):
    """Differentiable L1 surrogate for LPIPS perceptual loss."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return (x - y).abs().mean(dim=(1, 2, 3))


def _write_rgb_jpg(path: Path, color: tuple[int, int, int], size: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :] = color
    Image.fromarray(arr, mode="RGB").save(path, "JPEG", quality=95)


def _setup_protected_and_pool(
    tmp_path: Path,
    *,
    nested_data: bool = True,
    map_ext: str = ".jpg",
    use_backslash: bool = False,
) -> tuple[Path, Path, dict[str, torch.Tensor]]:
    """Create a synthetic protected dir, fake pool with W+ codes, and key_map."""
    prot_root = tmp_path / "exp_prot"
    img_root = prot_root / "data" if nested_data else prot_root

    images = [
        ("id01", "0001", (200, 30, 30), "hash_a", 1000.0),
        ("id01", "0002", (180, 50, 40), "hash_a", 1000.0),
        ("id02", "0003", (30, 180, 220), "hash_b", 2000.0),
    ]

    pool_dir = tmp_path / "fake_pool"
    pool_dir.mkdir(parents=True, exist_ok=True)
    key_latents: dict[str, torch.Tensor] = {}
    key_map_dict: dict[str, str] = {}

    for id_name, stem, color, fake_hash, key_offset in images:
        _write_rgb_jpg(img_root / id_name / f"{stem}.jpg", color)

        fake_dir = pool_dir / fake_hash
        fake_dir.mkdir(parents=True, exist_ok=True)
        if fake_hash not in key_latents:
            layer_vals = torch.arange(18, dtype=torch.float32).view(1, 18, 1)
            z_f = key_offset + layer_vals.expand(1, 18, 512).clone()
            torch.save(z_f, fake_dir / "latent_code_w+.pt")
            key_latents[fake_hash] = z_f

        sep = "\\" if use_backslash else "/"
        key_map_dict[f"{id_name}{sep}{stem}{map_ext}"] = f"{fake_hash}{sep}image.jpg"

    key_map_path = pool_dir / "random_nn_map_celebahq-subset-inv0_per_identity_seed42.json"
    key_map_path.write_text(json.dumps(key_map_dict, indent=2), encoding="utf-8")
    return prot_root, key_map_path, key_latents


# ── mix_replacement_latent unit tests ─────────────────────────────────────────

def test_mix_replacement_latent_exact_18_layers_3d():
    z_prot = torch.arange(18, dtype=torch.float32).view(1, 18, 1).expand(2, 18, 512).clone()
    z_key = (torch.arange(18, dtype=torch.float32) + 100.0).view(1, 18, 1).expand(2, 18, 512).clone()

    mixed = mix_replacement_latent(z_prot, z_key)
    assert mixed.shape == (2, 18, 512)

    # Layers 0, 1, 2 from z_prot
    for layer in (0, 1, 2):
        assert torch.equal(mixed[:, layer, :], z_prot[:, layer, :])
    # Layers 3, 4, 5, 6, 7 from z_key
    for layer in (3, 4, 5, 6, 7):
        assert torch.equal(mixed[:, layer, :], z_key[:, layer, :])
    # Layers 8..17 from z_prot
    for layer in range(8, 18):
        assert torch.equal(mixed[:, layer, :], z_prot[:, layer, :])


def test_mix_replacement_latent_2d_and_broadcast():
    z_prot_2d = torch.full((18, 512), 1.0)
    z_key_2d = torch.full((18, 512), 9.0)
    mixed_2d = mix_replacement_latent(z_prot_2d, z_key_2d)
    assert mixed_2d.shape == (18, 512)
    assert torch.all(mixed_2d[:3] == 1.0)
    assert torch.all(mixed_2d[3:8] == 9.0)
    assert torch.all(mixed_2d[8:] == 1.0)

    # Broadcast single key (1, 18, 512) across batch of 3
    z_prot_b = torch.zeros(3, 18, 512)
    z_key_1 = torch.ones(1, 18, 512) * 5.0
    mixed_b = mix_replacement_latent(z_prot_b, z_key_1)
    assert mixed_b.shape == (3, 18, 512)
    assert torch.all(mixed_b[:, :3, :] == 0.0)
    assert torch.all(mixed_b[:, 3:8, :] == 5.0)
    assert torch.all(mixed_b[:, 8:, :] == 0.0)


def test_mix_replacement_latent_rejects_invalid_shapes():
    with pytest.raises(ValueError, match="18 layers"):
        mix_replacement_latent(torch.zeros(1, 16, 512), torch.ones(1, 18, 512))
    with pytest.raises(ValueError, match="Latent dimension mismatch"):
        mix_replacement_latent(torch.zeros(1, 18, 256), torch.ones(1, 18, 512))
    with pytest.raises(ValueError, match="Batch size mismatch"):
        mix_replacement_latent(torch.zeros(3, 18, 512), torch.ones(2, 18, 512))


# ── latent_replacement end-to-end tests (mocked models) ───────────────────────

def test_latent_replacement_splices_correctly_and_outputs_embed_layout(
    tmp_path, monkeypatch
):
    prot_root, key_map_path, key_latents = _setup_protected_and_pool(
        tmp_path, nested_data=True
    )
    fake_e4e = _FakeE4E()
    fake_g = _FakeGenerator()
    lpips_loaded = False

    def fail_lpips(_device):
        nonlocal lpips_loaded
        lpips_loaded = True
        return _FakeLPIPS()

    monkeypatch.setattr(attack, "_load_e4e", lambda _dev: fake_e4e)
    monkeypatch.setattr(attack, "_load_stylegan2", lambda _dev: fake_g)
    monkeypatch.setattr(attack, "_load_lpips", fail_lpips)

    out_dir = tmp_path / "attack_out"
    recon_dir_str = latent_replacement(
        variant="celebahq-subset-inv0",
        protected_dir=str(prot_root),
        key_map=str(key_map_path),
        num_steps=0,
        out_dir=str(out_dir),
    )

    # num_steps=0 must not instantiate LPIPS
    assert lpips_loaded is False
    assert fake_e4e.calls == 3
    assert len(fake_g.recorded_latents) == 3

    recon_dir = Path(recon_dir_str)
    assert recon_dir.is_dir()

    # Returned dir must ONLY contain <id>/<stem>.jpg (directly consumable by embed_folder)
    subdirs = sorted(p.name for p in recon_dir.iterdir() if p.is_dir())
    assert subdirs == ["id01", "id02"]
    assert not [p for p in recon_dir.iterdir() if p.is_file()]

    expected_files = [
        ("id01", "0001", "hash_a"),
        ("id01", "0002", "hash_a"),
        ("id02", "0003", "hash_b"),
    ]
    inv_dirs = list((out_dir / "inv_latents").iterdir())
    assert len(inv_dirs) == 1
    inv_cache_dir = inv_dirs[0]

    for idx, (id_name, stem, fake_hash) in enumerate(expected_files):
        out_img = recon_dir / id_name / f"{stem}.jpg"
        assert out_img.is_file()
        with Image.open(out_img) as im:
            assert im.mode == "RGB"
            assert im.size == (32, 32)

        # Verify exact 18-layer splice passed into G.synthesis
        cached_z = torch.load(
            inv_cache_dir / id_name / f"{stem}.pt",
            map_location="cpu",
            weights_only=True,
        ).unsqueeze(0)
        z_f = key_latents[fake_hash]
        passed = fake_g.recorded_latents[idx]

        assert passed.shape == (1, 18, 512)
        assert torch.allclose(passed[:, :3, :], cached_z[:, :3, :])
        assert torch.allclose(passed[:, 3:8, :], z_f[:, 3:8, :])
        assert torch.allclose(passed[:, 8:, :], cached_z[:, 8:, :])

    # Metadata file written cleanly in out_dir (outside recon_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["num_images"] == 3
    assert meta["layers_replaced"] == [3, 7]
    assert meta["num_steps"] == 0


def test_latent_replacement_pti_steps_and_cache_isolation(tmp_path, monkeypatch):
    prot_root, key_map_path, _ = _setup_protected_and_pool(
        tmp_path, nested_data=False, map_ext=".png", use_backslash=True
    )
    fake_e4e = _FakeE4E()
    fake_g = _FakeGenerator()
    fake_lpips = _FakeLPIPS()

    monkeypatch.setattr(attack, "_load_e4e", lambda _dev: fake_e4e)
    monkeypatch.setattr(attack, "_load_stylegan2", lambda _dev: fake_g)
    monkeypatch.setattr(attack, "_load_lpips", lambda _dev: fake_lpips)

    out_dir = tmp_path / "attack_pti"
    recon_dir = latent_replacement(
        variant="vggface2-subset-inv2",
        protected_dir=str(prot_root),
        key_map=str(key_map_path),
        num_steps=2,
        out_dir=str(out_dir),
    )

    assert Path(recon_dir).is_dir()
    # 3 images * 2 PTI steps = 6 LPIPS calls; 3*(2+1) = 9 synthesis calls
    assert fake_lpips.calls == 6
    assert len(fake_g.recorded_latents) == 9

    # Running again with the same (variant, num_steps) reuses cached latents (no e4e/LPIPS calls)
    e4e_calls_before = fake_e4e.calls
    lpips_calls_before = fake_lpips.calls
    latent_replacement(
        variant="vggface2-subset-inv2",
        protected_dir=str(prot_root),
        key_map=str(key_map_path),
        num_steps=2,
        out_dir=str(out_dir),
    )
    assert fake_e4e.calls == e4e_calls_before
    assert fake_lpips.calls == lpips_calls_before

    # Changing num_steps must NOT reuse the previous cache directory (trap B2)
    latent_replacement(
        variant="vggface2-subset-inv2",
        protected_dir=str(prot_root),
        key_map=str(key_map_path),
        num_steps=0,
        out_dir=str(out_dir),
    )
    assert fake_e4e.calls == e4e_calls_before + 3
    cache_subdirs = sorted(p.name for p in (out_dir / "inv_latents").iterdir())
    assert len(cache_subdirs) == 2
    assert any("steps0" in name for name in cache_subdirs)
    assert any("steps2" in name for name in cache_subdirs)


def test_latent_replacement_errors_on_missing_key_or_bad_args(tmp_path, monkeypatch):
    prot_root, key_map_path, _ = _setup_protected_and_pool(tmp_path)

    # Remove one entry from key_map
    data = json.loads(key_map_path.read_text(encoding="utf-8"))
    data.pop("id02/0003.jpg")
    key_map_path.write_text(json.dumps(data), encoding="utf-8")

    # Models must never even be loaded if key validation fails
    monkeypatch.setattr(
        attack, "_load_stylegan2", lambda _dev: pytest.fail("Should fail before loading G")
    )
    with pytest.raises(KeyError, match="id02/0003.jpg"):
        latent_replacement(
            variant="celebahq-subset-inv0",
            protected_dir=str(prot_root),
            key_map=str(key_map_path),
            num_steps=0,
            out_dir=str(tmp_path / "out_err"),
        )

    with pytest.raises(ValueError, match="num_steps"):
        latent_replacement(
            variant="celebahq-subset-inv0",
            protected_dir=str(prot_root),
            key_map=str(key_map_path),
            num_steps=-1,
            out_dir=str(tmp_path / "out_err"),
        )

    with pytest.raises(ValueError, match="variant"):
        latent_replacement(
            variant="",
            protected_dir=str(prot_root),
            key_map=str(key_map_path),
            num_steps=0,
            out_dir=str(tmp_path / "out_err"),
        )


def test_attack_module_imports_without_clip_or_lpips():
    assert "clip" not in sys.modules
    assert "lpips" not in sys.modules


# ── split_identity_folds & pix2pix architecture tests ─────────────────────────

def test_split_identity_folds_disjoint_balanced_reproducible():
    ids = [f"id_{i:02d}" for i in range(11)]
    folds_a = split_identity_folds(ids, folds=5, seed=42)
    folds_b = split_identity_folds(ids, folds=5, seed=42)
    folds_c = split_identity_folds(ids, folds=5, seed=99)

    assert folds_a == folds_b
    assert folds_a != folds_c
    assert len(folds_a) == 5

    # Pairwise disjoint and complete coverage
    seen: set[str] = set()
    sizes = []
    for f_ids in folds_a:
        f_set = set(f_ids)
        assert seen.isdisjoint(f_set)
        seen.update(f_set)
        sizes.append(len(f_ids))
    assert seen == set(ids)
    assert max(sizes) - min(sizes) <= 1


def test_split_identity_folds_validation_errors():
    with pytest.raises(ValueError, match=">= 2"):
        split_identity_folds(["a", "b", "c"], folds=1)
    with pytest.raises(ValueError, match="Cannot split"):
        split_identity_folds(["a", "b"], folds=3)


@pytest.mark.parametrize("image_size", [32, 64, 256])
def test_pix2pix_models_forward_shapes_including_batch_size_one(image_size):
    gen = _Pix2PixUNetGenerator(image_size=image_size, ngf=8)
    disc = _PatchGANDiscriminator(image_size=image_size, ndf=8)

    # batch_size=1 must work in train mode (InstanceNorm avoids BatchNorm crash)
    gen.train()
    disc.train()
    x = torch.randn(1, 3, image_size, image_size)
    fake = gen(x)
    assert fake.shape == (1, 3, image_size, image_size)
    assert fake.min().item() >= -1.0 and fake.max().item() <= 1.0

    logits = disc(x, fake)
    assert logits.ndim == 4
    assert logits.shape[0] == 1 and logits.shape[1] == 1
    assert logits.shape[2] >= 1 and logits.shape[3] >= 1


# ── train_mapper end-to-end & identity-disjointness tests ─────────────────────

def _setup_paired_datasets(
    tmp_path: Path,
    num_identities: int = 6,
    images_per_id: int = 2,
    *,
    nested_layout: bool = True,
) -> tuple[Path, Path, list[tuple[str, str]]]:
    prot_root = tmp_path / "prot_exp"
    orig_root = tmp_path / "orig_aligned"
    prot_imgs = prot_root / "data" if nested_layout else prot_root
    orig_imgs = orig_root / "train" if nested_layout else orig_root

    expected_keys: list[tuple[str, str]] = []
    for i in range(num_identities):
        id_name = f"person_{i:02d}"
        for j in range(images_per_id):
            stem = f"img_{i:02d}_{j:02d}"
            _write_rgb_jpg(
                prot_imgs / id_name / f"{stem}.jpg",
                ((i * 37) % 256, (j * 80 + 40) % 256, 120),
                size=32,
            )
            _write_rgb_jpg(
                orig_imgs / id_name / f"{stem}.jpg",
                (200, (i * 29) % 256, (j * 60 + 20) % 256),
                size=32,
            )
            expected_keys.append((id_name, stem))
    return prot_root, orig_root, expected_keys


def test_train_mapper_strict_identity_disjointness_per_fold(tmp_path, monkeypatch):
    prot_root, orig_root, expected_keys = _setup_paired_datasets(
        tmp_path, num_identities=6, images_per_id=2, nested_layout=True
    )

    observed_folds: list[tuple[set[str], set[str], list[tuple[str, str]]]] = []
    real_fn = attack._train_and_predict_fold

    def spy_fold(fold_idx, train_pairs, val_pairs, recon_root, device, seed, hp, ckpt_dir):
        train_ids = {p[0] for p in train_pairs}
        val_ids = {p[0] for p in val_pairs}
        val_keys = [(p[0], p[1]) for p in val_pairs]
        observed_folds.append((train_ids, val_ids, val_keys))
        return real_fn(
            fold_idx, train_pairs, val_pairs, recon_root, device, seed, hp, ckpt_dir
        )

    monkeypatch.setattr(attack, "_train_and_predict_fold", spy_fold)

    out_dir = tmp_path / "mapper_out"
    recon_dir_str = train_mapper(
        protected_dir=str(prot_root),
        original_root=str(orig_root),
        out_dir=str(out_dir),
        folds=3,
        seed=42,
        epochs=1,
        batch_size=2,
        image_size=32,
        ngf=8,
        ndf=8,
    )

    assert len(observed_folds) == 3
    all_val_keys: list[tuple[str, str]] = []
    all_val_ids: set[str] = set()

    for train_ids, val_ids, val_keys in observed_folds:
        # Strict zero identity overlap between training and validation
        assert train_ids.isdisjoint(val_ids)
        assert len(train_ids) > 0 and len(val_ids) > 0
        # Validation identities across folds are pairwise disjoint
        assert all_val_ids.isdisjoint(val_ids)
        all_val_ids.update(val_ids)
        all_val_keys.extend(val_keys)

    # Every image reconstructed exactly once out-of-fold
    assert sorted(all_val_keys) == sorted(expected_keys)
    assert all_val_ids == {f"person_{i:02d}" for i in range(6)}

    # Returned directory has pure <dir>/<id>/<stem>.jpg layout for embed_folder
    recon_dir = Path(recon_dir_str)
    assert recon_dir.is_dir()
    subdirs = sorted(p.name for p in recon_dir.iterdir() if p.is_dir())
    assert subdirs == [f"person_{i:02d}" for i in range(6)]
    assert not [p for p in recon_dir.iterdir() if p.is_file()]

    for id_name, stem in expected_keys:
        out_img = recon_dir / id_name / f"{stem}.jpg"
        assert out_img.is_file()
        with Image.open(out_img) as im:
            assert im.mode == "RGB"
            assert im.size == (32, 32)

    # Metadata JSON saved cleanly in out_dir (outside recon_dir)
    meta = json.loads((out_dir / "folds.json").read_text(encoding="utf-8"))
    assert meta["folds"] == 3
    assert meta["num_identities"] == 6
    assert meta["num_images"] == 12
    assert len(meta["fold_identities"]) == 3
    assert len(meta["fold_summaries"]) == 3
    for rec in meta["fold_summaries"]:
        assert np.isfinite(rec["final_g_loss"])
        assert np.isfinite(rec["final_d_loss"])
        assert np.isfinite(rec["final_l1_loss"])


def test_train_mapper_direct_layout_checkpoints_and_errors(tmp_path):
    prot_root, orig_root, _ = _setup_paired_datasets(
        tmp_path, num_identities=4, images_per_id=1, nested_layout=False
    )

    out_dir = tmp_path / "mapper_direct"
    recon_dir_str = train_mapper(
        protected_dir=str(prot_root),
        original_root=str(orig_root),
        out_dir=str(out_dir),
        folds=2,
        seed=7,
        epochs=1,
        batch_size=1,
        image_size=32,
        ngf=8,
        ndf=8,
        save_checkpoints=True,
    )
    assert Path(recon_dir_str).is_dir()
    assert (out_dir / "checkpoints" / "fold_0_generator.pt").is_file()
    assert (out_dir / "checkpoints" / "fold_1_generator.pt").is_file()

    # Unknown hyperparameter must fail loudly
    with pytest.raises(TypeError, match="Unexpected hyperparameter"):
        train_mapper(
            protected_dir=str(prot_root),
            original_root=str(orig_root),
            out_dir=str(tmp_path / "bad_hp"),
            folds=2,
            bogus_arg=123,
        )

    # Too few identities for folds
    with pytest.raises(ValueError, match="Cannot split"):
        train_mapper(
            protected_dir=str(prot_root),
            original_root=str(orig_root),
            out_dir=str(tmp_path / "too_many_folds"),
            folds=5,
            epochs=1,
            image_size=32,
            ngf=8,
            ndf=8,
        )

    # Missing original image pair must raise FileNotFoundError
    (orig_root / "person_03" / "img_03_00.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="Missing 1 matching original"):
        train_mapper(
            protected_dir=str(prot_root),
            original_root=str(orig_root),
            out_dir=str(tmp_path / "missing_orig"),
            folds=2,
            epochs=1,
            image_size=32,
            ngf=8,
            ndf=8,
        )
