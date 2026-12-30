"""Unit tests for ``Source/utils/data.py`` (CPU-only, no weights/network)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import types
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

import utils.data as data_mod
from utils.data import (
    count_images,
    prepare_subset,
    prepare_threshold_set,
    run_inversion,
)


# ── test helpers ──────────────────────────────────────────────────────────────


def _write_rgb(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=color).save(path)


def _install_fake_lib(monkeypatch, face_error_count: int = 0) -> tuple[dict[str, str], dict]:
    """Install fake ``lib``, ``lib.config``, and ``lib.aligner`` (no ``clip``/SFD)."""
    fake_lib = types.ModuleType("lib")
    fake_lib.__path__ = []
    fake_config = types.ModuleType("lib.config")
    fake_config.DATASETS = {
        "celebahq": "datasets/celebahq",
        "vggface2": "datasets/vggface2",
    }
    fake_lib.config = fake_config

    aligner_stats = {"inits": 0, "align_calls": 0, "output_sizes": []}
    fake_aligner_mod = types.ModuleType("lib.aligner")

    class FakeFaceAligner:
        def __init__(self, device="cuda", output_size=256):
            self.device = device
            self.output_size = output_size
            self._errors_logged = 0
            aligner_stats["inits"] += 1
            aligner_stats["output_sizes"].append(output_size)

        def align_face(
            self,
            image_file: str,
            alignment_errors_file: str | None = None,
            face_detection_errors_file: str | None = None,
        ) -> np.ndarray:
            aligner_stats["align_calls"] += 1
            if face_detection_errors_file and self._errors_logged < face_error_count:
                os.makedirs(os.path.dirname(face_detection_errors_file) or ".", exist_ok=True)
                with open(face_detection_errors_file, "a", encoding="utf-8") as f:
                    f.write(f"{image_file}: no face detected\n")
                self._errors_logged += 1
            # Return distinct RGB uint8 array of shape (output_size, output_size, 3)
            out = np.zeros((self.output_size, self.output_size, 3), dtype=np.uint8)
            out[:, :, 1] = 180
            return out

    fake_aligner_mod.FaceAligner = FakeFaceAligner
    fake_lib.aligner = fake_aligner_mod

    monkeypatch.setitem(sys.modules, "lib", fake_lib)
    monkeypatch.setitem(sys.modules, "lib.config", fake_config)
    monkeypatch.setitem(sys.modules, "lib.aligner", fake_aligner_mod)
    return fake_config.DATASETS, aligner_stats


def _make_fake_celebahq_archive(
    tmp_path: Path,
    n_full_ids: int = 14,
    full_imgs_per_id: int = 15,
    n_non_full_ids: int = 8,
    non_full_imgs_per_id: int = 6,
) -> Path:
    """Create a synthetic CelebAMask-HQ.zip + identity_CelebA.txt (no network).

    Contains ``n_full_ids`` identities with ``>= 15`` images (eligible for
    ``--split paper``) and ``n_non_full_ids`` identities with ``< 15`` images
    (excluded from ``full``, available for the threshold set).
    """
    datasets_dir = tmp_path / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    zip_path = datasets_dir / "CelebAMask-HQ.zip"

    mapping_lines = ["idx orig_idx orig_file"]
    identity_lines = []

    idx = 0
    tmp_img = tmp_path / "_tmp.jpg"
    with zipfile.ZipFile(zip_path, "w") as zf:
        id_specs = (
            [(i, full_imgs_per_id) for i in range(1, n_full_ids + 1)]
            + [
                (1000 + i, non_full_imgs_per_id)
                for i in range(1, n_non_full_ids + 1)
            ]
        )
        for id_num, n_imgs in id_specs:
            for j in range(n_imgs):
                orig_file = f"{idx + 1:06d}.jpg"
                mapping_lines.append(f"{idx} {idx} {orig_file}")
                identity_lines.append(f"{orig_file} {id_num}")
                _write_rgb(tmp_img, ((id_num * 17) % 256, (j * 13) % 256, 80))
                zf.write(tmp_img, f"CelebAMask-HQ/CelebA-HQ-img/{idx}.jpg")
                idx += 1

        zf.writestr(
            "CelebAMask-HQ/CelebA-HQ-to-CelebA-mapping.txt",
            "\n".join(mapping_lines) + "\n",
        )
        zf.writestr(
            "CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt",
            "0\nMale\n",
        )

    # Pre-populate identity_CelebA.txt in both scope output dirs so prepare_dataset
    # skips downloading from Google Drive/GitHub.
    for scope in ("subset", "full"):
        anno_dir = datasets_dir / f"celebahq-{scope}" / "annotations"
        anno_dir.mkdir(parents=True, exist_ok=True)
        (anno_dir / "identity_CelebA.txt").write_text(
            "\n".join(identity_lines) + "\n", encoding="utf-8"
        )

    return zip_path


def _make_fake_vggface2_raw(tmp_path: Path, n_ids: int = 25, imgs_per_id: int = 8) -> Path:
    """Create a synthetic extracted VGGFace2 directory under datasets/vggface2_raw."""
    raw_root = tmp_path / "datasets" / "vggface2_raw"
    for i in range(1, n_ids + 1):
        id_name = f"n{i:06d}"
        for j in range(imgs_per_id):
            ext = ".png" if (i == n_ids and j == 0) else ".jpg"
            _write_rgb(
                raw_root / id_name / f"img_{j:02d}{ext}",
                ((i * 19) % 256, (j * 29) % 256, 120),
            )
    return raw_root


def _install_fake_invert(
    monkeypatch,
    log_face_errors: int = 0,
    fail_on_init: bool = False,
    fail_on_run: bool = False,
    skip_latent_for: str | None = None,
) -> list:
    """Install a fake ``invert.PivotTuningInversion`` that mimics ``Source/invert.py``."""
    calls = []
    fake_invert = types.ModuleType("invert")

    class FakePivotTuningInversion:
        def __init__(self, opts):
            if fail_on_init:
                raise RuntimeError("mock init failure")
            self.opts = opts
            self.out_dir = os.path.join("datasets", "inv_pivot", opts.dataset)
            self.align_dir = os.path.join(self.out_dir, "aligned")
            self.recon_dir = os.path.join(self.out_dir, "reconstructed")
            self.lat_dir = os.path.join(self.out_dir, "latents")
            for d in (self.align_dir, self.recon_dir, self.lat_dir):
                os.makedirs(d, exist_ok=True)
            calls.append(opts)

        def run(self):
            if fail_on_run:
                raise RuntimeError("mock run failure")
            train_dir = Path(self.opts.dataset_root) / "train"
            err_written = 0
            for id_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
                for img_path in sorted(id_dir.iterdir()):
                    if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                        continue
                    stem = img_path.stem
                    lat_path = Path(self.lat_dir) / f"{stem}.pt"
                    if lat_path.exists():
                        continue
                    _write_rgb(
                        Path(self.align_dir) / f"{stem}_aligned.jpg",
                        color=(10, 200, 30),
                        size=(64, 64),
                    )
                    _write_rgb(
                        Path(self.recon_dir) / f"{stem}_recon.jpg",
                        color=(30, 10, 200),
                        size=(64, 64),
                    )
                    if stem != skip_latent_for:
                        torch.save(
                            torch.full((18, 512), float(self.opts.num_steps)),
                            lat_path,
                        )
                    if err_written < log_face_errors:
                        with open(
                            Path(self.out_dir) / "face_detection_errors.txt",
                            "a",
                            encoding="utf-8",
                        ) as f:
                            f.write(f"{img_path}: no face detected\n")
                        err_written += 1

    fake_invert.PivotTuningInversion = FakePivotTuningInversion
    monkeypatch.setitem(sys.modules, "invert", fake_invert)
    return calls


# ── import safety & expected counts table ─────────────────────────────────────


def test_import_does_not_load_heavy_modules():
    for forbidden in ("clip", "lpips", "face_alignment", "facenet_pytorch"):
        assert forbidden not in sys.modules
    assert hasattr(data_mod, "prepare_subset")
    assert hasattr(data_mod, "prepare_threshold_set")
    assert hasattr(data_mod, "run_inversion")
    assert hasattr(data_mod, "count_images")


def test_default_expected_subset_counts_match_spec():
    assert data_mod._EXPECTED_SUBSET_COUNTS == {
        ("celebahq", "full"): {"num_identities": 307, "num_images": 1215},
        ("celebahq", "subset"): {"num_identities": 10, "num_images": None},
        ("vggface2", "full"): {"num_identities": 300, "num_images": 1500},
        ("vggface2", "subset"): {"num_identities": 10, "num_images": 50},
    }


# ── prepare_subset ────────────────────────────────────────────────────────────


def test_prepare_subset_rejects_invalid_args():
    with pytest.raises(ValueError, match="Unsupported dataset"):
        prepare_subset("lfw", "subset")
    with pytest.raises(ValueError, match="Unsupported scope"):
        prepare_subset("celebahq", "mini")


def test_prepare_subset_celebahq_keeps_raw_extract(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _make_fake_celebahq_archive(
        tmp_path, n_full_ids=14, full_imgs_per_id=15, n_non_full_ids=4, non_full_imgs_per_id=5
    )

    sub_root = prepare_subset("celebahq", "subset")
    assert Path(sub_root) == Path("datasets/celebahq-subset")
    stats = count_images(sub_root)
    # 10 identities, each keeping last 20% of 15 images (3 images each) = 30
    assert stats["num_identities"] == 10
    assert stats["num_images"] == 30

    # _raw_extract must still exist and hold all 14*15 + 4*5 = 230 images (copied, not moved)
    raw_imgs = list(
        (Path(sub_root) / "_raw_extract" / "CelebAMask-HQ" / "CelebA-HQ-img").glob("*.jpg")
    )
    assert len(raw_imgs) == 230

    # Monkeypatch expected full counts for synthetic mini-dataset
    monkeypatch.setitem(
        data_mod._EXPECTED_SUBSET_COUNTS,
        ("celebahq", "full"),
        {"num_identities": 14, "num_images": 42},
    )
    full_root = prepare_subset("celebahq", "full")
    full_stats = count_images(full_root)
    assert full_stats["num_identities"] == 14
    assert full_stats["num_images"] == 42


def test_prepare_subset_vggface2_subset_and_rerun(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _make_fake_vggface2_raw(tmp_path, n_ids=15, imgs_per_id=8)

    sub_root = prepare_subset("vggface2", "subset")
    assert Path(sub_root) == Path("datasets/vggface2-subset")
    stats = count_images(sub_root)
    assert stats["num_identities"] == 10
    assert stats["num_images"] == 50

    # Raw source must remain untouched (copied, not moved)
    raw_count = sum(1 for _ in (tmp_path / "datasets" / "vggface2_raw").rglob("*.*"))
    assert raw_count == 15 * 8

    # Re-running subset must still work cleanly from raw source (not in-place from train/)
    sub_root_2 = prepare_subset("vggface2", "subset")
    assert count_images(sub_root_2)["num_images"] == 50


def test_prepare_subset_vggface2_full_passes_paper_args(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_call_main(module_name, argv):
        captured["module"] = module_name
        captured["argv"] = list(argv)

    monkeypatch.setattr(data_mod, "call_main", fake_call_main)
    monkeypatch.setattr(
        data_mod,
        "count_images",
        lambda root: {"num_identities": 300, "num_images": 1500},
    )
    out = prepare_subset("vggface2", "full")
    assert out == os.path.join("datasets", "vggface2-full")
    assert captured["module"] == "scripts.prepare_dataset"
    argv = captured["argv"]
    assert "--copy" in argv
    assert "--keep-extracted" in argv
    assert argv[argv.index("--max-identities") + 1] == "300"
    assert argv[argv.index("--total-images") + 1] == "1500"
    assert argv[argv.index("--seed") + 1] == "42"


def test_prepare_subset_raises_on_count_mismatch(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    # CelebA-HQ full expects 307/1215 by default; synthetic archive only has 14/42.
    _make_fake_celebahq_archive(
        tmp_path, n_full_ids=14, full_imgs_per_id=15, n_non_full_ids=2, non_full_imgs_per_id=5
    )
    with pytest.raises(RuntimeError, match=r"expected 307, got 14.*expected 1215, got 42"):
        prepare_subset("celebahq", "full")

    # VGGFace2 subset expects 10/50 by default; synthetic raw dir only has 5 IDs x 4 imgs = 20.
    _make_fake_vggface2_raw(tmp_path, n_ids=5, imgs_per_id=4)
    with pytest.raises(RuntimeError, match=r"expected 10, got 5.*expected 50, got 20"):
        prepare_subset("vggface2", "subset")


# ── prepare_threshold_set ─────────────────────────────────────────────────────


def test_prepare_threshold_set_celebahq_excludes_full_even_from_subset(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _, aligner_stats = _install_fake_lib(monkeypatch, face_error_count=2)
    _make_fake_celebahq_archive(
        tmp_path, n_full_ids=14, full_imgs_per_id=15, n_non_full_ids=8, non_full_imgs_per_id=6
    )
    monkeypatch.setitem(
        data_mod._EXPECTED_SUBSET_COUNTS,
        ("celebahq", "full"),
        {"num_identities": 14, "num_images": 42},
    )

    sub_root = prepare_subset("celebahq", "subset")
    full_root = prepare_subset("celebahq", "full")
    subset_ids = set(os.listdir(Path(sub_root) / "train"))
    full_ids = set(os.listdir(Path(full_root) / "train"))
    assert len(subset_ids) == 10
    assert len(full_ids) == 14
    assert subset_ids < full_ids  # 4 full IDs are NOT in subset_ids

    # Pass ONLY subset_ids plus one extra non-full ID ("1001")
    thresh_root = prepare_threshold_set(
        "celebahq", exclude_ids=subset_ids | {"1001"}, n_images=21, seed=42
    )
    thresh_path = Path(thresh_root)
    assert thresh_path.is_dir()
    assert "threshold-aligned-" in thresh_path.name

    thresh_ids = {p.name for p in thresh_path.iterdir() if p.is_dir()}
    # Must exclude ALL 14 full IDs (even the 4 not in subset_ids) AND extra "1001"
    assert thresh_ids.isdisjoint(full_ids)
    assert thresh_ids.isdisjoint(subset_ids)
    assert "1001" not in thresh_ids
    # 7 remaining non-full IDs, 21 images balanced -> 3 per identity
    assert len(thresh_ids) == 7

    stats = count_images(thresh_root)
    assert stats["num_identities"] == 7
    assert stats["num_images"] == 21
    assert stats["min_images_per_identity"] == 3
    assert stats["max_images_per_identity"] == 3
    assert stats["face_detection_errors"] == 2

    # Direct <out>/<id>/<stem>.jpg layout and 256x256 aligned via FaceAligner
    assert not (thresh_path / "train").exists()
    jpgs = list(thresh_path.rglob("*.jpg"))
    assert len(jpgs) == 21
    with Image.open(jpgs[0]) as im:
        assert im.size == (256, 256)
    assert aligner_stats["inits"] == 1
    assert aligner_stats["align_calls"] == 21
    assert aligner_stats["output_sizes"] == [256]
    assert (thresh_path / "threshold_meta.json").is_file()


def test_prepare_threshold_set_vggface2_excludes_full_even_from_subset_and_seeded(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    _install_fake_lib(monkeypatch)
    _make_fake_vggface2_raw(tmp_path, n_ids=25, imgs_per_id=8)

    monkeypatch.setitem(
        data_mod._EXPECTED_SUBSET_COUNTS,
        ("vggface2", "full"),
        {"num_identities": 15, "num_images": 75},
    )

    sub_root = prepare_subset("vggface2", "subset")
    full_root = prepare_subset("vggface2", "full")
    subset_ids = set(os.listdir(Path(sub_root) / "train"))
    full_ids = set(os.listdir(Path(full_root) / "train"))
    assert len(subset_ids) == 10
    assert len(full_ids) == 15
    assert subset_ids < full_ids  # 5 full IDs are NOT in subset_ids

    # Pass ONLY subset_ids; all 15 full_ids must still be excluded
    t1 = prepare_threshold_set("vggface2", exclude_ids=subset_ids, n_images=20, seed=42)
    t2 = prepare_threshold_set("vggface2", exclude_ids=full_ids, n_images=20, seed=42)
    t3 = prepare_threshold_set("vggface2", exclude_ids=subset_ids, n_images=20, seed=99)

    def _rel_files(root: str) -> set[str]:
        p = Path(root)
        return {str(f.relative_to(p)) for f in p.rglob("*.jpg")}

    files_1 = _rel_files(t1)
    files_2 = _rel_files(t2)
    files_3 = _rel_files(t3)

    # Since subset_ids is a subset of full_ids, effective exclusion is identical -> same dir & files
    assert t1 == t2
    assert len(files_1) == 20
    assert files_1 == files_2
    assert files_1 != files_3

    thresh_ids = {p.name for p in Path(t1).iterdir() if p.is_dir()}
    assert thresh_ids.isdisjoint(full_ids)
    assert thresh_ids.isdisjoint(subset_ids)
    # 10 remaining non-full IDs, 20 images -> 2 per ID
    stats = count_images(t1)
    assert stats["num_identities"] == 10
    assert stats["min_images_per_identity"] == 2
    assert stats["max_images_per_identity"] == 2


def test_prepare_threshold_set_cache_reuse_and_rebuild(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _, aligner_stats = _install_fake_lib(monkeypatch, face_error_count=1)
    _make_fake_vggface2_raw(tmp_path, n_ids=20, imgs_per_id=6)
    monkeypatch.setitem(
        data_mod._EXPECTED_SUBSET_COUNTS,
        ("vggface2", "full"),
        {"num_identities": 12, "num_images": 60},
    )

    # 1st call builds aligned threshold set
    out1 = prepare_threshold_set("vggface2", exclude_ids=set(), n_images=16, seed=42)
    assert aligner_stats["inits"] == 1
    assert aligner_stats["align_calls"] == 16
    assert count_images(out1)["face_detection_errors"] == 1

    # 2nd call with same args must hit cache without constructing FaceAligner
    out2 = prepare_threshold_set("vggface2", exclude_ids=set(), n_images=16, seed=42)
    assert out2 == out1
    assert aligner_stats["inits"] == 1
    assert aligner_stats["align_calls"] == 16

    # Delete one aligned image -> cache invalid, must rebuild completely
    first_jpg = sorted(Path(out1).rglob("*.jpg"))[0]
    first_jpg.unlink()
    out3 = prepare_threshold_set("vggface2", exclude_ids=set(), n_images=16, seed=42)
    assert out3 == out1
    assert aligner_stats["inits"] == 2
    assert aligner_stats["align_calls"] == 32
    assert first_jpg.is_file()
    assert count_images(out3)["num_images"] == 16
    assert count_images(out3)["face_detection_errors"] == 1

    # Corrupt threshold_meta.json -> cache invalid, must rebuild
    meta_path = Path(out1) / "threshold_meta.json"
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_data["output_size"] = 128
    meta_path.write_text(json.dumps(meta_data), encoding="utf-8")

    out4 = prepare_threshold_set("vggface2", exclude_ids=set(), n_images=16, seed=42)
    assert out4 == out1
    assert aligner_stats["inits"] == 3
    assert aligner_stats["align_calls"] == 48
    assert json.loads(meta_path.read_text(encoding="utf-8"))["output_size"] == 256


def test_prepare_threshold_set_errors(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValueError, match="Unsupported dataset"):
        prepare_threshold_set("unknown", set(), 10)
    with pytest.raises(ValueError, match="positive integer"):
        prepare_threshold_set("celebahq", set(), 0)
    with pytest.raises(FileNotFoundError):
        prepare_threshold_set("celebahq", set(), 10)

    # With 5 IDs total and full taking 300 (min(5, 300) = 5), 0 images remain
    _make_fake_vggface2_raw(tmp_path, n_ids=5, imgs_per_id=2)
    with pytest.raises(ValueError, match="only 0 images remain"):
        prepare_threshold_set("vggface2", exclude_ids=set(), n_images=4)


# ── run_inversion ─────────────────────────────────────────────────────────────


def _make_raw_dataset(root: Path) -> None:
    _write_rgb(root / "train" / "id_a" / "0001.jpg", color=(250, 0, 0), size=(40, 40))
    _write_rgb(root / "train" / "id_a" / "0002.png", color=(250, 0, 0), size=(40, 40))
    _write_rgb(root / "train" / "id_b" / "0003.jpg", color=(0, 0, 250), size=(40, 40))


def test_run_inversion_preserves_id_and_stem_and_registers(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    datasets_reg, _ = _install_fake_lib(monkeypatch)
    calls = _install_fake_invert(monkeypatch, log_face_errors=1)

    raw_root = tmp_path / "datasets" / "celebahq-subset"
    _make_raw_dataset(raw_root)

    aligned_root = run_inversion("celebahq-subset-inv0", str(raw_root), num_steps=0)
    assert aligned_root == os.path.join("datasets", "aligned", "celebahq-subset-inv0")
    assert len(calls) == 1
    assert calls[0].dataset == "celebahq-subset-inv0"
    assert calls[0].num_steps == 0
    assert calls[0].dataset_root == str(raw_root)

    # Registered in lib.config.DATASETS pointing to aligned root (traps B3 & B7)
    assert datasets_reg["celebahq-subset-inv0"] == aligned_root

    # Exact (id, stem) preservation with .jpg extension
    aligned_train = Path(aligned_root) / "train"
    found = sorted(
        (p.parent.name, p.stem, p.suffix)
        for p in aligned_train.rglob("*")
        if p.is_file()
    )
    assert found == [
        ("id_a", "0001", ".jpg"),
        ("id_a", "0002", ".jpg"),
        ("id_b", "0003", ".jpg"),
    ]

    # Verify files came from aligned/<stem>_aligned.jpg (64x64) rather than raw (40x40)
    with Image.open(aligned_train / "id_a" / "0001.jpg") as im:
        assert im.size == (64, 64)

    # Error log propagated and counted
    stats = count_images(aligned_root)
    assert stats["num_identities"] == 2
    assert stats["num_images"] == 3
    assert stats["face_detection_errors"] == 1
    assert stats["alignment_errors"] == 0


def test_run_inversion_does_not_register_variant_on_failure(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    datasets_reg, _ = _install_fake_lib(monkeypatch)

    raw_root = tmp_path / "datasets" / "celebahq-subset"
    _make_raw_dataset(raw_root)

    # Failure during PivotTuningInversion.__init__
    _install_fake_invert(monkeypatch, fail_on_init=True)
    with pytest.raises(RuntimeError, match="mock init failure"):
        run_inversion("fail-init-inv0", str(raw_root), num_steps=0)
    assert "fail-init-inv0" not in datasets_reg

    # Failure during PivotTuningInversion.run()
    _install_fake_invert(monkeypatch, fail_on_run=True)
    with pytest.raises(RuntimeError, match="mock run failure"):
        run_inversion("fail-run-inv0", str(raw_root), num_steps=0)
    assert "fail-run-inv0" not in datasets_reg

    # Incomplete inversion output (missing a latent .pt file)
    _install_fake_invert(monkeypatch, skip_latent_for="0002")
    with pytest.raises(FileNotFoundError, match="Latent file missing"):
        run_inversion("fail-missing-lat-inv0", str(raw_root), num_steps=0)
    assert "fail-missing-lat-inv0" not in datasets_reg


def test_run_inversion_separate_latent_dirs_for_different_steps(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_fake_lib(monkeypatch)
    _install_fake_invert(monkeypatch)

    raw_root = tmp_path / "datasets" / "celebahq-subset"
    _make_raw_dataset(raw_root)

    aligned_0 = run_inversion("celebahq-subset-inv0", str(raw_root), num_steps=0)
    aligned_150 = run_inversion("celebahq-subset-inv150", str(raw_root), num_steps=150)

    assert aligned_0 != aligned_150

    lat_dir_0 = Path("datasets/inv_pivot/celebahq-subset-inv0/latents")
    lat_dir_150 = Path("datasets/inv_pivot/celebahq-subset-inv150/latents")
    assert lat_dir_0.resolve() != lat_dir_150.resolve()

    lat_0 = torch.load(lat_dir_0 / "0001.pt", weights_only=True)
    lat_150 = torch.load(lat_dir_150 / "0001.pt", weights_only=True)
    assert torch.all(lat_0 == 0.0)
    assert torch.all(lat_150 == 150.0)


def test_run_inversion_blocks_trap_b2_and_b3_misuse(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_fake_lib(monkeypatch)
    calls = _install_fake_invert(monkeypatch)

    raw_root = tmp_path / "datasets" / "celebahq-subset"
    _make_raw_dataset(raw_root)

    # Conflicting variant suffix vs num_steps
    with pytest.raises(ValueError, match="conflicts with num_steps"):
        run_inversion("celebahq-subset-inv0", str(raw_root), num_steps=150)

    # Reusing same non-suffixed variant with different num_steps is blocked (trap B2)
    aligned_root = run_inversion("custom-variant", str(raw_root), num_steps=0)
    with pytest.raises(ValueError, match="cannot reuse for num_steps=150"):
        run_inversion("custom-variant", str(raw_root), num_steps=150)

    # Passing an already-aligned root back into run_inversion is blocked (trap B3)
    with pytest.raises(ValueError, match="already an aligned dataset root"):
        run_inversion("celebahq-subset-inv150", aligned_root, num_steps=150)

    # Calling again with identical (variant, raw_root, num_steps) skips re-running PTI
    assert len(calls) == 1
    aligned_again = run_inversion("custom-variant", str(raw_root), num_steps=0)
    assert aligned_again == aligned_root
    assert len(calls) == 1


def test_run_inversion_rejects_duplicate_stems(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    _install_fake_lib(monkeypatch)

    raw_root = tmp_path / "datasets" / "dup"
    _write_rgb(raw_root / "train" / "id_a" / "0001.jpg", color=(10, 10, 10))
    _write_rgb(raw_root / "train" / "id_b" / "0001.jpg", color=(20, 20, 20))

    with pytest.raises(ValueError, match="Duplicate image stem '0001'"):
        run_inversion("dup-subset-inv0", str(raw_root), num_steps=0)


# ── count_images ──────────────────────────────────────────────────────────────


def test_count_images_layouts_and_error_logs(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    # Layout 1: <root>/train/<id>/*.jpg (with non-train sibling dirs ignored)
    root_train = tmp_path / "datasets" / "aligned" / "var-x"
    _write_rgb(root_train / "train" / "p1" / "1.jpg", color=(1, 2, 3))
    _write_rgb(root_train / "train" / "p1" / "2.jpg", color=(1, 2, 3))
    _write_rgb(root_train / "train" / "p2" / "3.png", color=(1, 2, 3))
    (root_train / "annotations").mkdir(parents=True, exist_ok=True)
    _write_rgb(root_train / "annotations" / "ignored.jpg", color=(1, 2, 3))

    # Fallback lookup in datasets/inv_pivot/<variant>/
    inv_dir = tmp_path / "datasets" / "inv_pivot" / "var-x"
    inv_dir.mkdir(parents=True, exist_ok=True)
    (inv_dir / "face_detection_errors.txt").write_text(
        "a.jpg: no face detected\na.jpg: no face detected\nb.jpg: no face detected\n",
        encoding="utf-8",
    )
    (inv_dir / "alignment_errors.txt").write_text(
        "c.jpg: alignment error — degenerate\n",
        encoding="utf-8",
    )

    stats = count_images(str(root_train))
    assert stats == {
        "num_identities": 2,
        "num_images": 3,
        "face_detection_errors": 2,
        "alignment_errors": 1,
        "min_images_per_identity": 1,
        "max_images_per_identity": 2,
    }

    # Layout 2: flat <root>/<id>/*.jpg
    flat_root = tmp_path / "protected"
    _write_rgb(flat_root / "p1" / "1.jpg", color=(1, 2, 3))
    assert count_images(str(flat_root))["num_identities"] == 1
    assert count_images(str(flat_root))["num_images"] == 1

    # Missing / non-directory paths
    with pytest.raises(FileNotFoundError):
        count_images(str(tmp_path / "does_not_exist"))
    not_a_dir = tmp_path / "file.txt"
    not_a_dir.write_text("hi", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        count_images(str(not_a_dir))
