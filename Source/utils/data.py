"""Dataset preparation, GAN inversion wrapper, and dataset counting utilities.

Wraps ``scripts/prepare_dataset.py`` and ``invert.py`` for FaceAnonyMixer
reproduction experiments (Section 4.1 of arXiv:2508.05636v1). Handles original
code traps B2 (per-variant inversion directories), B3 (rebuilding an aligned
dataset root without double-aligning), and B7 (dynamic dataset registration).

Trap codes are listed in ``notebooks/experiment_plan.md``, Appendix A.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import os.path as osp
import random
import re
import shutil
from typing import Iterable

from utils.common import call_main, register_dataset

_IMAGE_EXTS = (".jpg", ".jpeg", ".png")
_SUPPORTED_DATASETS = ("celebahq", "vggface2")
_SUPPORTED_SCOPES = ("subset", "full")
_VARIANT_INV_RE = re.compile(r"-inv(\d+)$")

_CELEBAHQ_FULL_MIN_IMAGES = 15
_VGGFACE2_PAPER_SEED = 42
_THRESHOLD_ALIGN_SIZE = 256

# Expected counts after prepare_subset(dataset, scope) for FaceAnonyMixer Sec. 4.1.
# Kept at module level so unit tests with synthetic mini-datasets can monkeypatch it.
_EXPECTED_SUBSET_COUNTS: dict[tuple[str, str], dict[str, int | None]] = {
    ("celebahq", "full"): {"num_identities": 307, "num_images": 1215},
    ("celebahq", "subset"): {"num_identities": 10, "num_images": None},
    ("vggface2", "full"): {"num_identities": 300, "num_images": 1500},
    ("vggface2", "subset"): {"num_identities": 10, "num_images": 50},
}


# ── internal helpers ──────────────────────────────────────────────────────────


def _is_image_file(name: str) -> bool:
    return name.lower().endswith(_IMAGE_EXTS)


def _validate_dataset(dataset: str) -> str:
    if dataset not in _SUPPORTED_DATASETS:
        raise ValueError(
            f"Unsupported dataset {dataset!r}; expected one of {_SUPPORTED_DATASETS}."
        )
    return dataset


def _validate_scope(scope: str) -> str:
    if scope not in _SUPPORTED_SCOPES:
        raise ValueError(
            f"Unsupported scope {scope!r}; expected one of {_SUPPORTED_SCOPES}."
        )
    return scope


def _find_vggface2_raw_parent(datasets_dir: str = "datasets") -> str | None:
    """Locate an existing extracted VGGFace2 directory containing ``nXXXXXX/`` IDs."""
    from scripts.prepare_dataset import _find_identity_parent

    candidates = [
        osp.join(datasets_dir, "vggface2-full", "_raw_extract"),
        osp.join(datasets_dir, "vggface2-subset", "_raw_extract"),
        osp.join(datasets_dir, "vggface2", "_raw_extract"),
        osp.join(datasets_dir, "vggface2_raw"),
    ]
    if osp.isdir(datasets_dir):
        for entry in sorted(os.listdir(datasets_dir)):
            if entry.startswith("vggface2"):
                raw_dir = osp.join(datasets_dir, entry, "_raw_extract")
                if raw_dir not in candidates:
                    candidates.append(raw_dir)

    for cand in candidates:
        if osp.isdir(cand):
            try:
                return _find_identity_parent(cand)
            except FileNotFoundError:
                continue
    return None


def _find_celebahq_raw_sources(
    datasets_dir: str = "datasets",
) -> tuple[str, str, str]:
    """Return ``(img_dir, mapping_path, identity_path)`` for extracted CelebA-HQ."""
    candidates = [
        osp.join(datasets_dir, "celebahq-full"),
        osp.join(datasets_dir, "celebahq-subset"),
        osp.join(datasets_dir, "celebahq"),
    ]
    if osp.isdir(datasets_dir):
        for entry in sorted(os.listdir(datasets_dir)):
            if entry.startswith("celebahq"):
                base = osp.join(datasets_dir, entry)
                if base not in candidates:
                    candidates.append(base)

    for base in candidates:
        raw_root = osp.join(base, "_raw_extract", "CelebAMask-HQ")
        img_dir = osp.join(raw_root, "CelebA-HQ-img")
        if not osp.isdir(img_dir):
            continue

        anno_dir = osp.join(base, "annotations")
        mapping_path = osp.join(anno_dir, "CelebA-HQ-to-CelebA-mapping.txt")
        if not osp.isfile(mapping_path):
            mapping_path = osp.join(raw_root, "CelebA-HQ-to-CelebA-mapping.txt")
        identity_path = osp.join(anno_dir, "identity_CelebA.txt")

        if osp.isfile(mapping_path) and osp.isfile(identity_path):
            return img_dir, mapping_path, identity_path

    raise FileNotFoundError(
        "Could not locate extracted CelebA-HQ images and annotations under "
        f"'{datasets_dir}/celebahq*/_raw_extract'. Run prepare_subset('celebahq', ...) first."
    )


def _load_celebahq_all_identities() -> tuple[dict[str, list[str]], set[str]]:
    """Return ``(all_id_to_paths, full_split_ids)`` matching ``prepare_dataset.py --split paper``."""
    from scripts.prepare_dataset import load_hq_to_orig_mapping, load_orig_to_identity

    img_dir, mapping_path, identity_path = _find_celebahq_raw_sources()
    hq_to_orig = load_hq_to_orig_mapping(mapping_path)
    orig_to_id = load_orig_to_identity(identity_path)

    img_files = sorted(
        (f for f in os.listdir(img_dir) if _is_image_file(f)),
        key=lambda x: (
            (0, int(osp.splitext(x)[0]))
            if osp.splitext(x)[0].isdigit()
            else (1, x)
        ),
    )

    id_to_paths: dict[str, list[str]] = {}
    for fname in img_files:
        orig_file = hq_to_orig.get(fname)
        identity_id = orig_to_id.get(orig_file) if orig_file else None
        if not identity_id:
            continue
        id_to_paths.setdefault(identity_id, []).append(osp.join(img_dir, fname))

    # Matches prepare_dataset.py --split paper: identities with >= 15 images
    full_ids = {
        id_name
        for id_name, paths in id_to_paths.items()
        if len(paths) >= _CELEBAHQ_FULL_MIN_IMAGES
    }
    return id_to_paths, full_ids


def _load_vggface2_all_identities() -> tuple[dict[str, list[str]], set[str]]:
    """Return ``(all_id_to_paths, full_split_ids)`` matching ``prepare_dataset.py --split paper``."""
    src_parent = _find_vggface2_raw_parent()
    if src_parent is None:
        raise FileNotFoundError(
            "Could not locate extracted VGGFace2 identity folders under "
            "'datasets/vggface2*/_raw_extract'. Run prepare_subset('vggface2', ...) first."
        )

    id_folders = sorted(
        d for d in os.listdir(src_parent) if osp.isdir(osp.join(src_parent, d))
    )

    id_to_paths: dict[str, list[str]] = {}
    eligible_ids: list[str] = []
    for id_name in id_folders:
        id_dir = osp.join(src_parent, id_name)
        imgs = sorted(
            osp.join(id_dir, f) for f in os.listdir(id_dir) if _is_image_file(f)
        )
        if imgs:
            id_to_paths[id_name] = imgs
            eligible_ids.append(id_name)

    # Matches prepare_dataset.py --split paper: shuffle eligible with seed=42, take first num_ids (300)
    full_cap = _EXPECTED_SUBSET_COUNTS[("vggface2", "full")]["num_identities"]
    num_ids = len(eligible_ids) if full_cap is None else min(len(eligible_ids), full_cap)
    rng = random.Random(_VGGFACE2_PAPER_SEED)
    shuffled = list(eligible_ids)
    rng.shuffle(shuffled)
    full_ids = set(shuffled[:num_ids])
    return id_to_paths, full_ids


def _balanced_sample(
    candidates: dict[str, list[str]], n_images: int, seed: int
) -> list[tuple[str, str]]:
    """Sample ``n_images`` ``(identity_id, image_path)`` pairs balanced across IDs."""
    total_available = sum(len(paths) for paths in candidates.values())
    if total_available < n_images:
        raise ValueError(
            f"Requested {n_images} images for threshold set, but only "
            f"{total_available} images remain after excluding test and full-split identities."
        )

    rng = random.Random(seed)
    id_order = sorted(candidates.keys())
    rng.shuffle(id_order)

    queues: dict[str, list[str]] = {}
    for id_name in id_order:
        imgs = list(candidates[id_name])
        rng.shuffle(imgs)
        queues[id_name] = imgs

    selected: list[tuple[str, str]] = []
    active_ids = list(id_order)
    while len(selected) < n_images and active_ids:
        next_active: list[str] = []
        for id_name in active_ids:
            if len(selected) >= n_images:
                break
            q = queues[id_name]
            if q:
                selected.append((id_name, q.pop()))
                if q:
                    next_active.append(id_name)
        active_ids = next_active

    return selected


def _plan_threshold_outputs(
    selected: list[tuple[str, str]],
) -> list[tuple[str, str, str]]:
    """Assign unique relative ``<id>/<stem>.jpg`` targets for selected images."""
    used_rel: set[str] = set()
    planned: list[tuple[str, str, str]] = []
    for id_name, src_path in selected:
        stem = osp.splitext(osp.basename(src_path))[0]
        rel = f"{id_name}/{stem}.jpg"
        suffix = 1
        while rel in used_rel:
            rel = f"{id_name}/{stem}_{suffix}.jpg"
            suffix += 1
        used_rel.add(rel)
        planned.append((id_name, src_path, rel))
    return planned


def _is_threshold_cache_valid(
    out_dir: str, meta_path: str, expected_meta: dict
) -> bool:
    """Return True if ``out_dir`` has matching meta and every expected aligned file."""
    if not osp.isdir(out_dir) or not osp.isfile(meta_path):
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            existing_meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    if existing_meta != expected_meta:
        return False

    expected_files: list[str] = expected_meta["files"]
    for rel in expected_files:
        fpath = osp.join(out_dir, *rel.split("/"))
        if not osp.isfile(fpath) or osp.getsize(fpath) == 0:
            return False

    stats = count_images(out_dir)
    return stats["num_images"] == len(expected_files)


def _scan_train_images(raw_root: str) -> list[tuple[str, str, str]]:
    """Return sorted ``(identity_id, stem, img_path)`` from ``<raw_root>/train``."""
    train_dir = osp.join(raw_root, "train")
    if not osp.isdir(train_dir):
        raise FileNotFoundError(f"Expected train directory not found: {train_dir}")

    entries: list[tuple[str, str, str]] = []
    seen_stems: dict[str, str] = {}
    for id_name in sorted(os.listdir(train_dir)):
        id_dir = osp.join(train_dir, id_name)
        if not osp.isdir(id_dir):
            continue
        for fname in sorted(os.listdir(id_dir)):
            if not _is_image_file(fname):
                continue
            stem = osp.splitext(fname)[0]
            if stem in seen_stems:
                raise ValueError(
                    f"Duplicate image stem '{stem}' found in identities "
                    f"'{seen_stems[stem]}' and '{id_name}'. "
                    "invert.py stores latents flat by stem; stems must be unique."
                )
            seen_stems[stem] = id_name
            entries.append((id_name, stem, osp.join(id_dir, fname)))

    if not entries:
        raise ValueError(f"No images found under {train_dir}.")
    return entries


def _count_error_lines(path: str) -> int:
    """Count unique non-empty lines in an aligner error log file."""
    if not osp.isfile(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        lines = {line.strip() for line in f if line.strip()}
    return len(lines)


def _find_error_log(root: str, filename: str) -> str | None:
    """Locate an error log inside ``root`` or its matching ``inv_pivot`` folder."""
    direct = osp.join(root, filename)
    if osp.isfile(direct):
        return direct
    variant_guess = osp.basename(osp.normpath(root))
    fallback = osp.join("datasets", "inv_pivot", variant_guess, filename)
    if osp.isfile(fallback):
        return fallback
    return None


def _hash_exclude_ids(exclude_ids: Iterable[str]) -> str:
    payload = "\n".join(sorted(str(x) for x in exclude_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:8]


# ── public API ────────────────────────────────────────────────────────────────


def prepare_subset(dataset: str, scope: str) -> str:
    """Prepare raw CelebA-HQ or VGGFace2 data by calling ``scripts/prepare_dataset.py``.

    Matches the paper split (FaceAnonyMixer Sec. 4.1) and validates the resulting
    identity and image counts against ``_EXPECTED_SUBSET_COUNTS``:
    - ``full``: CelebA-HQ 307 identities / 1,215 images; VGGFace2 300 identities / 1,500 images.
    - ``subset``: 10 identities each (VGGFace2 capped at 50 images).

    Always passes ``--copy --keep-extracted`` so the extracted pool remains intact
    for :func:`prepare_threshold_set`. Reuses an already-extracted VGGFace2 raw
    directory via ``--source-dir`` when present to avoid re-downloading from Kaggle.

    Args:
        dataset: ``'celebahq'`` or ``'vggface2'``.
        scope: ``'subset'`` or ``'full'``.

    Returns:
        Path to the prepared raw dataset root (``datasets/<dataset>-<scope>``),
        containing ``train/<identity_id>/<stem>.jpg``.

    Raises:
        ValueError: If ``dataset`` or ``scope`` is unsupported.
        RuntimeError: If the prepared identity or image counts do not match the
            expected specification for ``(dataset, scope)``.
    """
    _validate_dataset(dataset)
    _validate_scope(scope)

    expected = _EXPECTED_SUBSET_COUNTS[(dataset, scope)]
    exp_ids = expected["num_identities"]
    exp_imgs = expected["num_images"]

    out_dir = osp.join("datasets", f"{dataset}-{scope}")
    argv = [
        "--dataset",
        dataset,
        "--output-dir",
        out_dir,
        "--split",
        "paper",
        "--clean",
        "--copy",
        "--keep-extracted",
    ]

    if dataset == "celebahq":
        if scope == "subset":
            argv += ["--max-identities", str(exp_ids if exp_ids is not None else 10)]
    else:  # vggface2
        existing_raw = _find_vggface2_raw_parent()
        if existing_raw is not None:
            argv += ["--source-dir", existing_raw]
        max_ids = exp_ids if exp_ids is not None else (10 if scope == "subset" else 300)
        tot_imgs = exp_imgs if exp_imgs is not None else (50 if scope == "subset" else 1500)
        argv += [
            "--max-identities",
            str(max_ids),
            "--total-images",
            str(tot_imgs),
            "--seed",
            str(_VGGFACE2_PAPER_SEED),
        ]

    call_main("scripts.prepare_dataset", argv)

    stats = count_images(out_dir)
    mismatches: list[str] = []
    if exp_ids is not None and stats["num_identities"] != exp_ids:
        mismatches.append(f"identities: expected {exp_ids}, got {stats['num_identities']}")
    if exp_imgs is not None and stats["num_images"] != exp_imgs:
        mismatches.append(f"images: expected {exp_imgs}, got {stats['num_images']}")
    if exp_imgs is None and stats["num_images"] <= 0:
        mismatches.append(f"images: expected > 0, got {stats['num_images']}")

    if mismatches:
        raise RuntimeError(
            f"Prepared dataset '{dataset}' ({scope}) in '{out_dir}' failed count check: "
            + "; ".join(mismatches)
            + f" (actual: {stats['num_identities']} identities, {stats['num_images']} images)."
        )

    return out_dir


def prepare_threshold_set(
    dataset: str, exclude_ids: set[str], n_images: int, seed: int = 42
) -> str:
    """Build a disjoint, 256x256-aligned image set for FMR threshold calibration.

    Always excludes the union of ``exclude_ids`` and ALL identities belonging to
    the ``full`` evaluation split (matching ``prepare_dataset.py --split paper``:
    CelebA-HQ identities with >= 15 images; VGGFace2 300 identities with seed 42),
    even when running on ``subset``.

    Samples ``n_images`` images balanced across remaining identities via round-robin
    to maximize impostor pairs for FMR 0.1% / 0.01% / 0.001% (experiment plan, App. B),
    aligns each image to 256x256 using ``lib.aligner.FaceAligner`` (matching
    ``invert.py``), saves to ``<out_dir>/<id>/<stem>.jpg`` with error logs
    readable by :func:`count_images`, and writes ``threshold_meta.json`` upon
    completion so subsequent calls reuse a complete cache and rebuild otherwise.

    Args:
        dataset: ``'celebahq'`` or ``'vggface2'``.
        exclude_ids: Additional identity folder names to exclude (always unioned
            with all ``full`` split identities).
        n_images: Total number of images to sample (must be positive; >= 1,500
            recommended for FMR 0.001%).
        seed: Random seed for reproducible sampling (default: ``42``).

    Returns:
        Path to the aligned threshold directory
        (``datasets/<dataset>-threshold-aligned-n<n>-seed<seed>-<hash>``),
        containing ``<id>/<stem>.jpg`` ready for ``embed_folder``.

    Raises:
        ValueError: If ``dataset`` is invalid, ``n_images <= 0``, or fewer than
            ``n_images`` non-excluded images are available.
        FileNotFoundError: If the extracted raw dataset pool is missing.
    """
    _validate_dataset(dataset)
    if not isinstance(n_images, int) or isinstance(n_images, bool) or n_images <= 0:
        raise ValueError(f"n_images must be a positive integer, got {n_images!r}.")

    if dataset == "celebahq":
        all_id_to_paths, full_ids = _load_celebahq_all_identities()
    else:
        all_id_to_paths, full_ids = _load_vggface2_all_identities()

    effective_exclude = {str(x) for x in exclude_ids} | full_ids
    candidates = {
        id_name: paths
        for id_name, paths in all_id_to_paths.items()
        if id_name not in effective_exclude
    }

    selected = _balanced_sample(candidates, n_images=n_images, seed=seed)
    planned = _plan_threshold_outputs(selected)

    excl_hash = _hash_exclude_ids(effective_exclude)
    out_dir = osp.join(
        "datasets", f"{dataset}-threshold-aligned-n{n_images}-seed{seed}-{excl_hash}"
    )
    meta_path = osp.join(out_dir, "threshold_meta.json")
    expected_meta = {
        "dataset": dataset,
        "n_images": n_images,
        "seed": seed,
        "aligned": True,
        "output_size": _THRESHOLD_ALIGN_SIZE,
        "exclude_hash": excl_hash,
        "num_excluded_ids": len(effective_exclude),
        "files": sorted(rel for _, _, rel in planned),
    }

    if _is_threshold_cache_valid(out_dir, meta_path, expected_meta):
        return out_dir

    if osp.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    import cv2
    import torch
    from lib.aligner import FaceAligner

    device = "cuda" if torch.cuda.is_available() else "cpu"
    aligner = FaceAligner(device=device, output_size=_THRESHOLD_ALIGN_SIZE)
    align_err_file = osp.join(out_dir, "alignment_errors.txt")
    face_err_file = osp.join(out_dir, "face_detection_errors.txt")

    for id_name, src_path, rel in planned:
        dst_path = osp.join(out_dir, *rel.split("/"))
        os.makedirs(osp.dirname(dst_path), exist_ok=True)
        aligned_np = aligner.align_face(
            image_file=src_path,
            alignment_errors_file=align_err_file,
            face_detection_errors_file=face_err_file,
        )
        ok = cv2.imwrite(dst_path, cv2.cvtColor(aligned_np, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError(f"Failed to write aligned threshold image: {dst_path}")

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(expected_meta, f, indent=2)

    return out_dir


def run_inversion(variant: str, raw_root: str, num_steps: int) -> str:
    """Run e4e + PTI inversion for a dataset variant and build its aligned root.

    Handles three traps in the original codebase (see ``notebooks/experiment_plan.md``, App. A):
    - **B2:** Writes latents to ``datasets/inv_pivot/<variant>/`` and refuses to
      mix different ``num_steps`` under the same ``variant`` name.
    - **B3:** Rebuilds ``datasets/aligned/<variant>/train/<id>/<stem>.jpg`` from
      ``aligned/<stem>_aligned.jpg`` so ``anonymize.py`` and FR evaluation read
      the aligned faces without aligning a second time.
    - **B7:** Registers ``variant -> aligned_root`` in ``lib.config.DATASETS``
      only after all latents and aligned images exist (never points ``variant``
      to ``raw_root``).

    Args:
        variant: Dataset variant name following ``<dataset>-<scope>-inv<steps>``,
            e.g. ``'celebahq-subset-inv0'``.
        raw_root: Path to the raw dataset root containing ``train/<id>/*.jpg``.
        num_steps: Number of PTI optimization steps (``0`` for e4e-only, ``150``
            for original code default).

    Returns:
        Path to the aligned dataset root (``datasets/aligned/<variant>``),
        already registered in ``lib.config.DATASETS[variant]``.
    """
    if not variant or not isinstance(variant, str) or any(c in variant for c in ("/", "\\")):
        raise ValueError(f"Invalid variant name: {variant!r}.")
    if not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 0:
        raise ValueError(f"num_steps must be a non-negative integer, got {num_steps!r}.")
    if osp.isfile(osp.join(raw_root, "aligned_meta.json")):
        raise ValueError(
            f"raw_root '{raw_root}' is already an aligned dataset root; "
            "refusing to align a second time (trap B3)."
        )

    match = _VARIANT_INV_RE.search(variant)
    if match is not None and int(match.group(1)) != num_steps:
        raise ValueError(
            f"Variant '{variant}' implies num_steps={match.group(1)}, "
            f"which conflicts with num_steps={num_steps}."
        )

    entries = _scan_train_images(raw_root)

    inv_dir = osp.join("datasets", "inv_pivot", variant)
    meta_path = osp.join(inv_dir, "inversion_meta.json")
    if osp.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        prev_steps = meta.get("num_steps")
        if prev_steps is not None and prev_steps != num_steps:
            raise ValueError(
                f"Inversion directory '{inv_dir}' already exists with "
                f"num_steps={prev_steps}; cannot reuse for num_steps={num_steps} "
                "(use a distinct variant name per step count)."
            )

    align_dir = osp.join(inv_dir, "aligned")
    lat_dir = osp.join(inv_dir, "latents")
    all_done = all(
        osp.isfile(osp.join(lat_dir, f"{stem}.pt"))
        and osp.isfile(osp.join(align_dir, f"{stem}_aligned.jpg"))
        for _, stem, _ in entries
    )

    if not all_done:
        import torch
        from invert import PivotTuningInversion

        opts = argparse.Namespace(
            dataset=variant,
            dataset_root=str(raw_root),
            batch_size=1,
            num_steps=int(num_steps),
            learning_rate=5e-4,
            cuda=torch.cuda.is_available(),
            verbose=True,
        )
        inverter = PivotTuningInversion(opts)
        inverter.run()

    for _, stem, _ in entries:
        lat_path = osp.join(lat_dir, f"{stem}.pt")
        src_aligned = osp.join(align_dir, f"{stem}_aligned.jpg")
        if not osp.isfile(lat_path):
            raise FileNotFoundError(
                f"Latent file missing after inversion: {lat_path}"
            )
        if not osp.isfile(src_aligned):
            raise FileNotFoundError(
                f"Aligned image missing after inversion: {src_aligned}"
            )

    os.makedirs(inv_dir, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "variant": variant,
                "num_steps": num_steps,
                "raw_root": str(raw_root),
            },
            f,
            indent=2,
        )

    aligned_root = osp.join("datasets", "aligned", variant)
    aligned_train = osp.join(aligned_root, "train")
    if osp.isdir(aligned_train):
        shutil.rmtree(aligned_train)
    os.makedirs(aligned_train, exist_ok=True)

    for id_name, stem, _ in entries:
        src_aligned = osp.join(align_dir, f"{stem}_aligned.jpg")
        dst_id_dir = osp.join(aligned_train, id_name)
        os.makedirs(dst_id_dir, exist_ok=True)
        shutil.copy2(src_aligned, osp.join(dst_id_dir, f"{stem}.jpg"))

    for err_name in ("face_detection_errors.txt", "alignment_errors.txt"):
        src_err = osp.join(inv_dir, err_name)
        dst_err = osp.join(aligned_root, err_name)
        if osp.isfile(src_err):
            shutil.copy2(src_err, dst_err)
        elif osp.isfile(dst_err):
            os.remove(dst_err)

    with open(osp.join(aligned_root, "aligned_meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "variant": variant,
                "num_steps": num_steps,
                "source_raw_root": str(raw_root),
            },
            f,
            indent=2,
        )

    register_dataset(variant, aligned_root)
    return aligned_root


def count_images(root: str) -> dict:
    """Count identities, images, and logged face-detection/alignment errors.

    Accepts either a dataset root containing ``train/<id>/*.jpg`` (from
    :func:`prepare_subset` or :func:`run_inversion`) or a direct identity-folder
    root ``<root>/<id>/*.jpg`` (from :func:`prepare_threshold_set` or
    ``experiments/<hash>/data``).

    Args:
        root: Directory to inspect.

    Returns:
        Dict with keys ``num_identities``, ``num_images``,
        ``face_detection_errors``, ``alignment_errors``,
        ``min_images_per_identity``, and ``max_images_per_identity``.

    Raises:
        FileNotFoundError: If ``root`` does not exist.
        NotADirectoryError: If ``root`` is not a directory.
    """
    if not osp.exists(root):
        raise FileNotFoundError(f"Directory not found: {root}")
    if not osp.isdir(root):
        raise NotADirectoryError(f"Not a directory: {root}")

    train_dir = osp.join(root, "train")
    base_dir = train_dir if osp.isdir(train_dir) else root

    per_id_counts: list[int] = []
    for entry in sorted(os.listdir(base_dir)):
        id_dir = osp.join(base_dir, entry)
        if not osp.isdir(id_dir):
            continue
        n = sum(1 for f in os.listdir(id_dir) if _is_image_file(f))
        if n > 0:
            per_id_counts.append(n)

    face_err_path = _find_error_log(root, "face_detection_errors.txt")
    align_err_path = _find_error_log(root, "alignment_errors.txt")

    return {
        "num_identities": len(per_id_counts),
        "num_images": sum(per_id_counts),
        "face_detection_errors": _count_error_lines(face_err_path) if face_err_path else 0,
        "alignment_errors": _count_error_lines(align_err_path) if align_err_path else 0,
        "min_images_per_identity": min(per_id_counts) if per_id_counts else 0,
        "max_images_per_identity": max(per_id_counts) if per_id_counts else 0,
    }
