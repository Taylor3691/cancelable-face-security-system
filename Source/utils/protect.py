"""Key generation and protected face synthesis helpers for FaceAnonyMixer.

Wraps ``create_fake_dataset.py``, ``pair_unique.py`` pairing logic, and
``anonymize.py`` without modifying the original scripts, while addressing
traps B1, B4, B5, B6, and B7 documented in ``notebooks/experiment_plan.md`` and tracking
seed/latent provenance across interrupted or repeated runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import os.path as osp
import random
import shutil
from typing import Any

from utils.common import call_main, set_seed

_DEFAULT_GAN = "stylegan2_ffhq1024"
_DEFAULT_TRUNCATION = 0.7
_IMG_EXTS = (".jpg", ".jpeg", ".png")
_VALID_KEY_MODES = ("per_identity", "shared")
_POOL_META_FILENAME = "pool_meta.json"
_PROTECTION_META_FILENAME = "protection_meta.json"


def _sha256_file(path: str, cache: dict[str, str] | None = None) -> str:
    """Return hex SHA-256 digest of *path*, optionally memoized in *cache*."""
    if cache is not None and path in cache:
        return cache[path]
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    if cache is not None:
        cache[path] = digest
    return digest


def _count_valid_fake_samples(pool_dir: str) -> int:
    """Count subdirectories in *pool_dir* containing ``image.jpg`` and ``latent_code_w+.pt``."""
    if not osp.isdir(pool_dir):
        return 0
    count = 0
    for entry in os.listdir(pool_dir):
        sample_dir = osp.join(pool_dir, entry)
        if (
            osp.isdir(sample_dir)
            and osp.isfile(osp.join(sample_dir, "image.jpg"))
            and osp.isfile(osp.join(sample_dir, "latent_code_w+.pt"))
        ):
            count += 1
    return count


def _read_json_object(path: str) -> dict[str, Any] | None:
    """Read *path* as a JSON object, returning ``None`` if unreadable or not a dict."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _anon_exp_dir_fallback(args_dict: dict[str, Any]) -> str:
    """Compute ``experiments/<sha1[:10]>`` identically to ``lib.auxiliary.anon_exp_dir``."""
    skip = {"verbose", "cuda", "gpu_id"}
    stable = {k: v for k, v in sorted(args_dict.items()) if k not in skip}
    digest = hashlib.sha1(json.dumps(stable, sort_keys=True).encode()).hexdigest()[:10]
    exp_dir = osp.join("experiments", digest)
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir


def _resolve_anon_exp_dir(args_dict: dict[str, Any]) -> str:
    """Resolve experiment output folder via ``lib.auxiliary.anon_exp_dir`` (with fallback)."""
    try:
        from lib.auxiliary import anon_exp_dir
    except ModuleNotFoundError:
        anon_exp_dir = _anon_exp_dir_fallback
    return anon_exp_dir(args_dict)


def _collect_expected_identities(
    train_dir: str,
) -> tuple[dict[str, set[str]], dict[str, list[str]], int]:
    """Scan ``<dataset_root>/train/<id>/*`` and return expected stems, filenames, and count."""
    expected_by_id: dict[str, set[str]] = {}
    files_by_id: dict[str, list[str]] = {}
    total_images = 0

    for folder in sorted(os.listdir(train_dir)):
        folder_path = osp.join(train_dir, folder)
        if not osp.isdir(folder_path):
            continue
        imgs = sorted(
            f
            for f in os.listdir(folder_path)
            if osp.isfile(osp.join(folder_path, f)) and f.lower().endswith(_IMG_EXTS)
        )
        if not imgs:
            continue
        stems = {osp.splitext(f)[0] for f in imgs}
        if len(stems) != len(imgs):
            raise ValueError(
                f"Duplicate image stems with different extensions in {folder_path}."
            )
        expected_by_id[folder] = stems
        files_by_id[folder] = imgs
        total_images += len(imgs)

    return expected_by_id, files_by_id, total_images


def _has_existing_protection_outputs(out_dir: str) -> bool:
    """Return True if *out_dir* already holds ``args.json`` or any data/latent files."""
    if not osp.isdir(out_dir):
        return False
    if osp.isfile(osp.join(out_dir, "args.json")):
        return True
    for sub_name in ("data", "latent_codes"):
        sub_dir = osp.join(out_dir, sub_name)
        if osp.isdir(sub_dir):
            for _, _, files in os.walk(sub_dir):
                if files:
                    return True
    return False


def _verify_or_write_protection_meta(
    out_dir: str,
    expected_meta: dict[str, Any],
) -> None:
    """Verify existing provenance metadata in *out_dir*, or write it before running."""
    meta_path = osp.join(out_dir, _PROTECTION_META_FILENAME)
    has_results = _has_existing_protection_outputs(out_dir)

    if osp.isfile(meta_path):
        recorded = _read_json_object(meta_path)
        if recorded is None or not {
            "seed",
            "key_map_sha256",
            "latents_sha256",
        }.issubset(recorded.keys()):
            raise RuntimeError(
                f"Corrupted or incomplete provenance file {meta_path}. "
                f"Remove {out_dir} before re-running run_protection()."
            )
        mismatches: list[str] = []
        if recorded.get("seed") != expected_meta["seed"]:
            mismatches.append(
                f"seed (recorded={recorded.get('seed')!r}, "
                f"requested={expected_meta['seed']!r})"
            )
        if recorded.get("key_map_sha256") != expected_meta["key_map_sha256"]:
            mismatches.append("key_map_sha256")
        if recorded.get("latents_sha256") != expected_meta["latents_sha256"]:
            mismatches.append("latents_sha256")
        if mismatches:
            raise RuntimeError(
                f"Provenance mismatch in {out_dir} ({meta_path}): "
                f"{', '.join(mismatches)}. "
                f"Use the original seed/inputs or remove {out_dir} before re-running."
            )
        return

    if has_results:
        raise RuntimeError(
            f"Experiment directory {out_dir} already contains output files "
            f"but is missing provenance file {meta_path}. "
            f"Remove {out_dir} manually to regenerate with tracked provenance."
        )

    os.makedirs(out_dir, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(expected_meta, f, indent=2)


def _clean_incomplete_identities(out_dir: str, expected_by_id: dict[str, set[str]]) -> bool:
    """Remove partial per-identity outputs in *out_dir* (trap B6); return True if all complete."""
    out_data_dir = osp.join(out_dir, "data")
    out_code_dir = osp.join(out_dir, "latent_codes")
    has_code_root = osp.isdir(out_code_dir)

    for sub_root in (out_data_dir, out_code_dir):
        if osp.isdir(sub_root):
            for entry in os.listdir(sub_root):
                if entry not in expected_by_id:
                    entry_path = osp.join(sub_root, entry)
                    if osp.isdir(entry_path):
                        shutil.rmtree(entry_path)
                    else:
                        os.remove(entry_path)

    all_complete = True
    for id_folder, expected_stems in expected_by_id.items():
        data_id_dir = osp.join(out_data_dir, id_folder)
        code_id_dir = osp.join(out_code_dir, id_folder)

        data_ok = False
        if osp.isdir(data_id_dir):
            data_files = [
                f
                for f in os.listdir(data_id_dir)
                if osp.isfile(osp.join(data_id_dir, f)) and f.lower().endswith(_IMG_EXTS)
            ]
            jpg_stems = {
                osp.splitext(f)[0]
                for f in data_files
                if f.lower().endswith(".jpg")
            }
            data_ok = len(data_files) == len(expected_stems) and jpg_stems == expected_stems

        code_ok = True
        if has_code_root:
            code_ok = False
            if osp.isdir(code_id_dir):
                pt_files = [
                    f
                    for f in os.listdir(code_id_dir)
                    if osp.isfile(osp.join(code_id_dir, f)) and f.lower().endswith(".pt")
                ]
                pt_stems = {osp.splitext(f)[0] for f in pt_files}
                code_ok = len(pt_files) == len(expected_stems) and pt_stems == expected_stems

        if not (data_ok and code_ok):
            all_complete = False
            if osp.isdir(data_id_dir):
                shutil.rmtree(data_id_dir)
            if osp.isdir(code_id_dir):
                shutil.rmtree(code_id_dir)

    return all_complete


def ensure_fake_pool(num_samples: int = 2000, seed: int = 42) -> str:
    """Ensure a synthetic StyleGAN2 W+ pool exists with verified seed provenance.

    Implements synthetic pool generation for key mapping ``z_f = S(k)``
    (FaceAnonyMixer Sec. 3.3, Alg. 1 Step 2) by invoking ``create_fake_dataset``
    with all feature extractors disabled (``--no-clip --no-farl --no-dino
    --no-arcface``). Handles trap B4 (reuses an existing complete pool without
    wiping key maps inside) and trap B5 (fixes RNG seed right before generation,
    recording ``seed`` and ``num_samples`` in ``pool_meta.json`` after finishing
    and rejecting mismatched seeds or untracked pools).

    Args:
        num_samples: Number of synthetic faces/latents required in the pool.
        seed: Random seed passed to ``set_seed`` before pool generation.

    Returns:
        Relative path to the fake pool directory
        (``datasets/fake/fake_dataset_stylegan2_ffhq1024-0.7-<num_samples>``).
    """
    if isinstance(num_samples, bool) or not isinstance(num_samples, int) or num_samples <= 0:
        raise ValueError("num_samples must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")

    pool_dir = osp.join(
        "datasets",
        "fake",
        f"fake_dataset_{_DEFAULT_GAN}-{_DEFAULT_TRUNCATION}-{num_samples}",
    )
    meta_path = osp.join(pool_dir, _POOL_META_FILENAME)
    valid_count = _count_valid_fake_samples(pool_dir)

    if valid_count >= num_samples:
        if not osp.isfile(meta_path):
            raise RuntimeError(
                f"Fake pool {pool_dir} already has {valid_count} samples (>= {num_samples}) "
                f"but is missing provenance file {meta_path}. "
                f"Delete {pool_dir} manually to regenerate with ensure_fake_pool(), "
                f"or create {meta_path} with JSON {{\"seed\": <int>, \"num_samples\": {num_samples}}} "
                f"if the original generation seed is known."
            )
        meta = _read_json_object(meta_path)
        if meta is None or "seed" not in meta or "num_samples" not in meta:
            raise RuntimeError(
                f"Corrupted provenance file {meta_path} in fake pool {pool_dir}. "
                f"Delete {pool_dir} manually to regenerate cleanly."
            )
        if meta.get("seed") != seed or meta.get("num_samples") != num_samples:
            raise RuntimeError(
                f"Fake pool {pool_dir} was created with "
                f"(seed={meta.get('seed')!r}, num_samples={meta.get('num_samples')!r}), "
                f"cannot reuse with (seed={seed!r}, num_samples={num_samples!r}). "
                f"Pass seed={meta.get('seed')!r} or remove {pool_dir} manually."
            )
        return pool_dir

    if osp.isfile(meta_path):
        meta = _read_json_object(meta_path)
        if meta is not None and "seed" in meta and meta.get("seed") != seed:
            raise RuntimeError(
                f"Incomplete fake pool {pool_dir} carries provenance seed={meta.get('seed')!r}, "
                f"which differs from requested seed={seed!r}. "
                f"Resume with seed={meta.get('seed')!r} or remove {pool_dir} manually."
            )

    set_seed(seed)
    call_main(
        "create_fake_dataset",
        [
            "--gan",
            _DEFAULT_GAN,
            "--truncation",
            str(_DEFAULT_TRUNCATION),
            "--num-samples",
            str(num_samples),
            "--no-clip",
            "--no-farl",
            "--no-dino",
            "--no-arcface",
        ],
    )

    generated_count = _count_valid_fake_samples(pool_dir)
    if generated_count < num_samples:
        raise RuntimeError(
            f"Fake pool generation incomplete in {pool_dir}: "
            f"expected at least {num_samples} valid samples, found {generated_count}."
        )

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "num_samples": num_samples}, f, indent=2)
    return pool_dir


def make_key_map(
    variant: str,
    pool: str,
    key_seed: int,
    mode: str = "per_identity",
) -> str:
    """Create a deterministic key map JSON inside *pool* for *variant*.

    Maps real identities/images to synthetic key faces ``z_f = S(k)``
    (FaceAnonyMixer Sec. 3.3, Alg. 1 Step 2):
      - ``'per_identity'``: assigns each real identity a distinct synthetic face
        using the exact sorting and ``random.shuffle`` order of ``pair_unique.py``.
      - ``'shared'``: assigns the same single synthetic face to every identity
        (matching the shared-key scenario in Fig. 9 and Fig. 10).

    Addresses trap B1 by saving ``random_nn_map_<variant>_<mode>_seed<key_seed>.json``
    inside *pool* so ``dirname(map)`` resolves to the fake pool root while
    different keys/modes produce distinct map paths.

    Args:
        variant: Dataset variant key registered in ``lib.config.DATASETS``.
        pool: Path to the fake pool directory containing ``<hash>/image.jpg``.
        key_seed: Integer key seed (e.g. 42..46 for keys 1..5).
        mode: Either ``'per_identity'`` (default) or ``'shared'``.

    Returns:
        Path to the written JSON map file inside *pool*.
    """
    if not variant or not isinstance(variant, str):
        raise ValueError("variant must be a non-empty string.")
    if isinstance(key_seed, bool) or not isinstance(key_seed, int):
        raise TypeError("key_seed must be an integer.")
    if mode not in _VALID_KEY_MODES:
        raise ValueError(
            f"Unsupported mode {mode!r}; expected one of {_VALID_KEY_MODES}."
        )

    from lib.config import DATASETS

    if variant not in DATASETS:
        raise KeyError(
            f"Dataset variant {variant!r} is not registered in lib.config.DATASETS."
        )

    real_root = DATASETS[variant]
    real_train_dir = osp.join(real_root, "train")
    if not osp.isdir(real_train_dir):
        raise NotADirectoryError(
            f"Real dataset train directory not found: {real_train_dir}"
        )

    pool_dir = osp.normpath(str(pool))
    if not osp.isdir(pool_dir):
        raise NotADirectoryError(f"Fake dataset directory not found: {pool_dir}")

    real_ids = sorted(
        d for d in os.listdir(real_train_dir) if osp.isdir(osp.join(real_train_dir, d))
    )
    if not real_ids:
        raise ValueError(f"No real identity folders found under {real_train_dir}.")

    fake_ids = sorted(
        d
        for d in os.listdir(pool_dir)
        if osp.isfile(osp.join(pool_dir, d, "image.jpg"))
    )

    rng = random.Random(key_seed)
    if mode == "per_identity":
        if len(fake_ids) < len(real_ids):
            raise ValueError(
                f"Not enough fake identities ({len(fake_ids)}) to uniquely pair "
                f"with {len(real_ids)} real identities."
            )
        rng.shuffle(fake_ids)
        id_map = dict(zip(real_ids, fake_ids))
    else:
        if len(fake_ids) < 1:
            raise ValueError(f"No fake identities found in pool: {pool_dir}")
        rng.shuffle(fake_ids)
        shared_fake_id = fake_ids[0]
        id_map = {real_id: shared_fake_id for real_id in real_ids}

    nn_map: dict[str, str] = {}
    for real_id, fake_id in id_map.items():
        id_folder = osp.join(real_train_dir, real_id)
        fake_img = osp.join(fake_id, "image.jpg")
        for img_file in sorted(os.listdir(id_folder)):
            if img_file.lower().endswith(_IMG_EXTS):
                key = osp.join(real_id, img_file)
                nn_map[key] = fake_img

    if not nn_map:
        raise ValueError(f"No face images found under {real_train_dir}.")

    out_path = osp.join(
        pool_dir,
        f"random_nn_map_{variant}_{mode}_seed{key_seed}.json",
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nn_map, f, indent=2)
    return out_path


def run_protection(
    variant: str,
    key_map: str,
    *,
    epochs: int = 50,
    lr: float = 0.01,
    lambda_id: float = 10.0,
    lambda_attr: float = 0.15,
    lambda_consistency: float = 10.0,
    seed: int = 42,
) -> str:
    """Run FaceAnonyMixer latent mixing optimization via ``anonymize.py``.

    Optimizes layers 3--7 of ``z_p = [z_r^(0:2), z_f^(3:7), z_r^(8:17)]``
    (Eq. 1) under ``L_total = lambda_id * L_anon + lambda_attr * L_attr +
    lambda_consistency * L_idp`` (Sec. 3.4--3.5, Eq. 2--5, Alg. 1, Sec. 4).

    Handles:
      - Pre-checks: verifies every input image has its inversion W+ latent
        ``datasets/inv_pivot/<variant>/latents/<stem>.pt`` and every mapped
        synthetic face has both ``image.jpg`` and ``latent_code_w+.pt`` inside
        ``dirname(key_map)`` (trap B1; prevents silent zero-vector fallback in
        ``CelebAHQ.__getitem__``).
      - Provenance & trap B5: records ``seed``, ``key_map`` SHA-256, and combined
        latent SHA-256 in ``experiments/<hash>/protection_meta.json`` before
        running; rejects mismatched seed/inputs or untracked output folders, and
        calls ``set_seed(seed)`` immediately before ``anonymize``.
      - Trap B6: deletes partial ``data/<id>`` and ``latent_codes/<id>`` outputs
        for incomplete identities while keeping completed identities intact.
      - Post-check: verifies output image count matches input image count.

    Args:
        variant: Dataset variant registered in ``lib.config.DATASETS``.
        key_map: Path to the JSON key map inside the fake pool directory.
        epochs: Number of Adam optimization steps per identity (default: 50).
        lr: Initial Adam learning rate (default: 0.01).
        lambda_id: Weight for anonymity loss ``L_anon`` (Eq. 2; default: 10.0).
        lambda_attr: Weight for attribute loss ``L_attr`` (Eq. 4; default: 0.15).
        lambda_consistency: Weight for identity preservation loss ``L_idp``
            (Eq. 3; default: 10.0).
        seed: Random seed fixed via ``set_seed`` before running ``anonymize``.

    Returns:
        Relative path ``experiments/<hash>`` containing ``data/<id>/<stem>.jpg``.
    """
    if not variant or not isinstance(variant, str):
        raise ValueError("variant must be a non-empty string.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer.")
    if int(epochs) < 0:
        raise ValueError("epochs must be non-negative.")

    from lib.config import DATASETS

    if variant not in DATASETS:
        raise KeyError(
            f"Dataset variant {variant!r} is not registered in lib.config.DATASETS."
        )

    dataset_root = DATASETS[variant]
    train_dir = osp.join(dataset_root, "train")
    if not osp.isdir(train_dir):
        raise NotADirectoryError(f"Dataset train directory not found: {train_dir}")

    expected_by_id, files_by_id, total_input_images = _collect_expected_identities(train_dir)
    if total_input_images == 0:
        raise ValueError(f"No input images found under {train_dir}.")

    # 1. Verify all inversion latents exist (CelebAHQ silently substitutes zeros otherwise).
    inv_latents_dir = osp.join("datasets", "inv_pivot", variant, "latents")
    missing_inv_paths: list[str] = []
    for id_folder in sorted(expected_by_id):
        for stem in sorted(expected_by_id[id_folder]):
            inv_pt = osp.join(inv_latents_dir, f"{stem}.pt")
            if not osp.isfile(inv_pt):
                missing_inv_paths.append(inv_pt)
    if missing_inv_paths:
        examples = ", ".join(missing_inv_paths[:5])
        raise FileNotFoundError(
            f"Missing {len(missing_inv_paths)}/{total_input_images} inversion latent "
            f"file(s) under {inv_latents_dir} (examples: {examples}). "
            f"Run inversion for variant {variant!r} before run_protection()."
        )

    # 2. Verify key_map and all referenced fake images + fake W+ latents inside pool_dir.
    key_map_str = str(key_map)
    if not osp.isfile(key_map_str):
        raise FileNotFoundError(f"Key map file not found: {key_map_str}")

    pool_dir = osp.dirname(key_map_str)
    if not pool_dir or not osp.isdir(pool_dir):
        raise ValueError(
            f"Key map must reside inside the fake pool directory (trap B1), got: {key_map_str}"
        )

    with open(key_map_str, "r", encoding="utf-8") as f:
        nn_map = json.load(f)
    if not isinstance(nn_map, dict) or not nn_map:
        raise ValueError(f"Key map must be a non-empty JSON object: {key_map_str}")

    checked_fake_dirs: set[str] = set()
    image_to_fake_dir: dict[tuple[str, str], str] = {}
    for id_folder, imgs in files_by_id.items():
        for img_file in imgs:
            rel_key = osp.join(id_folder, img_file)
            posix_key = f"{id_folder}/{img_file}"
            nn_val = nn_map.get(rel_key) or nn_map.get(posix_key) or nn_map.get(img_file)
            if not nn_val:
                raise ValueError(
                    f"Input image {rel_key!r} is missing from key map {key_map_str}."
                )
            fake_dir = (
                osp.dirname(nn_val)
                if nn_val.lower().endswith(_IMG_EXTS)
                else nn_val
            )
            if not fake_dir:
                raise ValueError(
                    f"Invalid fake entry {nn_val!r} for image {rel_key!r} in {key_map_str}."
                )
            if fake_dir not in checked_fake_dirs:
                fake_img_path = osp.join(pool_dir, fake_dir, "image.jpg")
                if not osp.isfile(fake_img_path):
                    raise FileNotFoundError(
                        f"Fake face image not found at {fake_img_path}. "
                        f"Key map must reside inside the fake pool directory (trap B1)."
                    )
                fake_code_path = osp.join(pool_dir, fake_dir, "latent_code_w+.pt")
                if not osp.isfile(fake_code_path):
                    raise FileNotFoundError(
                        f"Fake face W+ latent not found at {fake_code_path}. "
                        f"Ensure the fake pool is complete and key map resides inside it (trap B1)."
                    )
                checked_fake_dirs.add(fake_dir)
            image_to_fake_dir[(id_folder, img_file)] = fake_dir

    # 3. Compute provenance digests (seed, key_map SHA-256, combined used-latents SHA-256).
    sha_cache: dict[str, str] = {}
    key_map_sha256 = _sha256_file(key_map_str, sha_cache)
    combined_hasher = hashlib.sha256()
    for id_folder in sorted(files_by_id):
        for img_file in sorted(files_by_id[id_folder]):
            stem = osp.splitext(img_file)[0]
            inv_pt = osp.join(inv_latents_dir, f"{stem}.pt")
            fake_dir = image_to_fake_dir[(id_folder, img_file)]
            fake_pt = osp.join(pool_dir, fake_dir, "latent_code_w+.pt")
            inv_sha = _sha256_file(inv_pt, sha_cache)
            fake_sha = _sha256_file(fake_pt, sha_cache)
            record = f"{id_folder}/{img_file}\tinv:{inv_sha}\tfake:{fake_dir}:{fake_sha}\n"
            combined_hasher.update(record.encode("utf-8"))
    latents_sha256 = combined_hasher.hexdigest()

    epochs_i = int(epochs)
    lr_f = float(lr)
    lambda_id_f = float(lambda_id)
    lambda_attr_f = float(lambda_attr)
    lambda_cons_f = float(lambda_consistency)

    # Match vars(args) produced by anonymize.py's ArgumentParser so out_dir
    # equals anonymize.py's anon_exp_dir(args_dict) identically.
    args_dict: dict[str, Any] = {
        "verbose": False,
        "dataset": str(variant),
        "dataset_root": None,
        "fake_nn_map": key_map_str,
        "latent_space": "W+",
        "id_margin": 0.0,
        "epochs": epochs_i,
        "optim": "adam",
        "lr": lr_f,
        "lr_milestones": [0.75, 0.9],
        "lr_gamma": 0.8,
        "lambda_id": lambda_id_f,
        "lambda_attr": lambda_attr_f,
        "lambda_consistency": lambda_cons_f,
        "cuda": True,
        "gpu_id": 0,
    }
    out_dir = _resolve_anon_exp_dir(args_dict)

    # Verify existing provenance (or write before running so interrupted runs remain marked).
    _verify_or_write_protection_meta(
        out_dir,
        {
            "seed": seed,
            "key_map_sha256": key_map_sha256,
            "latents_sha256": latents_sha256,
        },
    )

    all_complete = _clean_incomplete_identities(out_dir, expected_by_id)

    if not all_complete:
        argv = [
            "--dataset",
            str(variant),
            "--fake-nn-map",
            key_map_str,
            "--epochs",
            str(epochs_i),
            "--lr",
            str(lr_f),
            "--lambda-id",
            str(lambda_id_f),
            "--lambda-attr",
            str(lambda_attr_f),
            "--lambda-consistency",
            str(lambda_cons_f),
        ]
        set_seed(seed)
        call_main("anonymize", argv)

    out_data_dir = osp.join(out_dir, "data")
    total_output_images = 0
    if osp.isdir(out_data_dir):
        for entry in sorted(os.listdir(out_data_dir)):
            id_out_dir = osp.join(out_data_dir, entry)
            if not osp.isdir(id_out_dir):
                continue
            for fname in sorted(os.listdir(id_out_dir)):
                fpath = osp.join(id_out_dir, fname)
                if osp.isfile(fpath) and fname.lower().endswith(_IMG_EXTS):
                    total_output_images += 1

    missing_outputs: list[str] = []
    for id_folder, expected_stems in expected_by_id.items():
        for stem in sorted(expected_stems):
            if not osp.isfile(osp.join(out_data_dir, id_folder, f"{stem}.jpg")):
                missing_outputs.append(osp.join(id_folder, f"{stem}.jpg"))

    if total_output_images != total_input_images or missing_outputs:
        raise RuntimeError(
            f"Protected image count mismatch in {out_dir}: "
            f"expected {total_input_images} output images matching input, "
            f"found {total_output_images} (missing: {len(missing_outputs)})."
        )

    return out_dir
