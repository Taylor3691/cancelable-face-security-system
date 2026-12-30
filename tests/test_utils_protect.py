"""Unit tests for ``Source/utils/protect.py`` (CPU-only, no GPU/network/weights)."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import os.path as osp
from pathlib import Path
import random
import sys
import types

import pytest
import torch

import utils.protect as protect_mod
from utils.common import register_dataset
from utils.protect import ensure_fake_pool, make_key_map, run_protection


_REPO_TRANSIENT_TOPS = {
    "lib",
    "pair_unique",
    "anonymize",
    "create_fake_dataset",
    "clip",
    "lpips",
}


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    """Run inside a temporary working directory and restore repo module state."""
    monkeypatch.chdir(tmp_path)
    before_modules = {
        k: v
        for k, v in sys.modules.items()
        if k.split(".")[0] in _REPO_TRANSIENT_TOPS
    }
    existing_datasets = None
    if "lib.config" in sys.modules and hasattr(sys.modules["lib.config"], "DATASETS"):
        existing_datasets = dict(sys.modules["lib.config"].DATASETS)
    yield tmp_path
    # Clean up only repo/stub modules imported during the test (never pop torch/torchvision).
    for mod_name in list(sys.modules.keys()):
        if mod_name.split(".")[0] not in _REPO_TRANSIENT_TOPS:
            continue
        if mod_name not in before_modules:
            sys.modules.pop(mod_name, None)
        elif sys.modules[mod_name] is not before_modules[mod_name]:
            sys.modules[mod_name] = before_modules[mod_name]
    if existing_datasets is not None and "lib.config" in sys.modules:
        sys.modules["lib.config"].DATASETS.clear()
        sys.modules["lib.config"].DATASETS.update(existing_datasets)


def _install_clip_stub(monkeypatch) -> None:
    """Stub ``clip`` so real ``lib`` and ``pair_unique`` import cleanly on CPU."""
    fake_clip = types.ModuleType("clip")
    fake_clip.load = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("clip.load should not be called in CPU unit tests")
    )
    monkeypatch.setitem(sys.modules, "clip", fake_clip)


def _install_minimal_fake_lib(monkeypatch) -> types.ModuleType:
    """Install minimal ``lib`` + ``lib.config`` without ``lib.auxiliary`` (like T1 tests)."""
    fake_lib = types.ModuleType("lib")
    fake_lib.__path__ = []
    fake_config = types.ModuleType("lib.config")
    fake_config.DATASETS = {}
    fake_lib.config = fake_config
    monkeypatch.setitem(sys.modules, "lib", fake_lib)
    monkeypatch.setitem(sys.modules, "lib.config", fake_config)
    return fake_config


def _create_real_dataset(base_dir: Path, layout: dict[str, list[str]]) -> Path:
    """Create ``<base_dir>/train/<id>/<file>`` with dummy bytes."""
    for real_id, files in layout.items():
        id_dir = base_dir / "train" / real_id
        id_dir.mkdir(parents=True, exist_ok=True)
        for fname in files:
            (id_dir / fname).write_bytes(f"jpeg-{real_id}-{fname}".encode("utf-8"))
    return base_dir


def _create_inversion_latents(variant: str, stems: list[str]) -> Path:
    """Create ``datasets/inv_pivot/<variant>/latents/<stem>.pt`` in CWD."""
    latents_dir = Path("datasets") / "inv_pivot" / variant / "latents"
    latents_dir.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        (latents_dir / f"{stem}.pt").write_bytes(f"inv-latent-{variant}-{stem}".encode("utf-8"))
    return latents_dir


def _create_fake_pool(pool_dir: Path, fake_hashes: list[str], *, with_latent: bool = True) -> Path:
    """Create ``<pool_dir>/<hash>/image.jpg`` (and optionally ``latent_code_w+.pt``)."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    for h in fake_hashes:
        sample_dir = pool_dir / h
        sample_dir.mkdir(parents=True, exist_ok=True)
        (sample_dir / "image.jpg").write_bytes(f"fake-face-jpg-{h}".encode("utf-8"))
        if with_latent:
            (sample_dir / "latent_code_w+.pt").write_bytes(f"fake-latent-pt-{h}".encode("utf-8"))
    return pool_dir


def _build_mock_anonymize_parser(datasets_dict: dict[str, str]) -> argparse.ArgumentParser:
    """Mirror ``Source/anonymize.py``'s ``ArgumentParser`` verbatim."""
    p = argparse.ArgumentParser("FaceAnonyMixer anonymization")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--dataset", type=str, required=True, choices=list(datasets_dict.keys()))
    p.add_argument("--dataset-root", type=str, default=None)
    p.add_argument("--fake-nn-map", type=str, required=True)
    p.add_argument("--latent-space", type=str, default="W+", choices=["W+"])
    p.add_argument("-m", "--id-margin", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--optim", type=str, default="adam", choices=["sgd", "adam"])
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--lr-milestones", nargs="+", type=float, default=[0.75, 0.9])
    p.add_argument("--lr-gamma", type=float, default=0.8)
    p.add_argument("--lambda-id", type=float, default=10.0)
    p.add_argument("--lambda-attr", type=float, default=0.15)
    p.add_argument("--lambda-consistency", type=float, default=10.0)
    p.add_argument("--cuda", dest="cuda", action="store_true")
    p.add_argument("--no-cuda", dest="cuda", action="store_false")
    p.add_argument("--gpu-id", type=int, default=0)
    p.set_defaults(cuda=True)
    return p


# ── Interface & import isolation ──────────────────────────────────────────────


def test_import_protect_does_not_require_clip_or_lib(monkeypatch):
    for mod_name in ("clip", "lpips", "lib", "anonymize", "pair_unique", "create_fake_dataset"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    reloaded = importlib.reload(protect_mod)
    assert callable(reloaded.ensure_fake_pool)
    assert callable(reloaded.make_key_map)
    assert callable(reloaded.run_protection)
    assert "clip" not in sys.modules
    assert "lib" not in sys.modules


def test_public_function_signatures_match_spec():
    sig_pool = inspect.signature(ensure_fake_pool)
    assert list(sig_pool.parameters.keys()) == ["num_samples", "seed"]
    assert sig_pool.parameters["num_samples"].default == 2000
    assert sig_pool.parameters["seed"].default == 42

    sig_map = inspect.signature(make_key_map)
    assert list(sig_map.parameters.keys()) == ["variant", "pool", "key_seed", "mode"]
    assert sig_map.parameters["mode"].default == "per_identity"

    sig_run = inspect.signature(run_protection)
    assert list(sig_run.parameters.keys()) == [
        "variant",
        "key_map",
        "epochs",
        "lr",
        "lambda_id",
        "lambda_attr",
        "lambda_consistency",
        "seed",
    ]
    for kw_only in ("epochs", "lr", "lambda_id", "lambda_attr", "lambda_consistency", "seed"):
        assert sig_run.parameters[kw_only].kind == inspect.Parameter.KEYWORD_ONLY
    assert sig_run.parameters["epochs"].default == 50
    assert sig_run.parameters["lr"].default == 0.01
    assert sig_run.parameters["lambda_id"].default == 10.0
    assert sig_run.parameters["lambda_attr"].default == 0.15
    assert sig_run.parameters["lambda_consistency"].default == 10.0
    assert sig_run.parameters["seed"].default == 42


# ── ensure_fake_pool (B4, B5, pool_meta.json provenance) ──────────────────────


def test_ensure_fake_pool_disables_feature_extractors_records_seed_and_blocks_seed_change(
    isolated_env, monkeypatch
):
    calls: list[dict] = []
    fake_cfd = types.ModuleType("create_fake_dataset")

    def fake_main():
        argv = list(sys.argv[1:])
        calls.append(
            {
                "argv": argv,
                "rand": random.random(),
                "torch_rand": float(torch.rand(1).item()),
            }
        )
        pool_path = Path("datasets/fake/fake_dataset_stylegan2_ffhq1024-0.7-4")
        _create_fake_pool(pool_path, ["h0", "h1", "h2", "h3"], with_latent=True)

    fake_cfd.main = fake_main
    monkeypatch.setitem(sys.modules, "create_fake_dataset", fake_cfd)

    pool_dir = ensure_fake_pool(num_samples=4, seed=123)
    expected_dir = osp.join("datasets", "fake", "fake_dataset_stylegan2_ffhq1024-0.7-4")
    assert pool_dir == expected_dir
    assert len(calls) == 1
    argv = calls[0]["argv"]
    for flag in ("--no-clip", "--no-farl", "--no-dino", "--no-arcface"):
        assert flag in argv
    assert "--num-samples" in argv
    assert argv[argv.index("--num-samples") + 1] == "4"

    meta_file = Path(pool_dir) / protect_mod._POOL_META_FILENAME
    assert meta_file.is_file()
    assert json.loads(meta_file.read_text(encoding="utf-8")) == {
        "seed": 123,
        "num_samples": 4,
    }

    # Trap B4: place a key map inside pool_dir and call again with the SAME seed.
    map_inside_pool = Path(pool_dir) / "random_nn_map_v_per_identity_seed42.json"
    map_inside_pool.write_text('{"id0/0.jpg": "h0/image.jpg"}', encoding="utf-8")

    pool_dir_same = ensure_fake_pool(num_samples=4, seed=123)
    assert pool_dir_same == expected_dir
    assert len(calls) == 1
    assert map_inside_pool.is_file()

    # Calling again with a DIFFERENT seed must raise without returning or deleting the pool.
    with pytest.raises(RuntimeError, match="seed"):
        ensure_fake_pool(num_samples=4, seed=999)
    assert len(calls) == 1
    assert map_inside_pool.is_file()
    assert (Path(pool_dir) / "h0" / "latent_code_w+.pt").is_file()


def test_ensure_fake_pool_raises_when_complete_pool_lacks_provenance_file(
    isolated_env, monkeypatch
):
    fake_cfd = types.ModuleType("create_fake_dataset")
    called = []
    fake_cfd.main = lambda: called.append(True)
    monkeypatch.setitem(sys.modules, "create_fake_dataset", fake_cfd)

    pool_path = Path("datasets/fake/fake_dataset_stylegan2_ffhq1024-0.7-3")
    _create_fake_pool(pool_path, ["h0", "h1", "h2"], with_latent=True)

    with pytest.raises(RuntimeError, match=protect_mod._POOL_META_FILENAME) as exc_info:
        ensure_fake_pool(num_samples=3, seed=42)
    # Error message guides user on how to resolve (delete pool or write provenance JSON).
    assert "Delete" in str(exc_info.value) or "delete" in str(exc_info.value)
    assert not called
    assert (pool_path / "h0" / "image.jpg").is_file()


def test_ensure_fake_pool_regenerates_when_pool_incomplete_and_reproducible_seed(
    isolated_env, monkeypatch
):
    import shutil

    rng_samples: list[float] = []
    fake_cfd = types.ModuleType("create_fake_dataset")
    pool_path = Path("datasets/fake/fake_dataset_stylegan2_ffhq1024-0.7-4")

    def fake_main():
        rng_samples.append(float(torch.rand(1).item()))
        if pool_path.exists():
            shutil.rmtree(pool_path)
        _create_fake_pool(pool_path, ["h0", "h1", "h2", "h3"], with_latent=True)

    fake_cfd.main = fake_main
    monkeypatch.setitem(sys.modules, "create_fake_dataset", fake_cfd)

    # Create 3 valid + 1 missing latent_code_w+.pt when 4 are required -> must regenerate.
    _create_fake_pool(pool_path, ["h0", "h1", "h2"], with_latent=True)
    _create_fake_pool(pool_path, ["h3_incomplete"], with_latent=False)

    ensure_fake_pool(num_samples=4, seed=77)
    shutil.rmtree(pool_path)
    ensure_fake_pool(num_samples=4, seed=77)
    assert len(rng_samples) == 2
    assert rng_samples[0] == rng_samples[1]


def test_ensure_fake_pool_rejects_invalid_arguments():
    with pytest.raises(ValueError):
        ensure_fake_pool(num_samples=0)
    with pytest.raises(ValueError):
        ensure_fake_pool(num_samples=-5)
    with pytest.raises(TypeError):
        ensure_fake_pool(num_samples=10, seed=True)


# ── make_key_map (parity with pair_unique.py, shared mode, B1 naming) ─────────


@pytest.mark.parametrize("seed", [42, 43, 46])
def test_make_key_map_per_identity_matches_pair_unique_exactly(isolated_env, monkeypatch, seed):
    _install_clip_stub(monkeypatch)
    from utils.common import call_main

    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "celebahq_sub",
        {
            "id_003": ["0005.jpg", "0004.jpg"],
            "id_001": ["0001.jpg", "0002.png"],
            "id_002": ["0003.jpeg"],
        },
    )
    pool_dir = _create_fake_pool(
        isolated_env / "datasets" / "fake" / "pool_10",
        [f"fakehash_{i:02d}" for i in range(10)],
    )

    variant = "celebahq-subset-inv0"
    register_dataset(variant, str(dataset_root))

    # Run original pair_unique.py with the exact same seed.
    call_main(
        "pair_unique",
        [
            "--real-dataset",
            variant,
            "--fake-dataset-root",
            str(pool_dir),
            "--seed",
            str(seed),
        ],
    )
    orig_map_path = pool_dir / f"random_nn_map_{variant}.json"
    orig_map = json.loads(orig_map_path.read_text(encoding="utf-8"))

    # Run make_key_map in per_identity mode.
    key_map_path = make_key_map(variant, str(pool_dir), key_seed=seed, mode="per_identity")
    assert Path(key_map_path).parent == pool_dir
    assert Path(key_map_path).name == f"random_nn_map_{variant}_per_identity_seed{seed}.json"

    our_map = json.loads(Path(key_map_path).read_text(encoding="utf-8"))
    assert our_map == orig_map

    # Verify per-identity invariant: same person shares 1 fake face; different people differ.
    id1_faces = {our_map[osp.join("id_001", "0001.jpg")], our_map[osp.join("id_001", "0002.png")]}
    id2_faces = {our_map[osp.join("id_002", "0003.jpeg")]}
    id3_faces = {our_map[osp.join("id_003", "0004.jpg")], our_map[osp.join("id_003", "0005.jpg")]}
    assert len(id1_faces) == 1
    assert len(id3_faces) == 1
    assert len(id1_faces | id2_faces | id3_faces) == 3


def test_make_key_map_shared_mode_uses_single_fake_face(isolated_env, monkeypatch):
    _install_minimal_fake_lib(monkeypatch)

    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "vgg_sub",
        {
            "n000001": ["000001.jpg", "000002.jpg"],
            "n000002": ["000003.jpg"],
            "n000003": ["000004.jpg", "000005.jpg"],
        },
    )
    pool_dir = _create_fake_pool(
        isolated_env / "datasets" / "fake" / "pool_small",
        [f"hash_{i:02d}" for i in range(8)],
    )
    variant = "vggface2-subset-inv0"
    register_dataset(variant, str(dataset_root))

    map_42_path = make_key_map(variant, str(pool_dir), key_seed=42, mode="shared")
    map_43_path = make_key_map(variant, str(pool_dir), key_seed=43, mode="shared")

    assert Path(map_42_path).name == f"random_nn_map_{variant}_shared_seed42.json"
    assert Path(map_43_path).name == f"random_nn_map_{variant}_shared_seed43.json"
    assert Path(map_42_path).parent == pool_dir

    map_42 = json.loads(Path(map_42_path).read_text(encoding="utf-8"))
    map_43 = json.loads(Path(map_43_path).read_text(encoding="utf-8"))

    assert len(map_42) == 5
    unique_faces_42 = set(map_42.values())
    unique_faces_43 = set(map_43.values())
    assert len(unique_faces_42) == 1
    assert len(unique_faces_43) == 1
    assert unique_faces_42 != unique_faces_43


def test_make_key_map_validation_errors(isolated_env, monkeypatch):
    _install_minimal_fake_lib(monkeypatch)
    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "sub",
        {"id1": ["a.jpg"], "id2": ["b.jpg"], "id3": ["c.jpg"]},
    )
    tiny_pool = _create_fake_pool(isolated_env / "pool_tiny", ["only_one_fake"])
    register_dataset("sub-inv0", str(dataset_root))

    with pytest.raises(ValueError, match="Not enough fake identities"):
        make_key_map("sub-inv0", str(tiny_pool), key_seed=42, mode="per_identity")

    shared_path = make_key_map("sub-inv0", str(tiny_pool), key_seed=42, mode="shared")
    assert Path(shared_path).is_file()

    with pytest.raises(ValueError, match="Unsupported mode"):
        make_key_map("sub-inv0", str(tiny_pool), key_seed=42, mode="invalid_mode")

    with pytest.raises(KeyError):
        make_key_map("unknown-variant", str(tiny_pool), key_seed=42)


# ── run_protection (latents pre-checks, B1, B5, B6, provenance, count) ────────


def _install_mock_anonymize(monkeypatch, datasets_dict: dict[str, str], log: list[dict]):
    """Install a mock ``anonymize`` module mimicking ``Source/anonymize.py`` file behavior."""
    from utils.protect import _resolve_anon_exp_dir

    fake_anon = types.ModuleType("anonymize")

    def fake_main():
        parser = _build_mock_anonymize_parser(datasets_dict)
        args = parser.parse_args()
        args_dict = vars(args).copy()
        out_dir = _resolve_anon_exp_dir(args_dict)
        dataset_root = args.dataset_root or datasets_dict[args.dataset]
        train_dir = Path(dataset_root) / "train"
        out_data_dir = Path(out_dir) / "data"
        out_code_dir = Path(out_dir) / "latent_codes"

        pre_existing_data: dict[str, list[str]] = {}
        pre_existing_codes: dict[str, list[str]] = {}
        for id_dir in sorted(p for p in train_dir.iterdir() if p.is_dir()):
            d_sub = out_data_dir / id_dir.name
            c_sub = out_code_dir / id_dir.name
            pre_existing_data[id_dir.name] = (
                sorted(p.name for p in d_sub.iterdir()) if d_sub.is_dir() else []
            )
            pre_existing_codes[id_dir.name] = (
                sorted(p.name for p in c_sub.iterdir()) if c_sub.is_dir() else []
            )
            d_sub.mkdir(parents=True, exist_ok=True)
            c_sub.mkdir(parents=True, exist_ok=True)

            # Mirror anonymize.py's LatentCode.do_optim(): skip images that already have .pt
            for img_path in sorted(id_dir.iterdir()):
                if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                stem = img_path.stem
                pt_path = c_sub / f"{stem}.pt"
                jpg_path = d_sub / f"{stem}.jpg"
                if pt_path.exists():
                    continue
                pt_path.write_bytes(f"fresh-pt-{args.fake_nn_map}-{stem}".encode("utf-8"))
                jpg_path.write_bytes(f"fresh-jpg-{args.fake_nn_map}-{stem}".encode("utf-8"))

        log.append(
            {
                "args": args_dict,
                "out_dir": out_dir,
                "rand": random.random(),
                "torch_rand": float(torch.rand(1).item()),
                "pre_existing_data": pre_existing_data,
                "pre_existing_codes": pre_existing_codes,
                "meta_existed_during_run": (
                    Path(out_dir) / protect_mod._PROTECTION_META_FILENAME
                ).is_file(),
            }
        )

    fake_anon.main = fake_main
    monkeypatch.setitem(sys.modules, "anonymize", fake_anon)


def test_run_protection_raises_when_inversion_latents_missing(isolated_env, monkeypatch):
    fake_cfg = _install_minimal_fake_lib(monkeypatch)
    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "sub",
        {"id1": ["01.jpg", "02.jpg"], "id2": ["03.jpg"]},
    )
    pool_dir = _create_fake_pool(isolated_env / "datasets" / "fake" / "pool", ["f1", "f2"])
    variant = "celebahq-subset-inv0"
    register_dataset(variant, str(dataset_root))
    # Only create 01.pt; leave 02.pt and 03.pt missing.
    _create_inversion_latents(variant, ["01"])
    km = make_key_map(variant, str(pool_dir), key_seed=42)

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, fake_cfg.DATASETS, run_log)

    with pytest.raises(FileNotFoundError, match=r"Missing 2/3") as exc_info:
        run_protection(variant, km)
    assert "02.pt" in str(exc_info.value)
    assert len(run_log) == 0


def test_run_protection_raises_when_fake_latent_code_missing(isolated_env, monkeypatch):
    fake_cfg = _install_minimal_fake_lib(monkeypatch)
    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "sub",
        {"id1": ["01.jpg"]},
    )
    # Create image.jpg ONLY (no latent_code_w+.pt) in fake pool.
    pool_dir = _create_fake_pool(
        isolated_env / "datasets" / "fake" / "pool",
        ["f1"],
        with_latent=False,
    )
    variant = "sub-inv0"
    register_dataset(variant, str(dataset_root))
    _create_inversion_latents(variant, ["01"])
    km = make_key_map(variant, str(pool_dir), key_seed=42)

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, fake_cfg.DATASETS, run_log)

    with pytest.raises(FileNotFoundError, match=r"latent_code_w\+\.pt"):
        run_protection(variant, km)
    assert len(run_log) == 0


def test_run_protection_two_keys_produce_distinct_experiment_dirs(isolated_env, monkeypatch):
    _install_clip_stub(monkeypatch)
    from lib.auxiliary import anon_exp_dir
    from lib.config import DATASETS

    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "celebahq_sub",
        {
            "id_a": ["01.jpg", "02.jpg"],
            "id_b": ["03.jpg"],
        },
    )
    pool_dir = _create_fake_pool(
        isolated_env / "datasets" / "fake" / "pool",
        ["fh_1", "fh_2", "fh_3", "fh_4", "fh_5"],
    )
    variant = "celebahq-subset-inv0"
    register_dataset(variant, str(dataset_root))
    _create_inversion_latents(variant, ["01", "02", "03"])

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, DATASETS, run_log)

    km_key1 = make_key_map(variant, str(pool_dir), key_seed=42, mode="per_identity")
    km_key2 = make_key_map(variant, str(pool_dir), key_seed=43, mode="per_identity")
    km_shared = make_key_map(variant, str(pool_dir), key_seed=42, mode="shared")

    exp_key1 = run_protection(variant, km_key1, seed=42)
    exp_key2 = run_protection(variant, km_key2, seed=42)
    exp_ablation = run_protection(variant, km_shared, lambda_consistency=0, seed=42)

    assert exp_key1 != exp_key2
    assert exp_key1 != exp_ablation
    assert exp_key2 != exp_ablation
    assert len(run_log) == 3
    assert all(entry["meta_existed_during_run"] for entry in run_log)

    assert exp_key1 == anon_exp_dir(run_log[0]["args"])
    assert exp_key2 == anon_exp_dir(run_log[1]["args"])
    assert exp_ablation == anon_exp_dir(run_log[2]["args"])

    for exp_dir in (exp_key1, exp_key2, exp_ablation):
        assert (Path(exp_dir) / protect_mod._PROTECTION_META_FILENAME).is_file()
        assert (Path(exp_dir) / "data" / "id_a" / "01.jpg").is_file()
        assert (Path(exp_dir) / "data" / "id_a" / "02.jpg").is_file()
        assert (Path(exp_dir) / "data" / "id_b" / "03.jpg").is_file()


def test_run_protection_interrupted_run_resumes_same_seed_and_blocks_seed_change(
    isolated_env, monkeypatch
):
    fake_cfg = _install_minimal_fake_lib(monkeypatch)
    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "sub",
        {
            "id_complete": ["a1.jpg", "a2.jpg"],
            "id_partial_both": ["b1.jpg", "b2.jpg"],
            "id_partial_missing_jpg": ["c1.jpg", "c2.jpg"],
        },
    )
    pool_dir = _create_fake_pool(
        isolated_env / "datasets" / "fake" / "pool",
        ["f1", "f2", "f3", "f4"],
    )
    variant = "celebahq-subset-inv0"
    register_dataset(variant, str(dataset_root))
    _create_inversion_latents(variant, ["a1", "a2", "b1", "b2", "c1", "c2"])
    km = make_key_map(variant, str(pool_dir), key_seed=42, mode="per_identity")

    # Compute target experiment dir so the interrupted mock writes partial outputs there.
    parser = _build_mock_anonymize_parser(fake_cfg.DATASETS)
    parsed = parser.parse_args(["--dataset", variant, "--fake-nn-map", km])
    exp_dir = Path(protect_mod._resolve_anon_exp_dir(vars(parsed)))

    # Run 1: simulate an interrupted anonymize run that finishes 1 person, leaves 2 partial.
    interrupted_anon = types.ModuleType("anonymize")

    def interrupted_main():
        # Provenance file MUST already be written BEFORE anonymize.main() runs.
        assert (exp_dir / protect_mod._PROTECTION_META_FILENAME).is_file()
        for stem in ("a1", "a2"):
            p_jpg = exp_dir / "data" / "id_complete" / f"{stem}.jpg"
            p_pt = exp_dir / "latent_codes" / "id_complete" / f"{stem}.pt"
            p_jpg.parent.mkdir(parents=True, exist_ok=True)
            p_pt.parent.mkdir(parents=True, exist_ok=True)
            p_jpg.write_bytes(f"KEEP-JPG-{stem}".encode("utf-8"))
            p_pt.write_bytes(f"KEEP-PT-{stem}".encode("utf-8"))

        (exp_dir / "data" / "id_partial_both").mkdir(parents=True, exist_ok=True)
        (exp_dir / "latent_codes" / "id_partial_both").mkdir(parents=True, exist_ok=True)
        (exp_dir / "data" / "id_partial_both" / "b1.jpg").write_bytes(b"STALE-B1-JPG")
        (exp_dir / "latent_codes" / "id_partial_both" / "b1.pt").write_bytes(b"STALE-B1-PT")

        (exp_dir / "data" / "id_partial_missing_jpg").mkdir(parents=True, exist_ok=True)
        (exp_dir / "latent_codes" / "id_partial_missing_jpg").mkdir(parents=True, exist_ok=True)
        (exp_dir / "data" / "id_partial_missing_jpg" / "c1.jpg").write_bytes(b"STALE-C1-JPG")
        (exp_dir / "latent_codes" / "id_partial_missing_jpg" / "c1.pt").write_bytes(b"STALE-C1-PT")
        (exp_dir / "latent_codes" / "id_partial_missing_jpg" / "c2.pt").write_bytes(b"STALE-C2-PT")
        raise RuntimeError("Simulated Colab disconnect mid-identity")

    interrupted_anon.main = interrupted_main
    monkeypatch.setitem(sys.modules, "anonymize", interrupted_anon)

    with pytest.raises(RuntimeError, match="Simulated Colab disconnect"):
        run_protection(variant, km, seed=99)

    assert (exp_dir / protect_mod._PROTECTION_META_FILENAME).is_file()

    # Now install normal mock anonymize for resume attempts.
    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, fake_cfg.DATASETS, run_log)

    # Attempting to resume the interrupted run with a DIFFERENT seed is blocked before cleanup.
    with pytest.raises(RuntimeError, match="seed"):
        run_protection(variant, km, seed=100)
    assert len(run_log) == 0
    assert (exp_dir / "data" / "id_partial_both" / "b1.jpg").is_file()

    # Resuming with the SAME seed cleans incomplete identities, preserves complete ones, and succeeds.
    returned_dir = run_protection(variant, km, seed=99)
    assert Path(returned_dir) == exp_dir
    assert len(run_log) == 1

    seen = run_log[0]
    assert seen["pre_existing_data"]["id_complete"] == ["a1.jpg", "a2.jpg"]
    assert seen["pre_existing_codes"]["id_complete"] == ["a1.pt", "a2.pt"]
    assert seen["pre_existing_data"]["id_partial_both"] == []
    assert seen["pre_existing_codes"]["id_partial_both"] == []
    assert seen["pre_existing_data"]["id_partial_missing_jpg"] == []
    assert seen["pre_existing_codes"]["id_partial_missing_jpg"] == []

    assert (exp_dir / "data" / "id_complete" / "a1.jpg").read_bytes() == b"KEEP-JPG-a1"
    assert (exp_dir / "data" / "id_complete" / "a2.jpg").read_bytes() == b"KEEP-JPG-a2"
    assert (exp_dir / "latent_codes" / "id_complete" / "a1.pt").read_bytes() == b"KEEP-PT-a1"

    for id_name, stems in (
        ("id_partial_both", ("b1", "b2")),
        ("id_partial_missing_jpg", ("c1", "c2")),
    ):
        for stem in stems:
            assert (exp_dir / "data" / id_name / f"{stem}.jpg").read_bytes().startswith(
                b"fresh-jpg-"
            )
            assert (exp_dir / "latent_codes" / id_name / f"{stem}.pt").read_bytes().startswith(
                b"fresh-pt-"
            )

    # Re-running when 100% complete with matching provenance returns without re-invoking anonymize.
    returned_again = run_protection(variant, km, seed=99)
    assert Path(returned_again) == exp_dir
    assert len(run_log) == 1


def test_run_protection_blocks_seed_change_modified_pool_modified_inv_and_missing_meta(
    isolated_env, monkeypatch
):
    fake_cfg = _install_minimal_fake_lib(monkeypatch)
    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "sub",
        {"id1": ["01.jpg", "02.jpg"]},
    )
    pool_dir = _create_fake_pool(
        isolated_env / "datasets" / "fake" / "pool",
        ["f1", "f2"],
    )
    variant = "sub-inv0"
    register_dataset(variant, str(dataset_root))
    inv_dir = _create_inversion_latents(variant, ["01", "02"])
    km = make_key_map(variant, str(pool_dir), key_seed=42, mode="shared")

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, fake_cfg.DATASETS, run_log)

    exp_dir = Path(run_protection(variant, km, seed=42))
    assert len(run_log) == 1

    # 1) Changing seed on an existing completed folder is blocked.
    with pytest.raises(RuntimeError, match="seed"):
        run_protection(variant, km, seed=43)

    # 2) Modifying used fake pool latent_code_w+.pt content is blocked.
    mapped_val = next(iter(json.loads(Path(km).read_text(encoding="utf-8")).values()))
    used_fake_dir = Path(mapped_val).parent.name
    fake_pt_path = pool_dir / used_fake_dir / "latent_code_w+.pt"
    orig_fake_bytes = fake_pt_path.read_bytes()
    fake_pt_path.write_bytes(b"TAMPERED-POOL-LATENT")
    with pytest.raises(RuntimeError, match="latents_sha256"):
        run_protection(variant, km, seed=42)
    fake_pt_path.write_bytes(orig_fake_bytes)

    # 3) Modifying inversion latent content is blocked.
    inv_pt_path = inv_dir / "01.pt"
    orig_inv_bytes = inv_pt_path.read_bytes()
    inv_pt_path.write_bytes(b"TAMPERED-INV-LATENT")
    with pytest.raises(RuntimeError, match="latents_sha256"):
        run_protection(variant, km, seed=42)
    inv_pt_path.write_bytes(orig_inv_bytes)

    # 4) Modifying key_map JSON content in-place under same filename is blocked.
    orig_km_text = Path(km).read_text(encoding="utf-8")
    Path(km).write_text(orig_km_text + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="key_map_sha256"):
        run_protection(variant, km, seed=42)
    Path(km).write_text(orig_km_text, encoding="utf-8")

    # After restoring original files, same seed + inputs succeed again.
    assert Path(run_protection(variant, km, seed=42)) == exp_dir
    assert len(run_log) == 1

    # 5) Deleting protection_meta.json while results exist in exp_dir is blocked.
    meta_file = exp_dir / protect_mod._PROTECTION_META_FILENAME
    meta_file.unlink()
    with pytest.raises(RuntimeError, match=protect_mod._PROTECTION_META_FILENAME):
        run_protection(variant, km, seed=42)
    assert len(run_log) == 1


def test_run_protection_raises_when_output_count_differs_from_input(isolated_env, monkeypatch):
    fake_cfg = _install_minimal_fake_lib(monkeypatch)
    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "sub",
        {"id1": ["01.jpg", "02.jpg"]},
    )
    pool_dir = _create_fake_pool(isolated_env / "datasets" / "fake" / "pool", ["f1", "f2"])
    variant = "sub-inv0"
    register_dataset(variant, str(dataset_root))
    _create_inversion_latents(variant, ["01", "02"])
    km = make_key_map(variant, str(pool_dir), key_seed=42)

    broken_anon = types.ModuleType("anonymize")

    def broken_main():
        parser = _build_mock_anonymize_parser(fake_cfg.DATASETS)
        args = parser.parse_args()
        out_dir = Path(protect_mod._resolve_anon_exp_dir(vars(args)))
        out_id = out_dir / "data" / "id1"
        out_id.mkdir(parents=True, exist_ok=True)
        (out_id / "01.jpg").write_bytes(b"only-one")

    broken_anon.main = broken_main
    monkeypatch.setitem(sys.modules, "anonymize", broken_anon)

    with pytest.raises(RuntimeError, match="Protected image count mismatch"):
        run_protection(variant, km)


def test_run_protection_rejects_key_map_outside_fake_pool(isolated_env, monkeypatch):
    fake_cfg = _install_minimal_fake_lib(monkeypatch)
    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "sub",
        {"id1": ["01.jpg"]},
    )
    pool_dir = _create_fake_pool(isolated_env / "datasets" / "fake" / "pool", ["f1"])
    variant = "sub-inv0"
    register_dataset(variant, str(dataset_root))
    _create_inversion_latents(variant, ["01"])
    km_in_pool = make_key_map(variant, str(pool_dir), key_seed=42)

    outside_dir = isolated_env / "outside"
    outside_dir.mkdir()
    km_outside = outside_dir / Path(km_in_pool).name
    km_outside.write_text(Path(km_in_pool).read_text(encoding="utf-8"), encoding="utf-8")

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, fake_cfg.DATASETS, run_log)

    with pytest.raises(FileNotFoundError, match="trap B1"):
        run_protection(variant, str(km_outside))
    assert len(run_log) == 0


def test_run_protection_sets_seed_before_each_run(isolated_env, monkeypatch):
    fake_cfg = _install_minimal_fake_lib(monkeypatch)
    dataset_root = _create_real_dataset(
        isolated_env / "datasets" / "sub",
        {"id1": ["01.jpg"]},
    )
    pool_dir = _create_fake_pool(isolated_env / "datasets" / "fake" / "pool", ["f1", "f2"])
    variant = "sub-inv0"
    register_dataset(variant, str(dataset_root))
    _create_inversion_latents(variant, ["01"])
    km1 = make_key_map(variant, str(pool_dir), key_seed=42)
    km2 = make_key_map(variant, str(pool_dir), key_seed=43)

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, fake_cfg.DATASETS, run_log)

    run_protection(variant, km1, seed=777)
    run_protection(variant, km2, seed=777)
    assert len(run_log) == 2
    assert run_log[0]["rand"] == run_log[1]["rand"]
    assert run_log[0]["torch_rand"] == run_log[1]["torch_rand"]
