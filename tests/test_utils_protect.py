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
            (id_dir / fname).write_bytes(b"fake-jpeg-bytes")
    return base_dir


def _create_fake_pool(pool_dir: Path, fake_hashes: list[str], *, with_latent: bool = True) -> Path:
    """Create ``<pool_dir>/<hash>/image.jpg`` (and optionally ``latent_code_w+.pt``)."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    for h in fake_hashes:
        sample_dir = pool_dir / h
        sample_dir.mkdir(parents=True, exist_ok=True)
        (sample_dir / "image.jpg").write_bytes(b"fake-face-jpg")
        if with_latent:
            (sample_dir / "latent_code_w+.pt").write_bytes(b"fake-latent-pt")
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


# ── ensure_fake_pool (B4, B5, disabled feature extractors) ────────────────────


def test_ensure_fake_pool_disables_feature_extractors_and_fixes_seed(isolated_env, monkeypatch):
    calls: list[dict] = []
    fake_cfd = types.ModuleType("create_fake_dataset")

    def fake_main():
        argv = list(sys.argv[1:])
        # Capture RNG value right at the start of main() to verify trap B5 seeding.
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

    # Trap B4: place a key map inside pool_dir and call ensure_fake_pool again.
    # It must NOT re-invoke create_fake_dataset (which would rmtree the pool and map).
    map_inside_pool = Path(pool_dir) / "random_nn_map_v_per_identity_seed42.json"
    map_inside_pool.write_text('{"id0/0.jpg": "h0/image.jpg"}', encoding="utf-8")

    pool_dir_2 = ensure_fake_pool(num_samples=4, seed=999)
    assert pool_dir_2 == expected_dir
    assert len(calls) == 1
    assert map_inside_pool.is_file()


def test_ensure_fake_pool_regenerates_when_pool_incomplete_and_reproducible_seed(
    isolated_env, monkeypatch
):
    rng_samples: list[float] = []
    fake_cfd = types.ModuleType("create_fake_dataset")

    def fake_main():
        rng_samples.append(float(torch.rand(1).item()))

    fake_cfd.main = fake_main
    monkeypatch.setitem(sys.modules, "create_fake_dataset", fake_cfd)

    # Create 3 valid + 1 missing latent_code_w+.pt when 4 are required -> must regenerate.
    pool_path = Path("datasets/fake/fake_dataset_stylegan2_ffhq1024-0.7-4")
    _create_fake_pool(pool_path, ["h0", "h1", "h2"], with_latent=True)
    _create_fake_pool(pool_path, ["h3_incomplete"], with_latent=False)

    ensure_fake_pool(num_samples=4, seed=77)
    ensure_fake_pool(num_samples=4, seed=77)
    assert len(rng_samples) == 2
    assert rng_samples[0] == rng_samples[1]


def test_ensure_fake_pool_rejects_non_positive_samples():
    with pytest.raises(ValueError):
        ensure_fake_pool(num_samples=0)
    with pytest.raises(ValueError):
        ensure_fake_pool(num_samples=-5)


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
    # Even a pool with just 2 fake faces suffices for 3 identities in shared mode.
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

    # Insufficient fake faces for per_identity mode (1 < 3).
    with pytest.raises(ValueError, match="Not enough fake identities"):
        make_key_map("sub-inv0", str(tiny_pool), key_seed=42, mode="per_identity")

    # Shared mode succeeds with only 1 fake face.
    shared_path = make_key_map("sub-inv0", str(tiny_pool), key_seed=42, mode="shared")
    assert Path(shared_path).is_file()

    # Invalid mode.
    with pytest.raises(ValueError, match="Unsupported mode"):
        make_key_map("sub-inv0", str(tiny_pool), key_seed=42, mode="invalid_mode")

    # Unregistered dataset variant.
    with pytest.raises(KeyError):
        make_key_map("unknown-variant", str(tiny_pool), key_seed=42)


# ── run_protection (B1, B5, B6, output image count check) ─────────────────────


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
            }
        )

    fake_anon.main = fake_main
    monkeypatch.setitem(sys.modules, "anonymize", fake_anon)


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

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, DATASETS, run_log)

    km_key1 = make_key_map(variant, str(pool_dir), key_seed=42, mode="per_identity")
    km_key2 = make_key_map(variant, str(pool_dir), key_seed=43, mode="per_identity")
    km_shared = make_key_map(variant, str(pool_dir), key_seed=42, mode="shared")

    exp_key1 = run_protection(variant, km_key1, seed=42)
    exp_key2 = run_protection(variant, km_key2, seed=42)
    # Test integer 0 ablation weight (e.g. E8 lambda_consistency=0) matches anon_exp_dir hash.
    exp_ablation = run_protection(variant, km_shared, lambda_consistency=0, seed=42)

    assert exp_key1 != exp_key2
    assert exp_key1 != exp_ablation
    assert exp_key2 != exp_ablation
    assert len(run_log) == 3

    # Verify returned directory equals real lib.auxiliary.anon_exp_dir.
    assert exp_key1 == anon_exp_dir(run_log[0]["args"])
    assert exp_key2 == anon_exp_dir(run_log[1]["args"])
    assert exp_ablation == anon_exp_dir(run_log[2]["args"])

    # Both experiment directories hold all 3 protected images independently.
    for exp_dir in (exp_key1, exp_key2, exp_ablation):
        assert (Path(exp_dir) / "data" / "id_a" / "01.jpg").is_file()
        assert (Path(exp_dir) / "data" / "id_a" / "02.jpg").is_file()
        assert (Path(exp_dir) / "data" / "id_b" / "03.jpg").is_file()


def test_run_protection_cleans_incomplete_identities_and_keeps_complete_ones(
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
    km = make_key_map(variant, str(pool_dir), key_seed=42, mode="per_identity")

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, fake_cfg.DATASETS, run_log)

    # Compute the target experiment dir before populating partial resume state.
    parser = _build_mock_anonymize_parser(fake_cfg.DATASETS)
    parsed = parser.parse_args(["--dataset", variant, "--fake-nn-map", km])
    exp_dir = Path(protect_mod._resolve_anon_exp_dir(vars(parsed)))

    # 1) Complete identity: 2/2 .jpg and 2/2 .pt with sentinel bytes that must NOT be overwritten.
    for stem in ("a1", "a2"):
        p_jpg = exp_dir / "data" / "id_complete" / f"{stem}.jpg"
        p_pt = exp_dir / "latent_codes" / "id_complete" / f"{stem}.pt"
        p_jpg.parent.mkdir(parents=True, exist_ok=True)
        p_pt.parent.mkdir(parents=True, exist_ok=True)
        p_jpg.write_bytes(f"KEEP-JPG-{stem}".encode("utf-8"))
        p_pt.write_bytes(f"KEEP-PT-{stem}".encode("utf-8"))

    # 2) Incomplete identity #1: interrupted after saving 1 of 2 images.
    (exp_dir / "data" / "id_partial_both").mkdir(parents=True, exist_ok=True)
    (exp_dir / "latent_codes" / "id_partial_both").mkdir(parents=True, exist_ok=True)
    (exp_dir / "data" / "id_partial_both" / "b1.jpg").write_bytes(b"STALE-B1-JPG")
    (exp_dir / "latent_codes" / "id_partial_both" / "b1.pt").write_bytes(b"STALE-B1-PT")

    # 3) Incomplete identity #2: interrupted right after lc.save() of c2.pt before c2.jpg saved.
    (exp_dir / "data" / "id_partial_missing_jpg").mkdir(parents=True, exist_ok=True)
    (exp_dir / "latent_codes" / "id_partial_missing_jpg").mkdir(parents=True, exist_ok=True)
    (exp_dir / "data" / "id_partial_missing_jpg" / "c1.jpg").write_bytes(b"STALE-C1-JPG")
    (exp_dir / "latent_codes" / "id_partial_missing_jpg" / "c1.pt").write_bytes(b"STALE-C1-PT")
    (exp_dir / "latent_codes" / "id_partial_missing_jpg" / "c2.pt").write_bytes(b"STALE-C2-PT")

    returned_dir = run_protection(variant, km, seed=99)
    assert Path(returned_dir) == exp_dir
    assert len(run_log) == 1

    # Verify state observed by anonymize.main() right when it started:
    # id_complete was kept intact; both incomplete identities were cleaned completely.
    seen = run_log[0]
    assert seen["pre_existing_data"]["id_complete"] == ["a1.jpg", "a2.jpg"]
    assert seen["pre_existing_codes"]["id_complete"] == ["a1.pt", "a2.pt"]
    assert seen["pre_existing_data"]["id_partial_both"] == []
    assert seen["pre_existing_codes"]["id_partial_both"] == []
    assert seen["pre_existing_data"]["id_partial_missing_jpg"] == []
    assert seen["pre_existing_codes"]["id_partial_missing_jpg"] == []

    # Complete identity kept its original sentinel bytes untouched.
    assert (exp_dir / "data" / "id_complete" / "a1.jpg").read_bytes() == b"KEEP-JPG-a1"
    assert (exp_dir / "data" / "id_complete" / "a2.jpg").read_bytes() == b"KEEP-JPG-a2"
    assert (exp_dir / "latent_codes" / "id_complete" / "a1.pt").read_bytes() == b"KEEP-PT-a1"

    # Incomplete identities were regenerated with all images present.
    for id_name, stems in (
        ("id_partial_both", ("b1", "b2")),
        ("id_partial_missing_jpg", ("c1", "c2")),
    ):
        for stem in stems:
            jpg_bytes = (exp_dir / "data" / id_name / f"{stem}.jpg").read_bytes()
            pt_bytes = (exp_dir / "latent_codes" / id_name / f"{stem}.pt").read_bytes()
            assert jpg_bytes.startswith(b"fresh-jpg-")
            assert pt_bytes.startswith(b"fresh-pt-")

    # Re-running when 100% of identities are now complete skips invoking anonymize again.
    returned_again = run_protection(variant, km, seed=99)
    assert Path(returned_again) == exp_dir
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
    km = make_key_map(variant, str(pool_dir), key_seed=42)

    # Mock anonymize that writes only 1 of the 2 expected output images.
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
    km_in_pool = make_key_map(variant, str(pool_dir), key_seed=42)

    # Copy map outside pool_dir (violating trap B1: dirname(map) is no longer pool root).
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
    km1 = make_key_map(variant, str(pool_dir), key_seed=42)
    km2 = make_key_map(variant, str(pool_dir), key_seed=43)

    run_log: list[dict] = []
    _install_mock_anonymize(monkeypatch, fake_cfg.DATASETS, run_log)

    run_protection(variant, km1, seed=777)
    run_protection(variant, km2, seed=777)
    assert len(run_log) == 2
    assert run_log[0]["rand"] == run_log[1]["rand"]
    assert run_log[0]["torch_rand"] == run_log[1]["torch_rand"]
