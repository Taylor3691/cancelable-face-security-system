"""Unit tests for ``Source/utils/report.py`` and the notebooks (CPU-only)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import types
from unittest.mock import create_autospec
import zlib

import matplotlib
import matplotlib.figure

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import nbformat
import numpy as np
from PIL import Image
import pytest
import torch

from utils import report
from utils.metrics import d_sys, eer_auc


# ── report.py ─────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _no_gui(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    yield
    plt.close("all")


@pytest.mark.parametrize("table", [report.PAPER_TAB1, report.PAPER_TAB2])
def test_paper_psr_averages_match_transcribed_cells(table):
    for fmr in ("0.1%", "0.01%", "0.001%"):
        cells = [v for (d, _, f), v in table.items() if f == fmr and d != "average"]
        assert len(cells) == 8
        assert np.mean(cells) == pytest.approx(table[("average", "all", fmr)], abs=0.006)


def test_paper_tab4_and_tab6_transcription():
    assert len(report.PAPER_TAB4) == 24
    keys = [v for (name,), v in report.PAPER_TAB6.items() if name != "std"]
    assert np.mean(keys) == pytest.approx(93.51, abs=0.005)
    assert np.std(keys) == pytest.approx(report.PAPER_TAB6[("std",)], abs=0.005)


def test_show_table_prints_measured_paper_and_difference(capsys):
    rows = [
        {"dataset": "celebahq", "model": "ir152", "fmr": "0.1%", "measured": 90.0},
        {"dataset": "celebahq", "model": "ir152", "fmr": "0.01%", "measured": None},
        {"dataset": "celebahq", "model": "khac", "fmr": "0.1%", "measured": 1.0},
    ]
    assert report.show_table(rows, report.PAPER_TAB1, title="Bảng 1") is None
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Bảng 1"
    assert lines[1].split("  ")[0] == "dataset"
    assert lines[3].split() == ["celebahq", "ir152", "0.1%", "90.00", "95.47", "-5.47"]
    assert lines[4].split() == ["celebahq", "ir152", "0.01%", "Chưa", "chạy", "84.28", "–"]
    assert lines[5].split() == ["celebahq", "khac", "0.1%", "1.00", "–", "–"]


def test_show_table_without_paper_has_no_paper_columns(capsys):
    report.show_table([{"model": "ir152", "measured": 0.12345}], digits=3)
    out = capsys.readouterr().out
    assert "0.123" in out
    assert "Bài báo" not in out


@pytest.mark.parametrize(
    ("rows", "paper", "message"),
    [
        ([], None, "non-empty"),
        ([{"m": "a", "measured": 1}, {"m": "a", "measured": 2}], None, "Duplicate"),
        ([{"m": "a", "measured": 1}, {"x": "b", "measured": 2}], None, "columns"),
        ([{"m": "a", "measured": 1}], {("b",): 1.0}, "No row matches"),
    ],
)
def test_show_table_rejects_bad_input(rows, paper, message):
    with pytest.raises(ValueError, match=message):
        report.show_table(rows, paper)


def test_plot_roc_draws_perfectly_separated_curve(tmp_path):
    result = eer_auc(np.array([0.9, 0.8]), np.array([0.1, 0.2]))
    path = tmp_path / "figures" / "roc.png"
    report.plot_roc({"IR152": {"Ảnh gốc": result}}, title="ROC", save_path=str(path))
    line = plt.gcf().axes[0].lines[0]
    assert len(line.get_xdata()) >= 2
    assert np.all(line.get_xdata() > 0)
    assert "EER 0.000, AUC 1.000" in line.get_label()
    assert path.stat().st_size > 0


def test_plot_scores_and_unlinkability_have_one_panel_per_model():
    rng = np.random.default_rng(0)
    mated, non_mated = rng.normal(0.5, 0.1, 100), rng.normal(0.0, 0.1, 500)
    report.plot_scores(
        {m: {"Genuine": mated, "Impostor": non_mated} for m in ("a", "b")},
        thresholds={"a": 0.3},
    )
    assert len(plt.gcf().axes) == 2
    result = d_sys(mated, non_mated)
    report.plot_unlinkability({m: result for m in ("a", "b")})
    axes = plt.gcf().axes
    assert len(axes) == 4  # densities and D(s) on separate axes, never a twin axis
    assert f"D_sys = {result['d_sys']:.3f}" in axes[0].get_title()


def test_plots_reject_empty_panels_and_too_many_series():
    with pytest.raises(ValueError, match="non-empty"):
        report.plot_roc({})
    scores = np.arange(4.0)
    with pytest.raises(ValueError, match="1 to 3 series"):
        report.plot_scores({"a": {str(i): scores for i in range(4)}})


def test_show_grid_reads_images_and_validates_shape(tmp_path):
    path = tmp_path / "a.jpg"
    Image.new("RGB", (32, 32), (200, 10, 10)).save(path)
    report.show_grid([[str(path)] * 2], ["Gốc", "Bảo vệ"], row_titles=["id1"], size=16)
    assert len(plt.gcf().axes) == 2
    with pytest.raises(ValueError, match="2 paths per row"):
        report.show_grid([[str(path)]], ["Gốc", "Bảo vệ"])
    with pytest.raises(ValueError, match="row titles"):
        report.show_grid([[str(path)]], ["Gốc"], row_titles=["a", "b"])


# ── notebooks: static checks ──────────────────────────────────────────────────

NOTEBOOK_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOKS = sorted(NOTEBOOK_DIR.glob("*.ipynb"))
EXPERIMENT_NOTEBOOKS = [p for p in NOTEBOOKS if p.name != "00_prepare.ipynb"]


def _name(path):
    return path.stem


def _code_cells(path, scope="subset"):
    """Return code cell sources without ``!`` and ``%`` lines."""
    sources = []
    for cell in nbformat.read(path, as_version=4).cells:
        if cell.cell_type == "code":
            lines = cell.source.splitlines()
            kept = [line for line in lines if not line.lstrip().startswith(("!", "%"))]
            sources.append("\n".join(kept).replace('SCOPE = "subset"', f'SCOPE = "{scope}"'))
    return sources


def _tree(path):
    return ast.parse("\n\n".join(_code_cells(path)))


def _utils_calls(path):
    """Yield ``(name, function, call node)`` for every call to a ``utils`` function."""
    tree = _tree(path)
    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module.startswith("utils."):
            module = importlib.import_module(node.module)
            for alias in node.names:
                imported[alias.asname or alias.name] = getattr(module, alias.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in imported:
                yield node.func.id, imported[node.func.id], node


@pytest.mark.parametrize("path", NOTEBOOKS, ids=_name)
def test_notebook_is_valid_and_has_no_output(path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            assert cell.outputs == []
            assert cell.execution_count is None


@pytest.mark.parametrize("path", NOTEBOOKS, ids=_name)
def test_notebook_has_no_def_class_or_lambda(path):
    forbidden = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    found = [type(node).__name__ for node in ast.walk(_tree(path)) if isinstance(node, forbidden)]
    assert found == []


@pytest.mark.parametrize("path", NOTEBOOKS, ids=_name)
def test_notebook_starts_with_gpu_info_then_parameters(path):
    cells = [c.source for c in nbformat.read(path, as_version=4).cells if c.cell_type == "code"]
    assert cells[0].strip() == "!nvidia-smi"
    assert 'SCOPE = "subset"' in cells[1]
    assert "INV_STEPS = 0" in cells[1]
    assert "MAX_FACE_ERROR_RATE = 0.05" in cells[1]
    for source in cells[2:]:
        assigned = {
            target.id
            for node in ast.walk(ast.parse("\n".join(
                line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))
            )))
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        assert not assigned & {"SCOPE", "INV_STEPS", "SEED"}


@pytest.mark.parametrize("path", NOTEBOOKS, ids=_name)
def test_notebook_calls_match_real_signatures(path):
    calls = list(_utils_calls(path))
    assert calls
    for name, function, node in calls:
        assert not any(isinstance(arg, ast.Starred) for arg in node.args), name
        keywords = [keyword.arg for keyword in node.keywords]
        assert None not in keywords, f"{name}: ** hides argument names from this check"
        bound = inspect.signature(function).bind(*node.args, **dict.fromkeys(keywords))
        if name == "train_mapper":  # accepts **hp and rejects unknown names at run time
            from utils.attack import _DEFAULT_MAPPER_HP

            assert set(bound.arguments.get("hp", {})) <= set(_DEFAULT_MAPPER_HP)


@pytest.mark.parametrize("path", EXPERIMENT_NOTEBOOKS, ids=_name)
def test_experiment_notebook_registers_variants_before_protection(path):
    order = [name for name, _, node in sorted(_utils_calls(path), key=lambda c: c[2].lineno)]
    assert "run_inversion" in order
    first_protection = min(
        (order.index(n) for n in ("run_protection", "make_key_map") if n in order),
        default=len(order),
    )
    assert order.index("run_inversion") < first_protection


# ── notebooks: run every cell on CPU with heavy functions replaced ────────────

_IDS = [f"id{i}" for i in range(6)]
_STEMS_PER_ID = 3


def _write_faces(root, value):
    """Write a small image for every identity and stem under ``root``."""
    for i, id_name in enumerate(_IDS):
        os.makedirs(f"{root}/{id_name}", exist_ok=True)
        for j in range(_STEMS_PER_ID):
            Image.new("RGB", (16, 16), (value % 256, i * 20, j * 40)).save(
                f"{root}/{id_name}/{i}{j}.jpg"
            )


class _FakeGenerator(torch.nn.Module):
    dim_z = 8

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def get_w(self, z, truncation=1.0):
        return z.unsqueeze(1).repeat(1, 18, 1) * truncation

    def forward(self, w):
        return (w.mean(dim=(1, 2)).view(-1, 1, 1, 1) * self.scale).expand(-1, 3, 32, 32)


class _FakeLoss(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def forward(self, *images):
        return sum(image.mean() for image in images)


class _Colab:
    """Fake Colab session: records what the notebooks ask the heavy functions to do."""

    def __init__(self, monkeypatch, root):
        self.root = root
        self.protected: list[dict] = []
        self.caches: dict[str, tuple[str, str]] = {}
        self.face_errors = 0
        monkeypatch.chdir(root)
        monkeypatch.setattr(sys, "path", list(sys.path))
        monkeypatch.setattr(matplotlib.figure.Figure, "savefig", lambda *args, **kwargs: None)
        for name in ("KAGGLE_USERNAME", "KAGGLE_KEY", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"):
            monkeypatch.setenv(name, "")
        monkeypatch.setattr(os, "symlink", lambda src, dst, **kw: os.makedirs(dst, exist_ok=True))

        real_find_spec = importlib.util.find_spec
        optional = {"clip", "lpips", "face_alignment", "pytorch_fid", "gdown", "facenet_pytorch"}
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a: object() if name in optional else real_find_spec(name, *a),
        )
        for name, attributes in {
            "google": {},
            "google.colab": {
                "drive": types.SimpleNamespace(mount=lambda path: None),
                "userdata": types.SimpleNamespace(get=lambda name: "secret"),
            },
            "invert": {"_build_e4e": lambda device: object()},
            "lib": {"AttrLoss": _FakeLoss, "ConsistencyLoss": _FakeLoss, "IDLoss": _FakeLoss},
            "models": {},
            "models.load_generator": {"load_generator": lambda name, **kw: _FakeGenerator()},
        }.items():
            module = types.ModuleType(name)
            vars(module).update(attributes)
            monkeypatch.setitem(sys.modules, name, module)

        for module_name, names in {
            "common": ("call_main", "print_env"),
            "data": ("count_images", "prepare_subset", "prepare_threshold_set", "run_inversion"),
            "fr_models": ("download_fr_weights", "embed_folder"),
            "metrics": ("fid",),
            "protect": ("ensure_fake_pool", "make_key_map", "run_protection"),
            "attack": ("latent_replacement", "train_mapper"),
        }.items():
            module = importlib.import_module(f"utils.{module_name}")
            for name in names:
                monkeypatch.setattr(
                    module, name, create_autospec(getattr(module, name), side_effect=getattr(self, name))
                )

    def run(self, notebook, scope="subset"):
        """Execute every code cell of ``notebook`` in one namespace."""
        namespace = {}
        for i, source in enumerate(_code_cells(NOTEBOOK_DIR / notebook, scope)):
            exec(compile(source, f"{notebook}[code cell {i}]", "exec"), namespace)
            if "DRIVE_ROOT =" in source:
                namespace.update(DRIVE_ROOT=(self.root / "drive").as_posix(), DEVICE="cpu")
        return namespace

    # utils.common
    def call_main(self, module_name, argv):
        assert (module_name, argv) == ("download_pretrained", [])
        os.makedirs("models/pretrained", exist_ok=True)
        Path("models/pretrained/weights.pth").write_text("x")

    def print_env(self):
        return {"gpu_count": 1}

    # utils.data
    def count_images(self, root):
        from utils.data import _is_image_file

        base = Path(root, "train") if Path(root, "train").is_dir() else Path(root)
        counts = [sum(_is_image_file(f.name) for f in d.iterdir()) for d in base.iterdir() if d.is_dir()]
        return {
            "num_identities": len(counts),
            "num_images": sum(counts),
            "face_detection_errors": self.face_errors,
            "alignment_errors": 0,
            "min_images_per_identity": min(counts),
            "max_images_per_identity": max(counts),
        }

    def prepare_subset(self, dataset, scope):
        if dataset == "celebahq":
            Path("datasets/CelebAMask-HQ.zip").write_text("zip")
        _write_faces(f"datasets/{dataset}-{scope}/train", 10)
        return f"datasets/{dataset}-{scope}"

    def prepare_threshold_set(self, dataset, exclude_ids, n_images, seed=42):
        assert exclude_ids == set(_IDS)
        root = f"datasets/{dataset}-threshold-aligned-n{n_images}-seed{seed}-abc"
        _write_faces(root, 20)
        return root

    def run_inversion(self, variant, raw_root, num_steps):
        assert os.path.isdir(f"{raw_root}/train")
        inv_dir = f"datasets/inv_pivot/{variant}"
        for sub, suffix in (("latents", ".pt"), ("aligned", "_aligned.jpg"), ("reconstructed", "_recon.jpg")):
            os.makedirs(f"{inv_dir}/{sub}", exist_ok=True)
            for image in Path(raw_root, "train").glob("*/*.jpg"):
                Path(inv_dir, sub, image.stem + suffix).write_bytes(image.read_bytes())
        _write_faces(f"datasets/aligned/{variant}/train", 30)
        return f"datasets/aligned/{variant}"

    # utils.fr_models
    def download_fr_weights(self):
        from utils.fr_models import FR_NAMES

        return {name: {"path": "p", "sha256": "0", "license": "MIT"} for name in FR_NAMES}

    def embed_folder(self, root, model, cache=None, **kwargs):
        assert cache is not None
        assert self.caches.setdefault(cache, (root, model)) == (root, model)
        images = sorted(Path(root).glob("*/*.jpg"))
        assert images, f"embed_folder needs <root>/<id>/*.jpg, got {root}"
        rng = np.random.default_rng(zlib.crc32(f"{root}{model}".encode()))
        identity = {id_name: rng.normal(size=16) for id_name in _IDS}
        emb = np.stack([identity[p.parent.name] + rng.normal(size=16) for p in images])
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        return {
            "emb": emb.astype(np.float32),
            "ids": [p.parent.name for p in images],
            "stems": [p.stem for p in images],
            "fallback_count": 0,
        }

    # utils.metrics
    def fid(self, real_dir, fake_dir):
        assert real_dir.startswith("datasets/aligned/") and real_dir.endswith("/train")
        assert fake_dir.startswith("experiments/") and fake_dir.endswith("/data")
        return 1.0

    # utils.protect
    def ensure_fake_pool(self, num_samples=2000, seed=42):
        pool = f"datasets/fake/pool-{num_samples}"
        for name in ("a", "b"):
            os.makedirs(f"{pool}/{name}", exist_ok=True)
            Image.new("RGB", (16, 16)).save(f"{pool}/{name}/image.jpg")
        Path(pool, "pool_meta.json").write_text("{}")
        return pool

    def make_key_map(self, variant, pool, key_seed, mode="per_identity"):
        path = f"{pool}/random_nn_map_{variant}_{mode}_seed{key_seed}.json"
        entries = {f"{p.parent.name}/{p.name}": "a/image.jpg"
                   for p in Path(f"datasets/aligned/{variant}/train").glob("*/*.jpg")}
        Path(path).write_text(json.dumps(entries))
        return path

    def run_protection(self, variant, key_map, **kwargs):
        config = {"variant": variant, "key_map": key_map, **kwargs}
        if config not in self.protected:
            self.protected.append(config)
        digest = zlib.crc32(json.dumps(config, sort_keys=True).encode())
        _write_faces(f"experiments/{digest:08x}/data", digest)
        return f"experiments/{digest:08x}"

    # utils.attack
    def latent_replacement(self, variant, protected_dir, key_map, num_steps, out_dir):
        root = f"{out_dir}/latent_replacement/{variant}_steps{num_steps}/reconstructed"
        _write_faces(root, 40)
        return root

    def train_mapper(self, protected_dir, original_root, out_dir, folds=5, seed=42, **hp):
        root = f"{out_dir}/mapper/{Path(original_root).name}/reconstructed"
        _write_faces(root, 50)
        summary = {"epochs": hp["epochs"], "num_steps": 7, "final_l1_loss": 0.2, "val_l1_loss": 0.3}
        Path(root).with_name("folds.json").write_text(
            json.dumps({"fold_summaries": [{"fold": i, **summary} for i in range(folds)]})
        )
        return root


@pytest.fixture
def colab(monkeypatch, tmp_path):
    return _Colab(monkeypatch, tmp_path)


def test_prepare_notebook_runs_and_reuses_data(colab):
    from utils import data

    first = colab.run("00_prepare.ipynb")
    assert first["STEPS_TO_RUN"] == [0, 150]
    assert os.path.isfile("experiments/results/prepare_subset_inv0.json")
    assert os.path.isfile("experiments/results/prepare_subset_inv150.json")
    downloads = data.prepare_subset.call_count
    colab.run("00_prepare.ipynb")
    assert data.prepare_subset.call_count == downloads == 2


def test_prepare_notebook_stops_on_too_many_face_errors(colab):
    colab.face_errors = 2  # 2 of 18 images > 5%
    with pytest.raises(RuntimeError, match="không phát hiện được mặt"):
        colab.run("00_prepare.ipynb")
    assert not os.path.isfile("experiments/results/prepare_subset_inv0.json")


def test_experiment_notebooks_stop_without_previous_results(colab):
    with pytest.raises(FileNotFoundError, match="00_prepare.ipynb"):
        colab.run("01_single_key.ipynb")


@pytest.mark.filterwarnings("ignore:Number of impostor pairs")
@pytest.mark.parametrize("scope", ["subset", "full"])
def test_all_notebooks_run_in_order(colab, scope):
    colab.run("00_prepare.ipynb", scope)
    with pytest.raises(FileNotFoundError, match="01_single_key.ipynb"):
        colab.run("02_multi_key.ipynb", scope)
    for notebook in ("01_single_key", "02_multi_key", "03_ablation", "04_inversion_attack"):
        colab.run(f"{notebook}.ipynb", scope)
        plt.close("all")

    saved = {p.name.split("_")[0] for p in Path("experiments/results").glob("E*.json")}
    expected = {"E1", "E3", "E4", "E5", "E6", "E8-E10", "E11a", "E11b"}
    assert saved == (expected | {"E7"} if scope == "subset" else expected)

    # Every protected set: (dataset, key seed, key mode, lambda_id, lambda_attr, lambda_consistency).
    configs = {
        (
            c["variant"].split("-")[0],
            int(c["key_map"].split("_seed")[1].split(".")[0]),
            "shared" if "_shared_" in c["key_map"] else "per_identity",
            c["lambda_id"],
            c["lambda_attr"],
            c["lambda_consistency"],
        )
        for c in colab.protected
    }
    datasets = ("celebahq", "vggface2")
    full = {(ds, key, "per_identity", 10.0, 0.15, 10.0) for ds in datasets for key in (42, 43)}
    full.add(("celebahq", 42, "per_identity", 10.0, 0.15, 0))  # E8
    if scope == "subset":
        full |= {(ds, 42, "shared", 10.0, 0.15, 10.0) for ds in datasets}  # E3
        full |= {("celebahq", key, "per_identity", 10.0, 0.15, 10.0) for key in (44, 45, 46)}  # E7
        full.add(("celebahq", 42, "per_identity", 10.0, 0, 10.0))  # E9
        full.add(("celebahq", 42, "per_identity", 0, 0.15, 10.0))  # E10
    assert configs == full
    assert all(c["seed"] == 42 and c["epochs"] == 50 and c["lr"] == 0.01 for c in colab.protected)

    # One cache file per (folder, model): originals, thresholds, protected sets, and two attacks.
    assert len(set(colab.caches.values())) == len(colab.caches)


def test_all_notebooks_exist():
    assert [p.name for p in NOTEBOOKS] == [
        "00_prepare.ipynb",
        "01_single_key.ipynb",
        "02_multi_key.ipynb",
        "03_ablation.ipynb",
        "04_inversion_attack.ipynb",
    ]
