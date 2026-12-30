"""Unit tests for ``Source/utils/common.py`` (CPU-only, no weights/network)."""

import json
from pathlib import Path
import random
import subprocess
import sys
import time
import types

import numpy as np
import pytest
import torch

from utils.common import (
    GpuTimer,
    call_main,
    print_env,
    register_dataset,
    save_run,
    set_seed,
)


def test_set_seed_reproducible():
    set_seed(123)
    seq1_py = [random.random() for _ in range(5)]
    seq1_np = np.random.rand(5)
    seq1_th = torch.rand(5)

    set_seed(123)
    seq2_py = [random.random() for _ in range(5)]
    seq2_np = np.random.rand(5)
    seq2_th = torch.rand(5)

    assert seq1_py == seq2_py
    assert np.array_equal(seq1_np, seq2_np)
    assert torch.equal(seq1_th, seq2_th)


def test_set_seed_different_seeds_differ():
    set_seed(42)
    a = torch.rand(5)
    set_seed(43)
    b = torch.rand(5)
    assert not torch.equal(a, b)


def test_set_seed_calls_cuda_when_available(monkeypatch):
    seen = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: seen.append(s))
    monkeypatch.setattr(
        torch.backends.cudnn, "deterministic", torch.backends.cudnn.deterministic
    )
    monkeypatch.setattr(
        torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark
    )
    set_seed(99)
    # torch.manual_seed() may also forward to manual_seed_all() when CUDA is mocked on.
    assert seen and set(seen) == {99}
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


def test_print_env_raises_without_gpu(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="Expected exactly 1 CUDA GPU, found 0"):
        print_env()
    out = capsys.readouterr().out
    assert "Python" in out
    assert "PyTorch" in out
    assert "GPUs" in out


def test_print_env_raises_with_multiple_gpus(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: types.SimpleNamespace(name="Mock GPU", total_memory=16 * 1024**3),
    )
    with pytest.raises(RuntimeError, match="Expected exactly 1 CUDA GPU, found 2"):
        print_env()


def test_print_env_single_gpu_returns_info(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: types.SimpleNamespace(name="Tesla T4", total_memory=15 * 1024**3),
    )
    info = print_env()
    out = capsys.readouterr().out
    assert info["gpu_count"] == 1
    assert info["gpu_name"] == "Tesla T4"
    assert info["vram_gb"] == pytest.approx(15.0, abs=0.01)
    assert "Tesla T4" in out
    assert "15.00 GB" in out


def test_register_dataset_uses_fake_lib_config(monkeypatch):
    fake_lib = types.ModuleType("lib")
    fake_lib.__path__ = []
    fake_config = types.ModuleType("lib.config")
    fake_config.DATASETS = {"celebahq": "datasets/celebahq"}
    fake_lib.config = fake_config

    monkeypatch.setitem(sys.modules, "lib", fake_lib)
    monkeypatch.setitem(sys.modules, "lib.config", fake_config)

    register_dataset("celebahq-subset-inv0", "datasets/raw_sub")
    assert fake_config.DATASETS["celebahq-subset-inv0"] == "datasets/raw_sub"

    # Re-registering updates the entry (used after inversion to point to aligned root).
    register_dataset("celebahq-subset-inv0", Path("datasets/aligned_sub"))
    assert fake_config.DATASETS["celebahq-subset-inv0"] == str(Path("datasets/aligned_sub"))


def test_register_dataset_rejects_empty_name():
    with pytest.raises(ValueError):
        register_dataset("", "datasets/x")


def test_call_main_passes_args_and_restores_argv(monkeypatch):
    captured = {}
    mod = types.ModuleType("_fake_script_ok")

    def fake_main():
        captured["argv"] = list(sys.argv)

    mod.main = fake_main
    monkeypatch.setitem(sys.modules, "_fake_script_ok", mod)

    original = list(sys.argv)
    call_main("_fake_script_ok", ["--dataset", "celebahq-subset-inv0", "--epochs", 5])
    assert captured["argv"] == [
        "_fake_script_ok",
        "--dataset",
        "celebahq-subset-inv0",
        "--epochs",
        "5",
    ]
    assert sys.argv == original


@pytest.mark.parametrize("exc", [RuntimeError("boom"), SystemExit(2)])
def test_call_main_restores_argv_on_error(monkeypatch, exc):
    mod = types.ModuleType("_fake_script_fail")

    def fake_main():
        assert sys.argv[1:] == ["--flag"]
        raise exc

    mod.main = fake_main
    monkeypatch.setitem(sys.modules, "_fake_script_fail", mod)

    original = list(sys.argv)
    with pytest.raises(type(exc)):
        call_main("_fake_script_fail", ["--flag"])
    assert sys.argv == original


def test_call_main_requires_callable_main(monkeypatch):
    mod = types.ModuleType("_fake_script_nomain")
    monkeypatch.setitem(sys.modules, "_fake_script_nomain", mod)
    with pytest.raises(AttributeError):
        call_main("_fake_script_nomain", [])


def test_save_run_writes_readable_json(tmp_path):
    out_dir = tmp_path / "logs" / "nested"
    path = save_run(
        name="exp E1/subset",
        params={"epochs": 50, "root": Path("datasets/celebahq")},
        metrics={"psr": np.float32(99.5), "scores": np.array([0.1, 0.2])},
        out_dir=str(out_dir),
    )
    assert Path(path).is_file()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["name"] == "exp E1/subset"
    assert "timestamp" in data
    assert isinstance(data["commit"], str) and len(data["commit"]) > 0
    assert data["env"]["python"]
    assert data["params"]["epochs"] == 50
    assert data["params"]["root"] == str(Path("datasets/celebahq"))
    assert data["metrics"]["psr"] == pytest.approx(99.5)
    assert data["metrics"]["scores"] == [0.1, 0.2]

    path2 = save_run("exp E1/subset", {}, {}, str(out_dir))
    assert path2 != path


def test_save_run_handles_git_failure(monkeypatch, tmp_path):
    def fail_run(*args, **kwargs):
        raise FileNotFoundError("git not found")

    monkeypatch.setattr(subprocess, "run", fail_run)
    path = save_run("no_git", {}, {}, str(tmp_path))
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    assert data["commit"] == "unknown"


def test_gpu_timer_cpu_and_exception(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with GpuTimer() as timer:
        time.sleep(0.02)
    assert timer.seconds >= 0.01
    assert timer.peak_vram_gb == 0.0

    with pytest.raises(ValueError, match="inner error"):
        with GpuTimer() as err_timer:
            time.sleep(0.01)
            raise ValueError("inner error")
    assert err_timer.seconds > 0.0
    assert err_timer.peak_vram_gb == 0.0


def test_gpu_timer_cuda_mock(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda: calls.append("reset")
    )
    monkeypatch.setattr(
        torch.cuda, "max_memory_allocated", lambda: 2 * 1024**3
    )

    with GpuTimer() as timer:
        pass
    assert calls == ["sync", "reset", "sync"]
    assert timer.peak_vram_gb == pytest.approx(2.0)
    assert timer.seconds >= 0.0
