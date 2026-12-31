"""Shared utilities for FaceAnonyMixer reproduction experiments.

Covers seeding, environment checks, dynamic dataset registration (trap B7),
safe in-process invocation of original scripts, JSON run logging, and timing.
Trap codes (B1-B10) are listed in ``notebooks/experiment_plan.md``, Appendix A.
"""

from __future__ import annotations

from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for ``random``, ``numpy``, ``torch``, and CUDA.

    Args:
        seed: Non-negative integer seed (default: ``42``).

    Returns:
        None.

    Note:
        Addresses trap B5 (``create_fake_dataset.py`` and ``anonymize.py``
        do not fix random seeds internally).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _collect_env() -> dict[str, Any]:
    """Collect runtime environment metadata without raising on missing GPU."""
    cuda_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_available else 0
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_count": gpu_count,
    }
    if gpu_count >= 1:
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def print_env() -> dict:
    """Print Python, PyTorch, CUDA, and GPU/VRAM info; require exactly 1 GPU.

    Returns:
        Dict with keys ``python``, ``platform``, ``torch``, ``cuda``,
        ``gpu_count``, and (when a GPU is present) ``gpu_name`` and ``vram_gb``.

    Raises:
        RuntimeError: If the number of available CUDA GPUs is not exactly 1.
    """
    info = _collect_env()
    print(f"Python : {info['python']} ({info['platform']})")
    print(f"PyTorch: {info['torch']} | CUDA: {info['cuda']}")
    print(f"GPUs   : {info['gpu_count']}")
    if info["gpu_count"] >= 1:
        print(f"GPU[0] : {info['gpu_name']} ({info['vram_gb']:.2f} GB VRAM)")

    if info["gpu_count"] != 1:
        raise RuntimeError(
            f"Expected exactly 1 CUDA GPU, found {info['gpu_count']}."
        )
    return info


def register_dataset(variant: str, root: str) -> None:
    """Register or update a dataset variant entry in ``lib.config.DATASETS``.

    Imports ``lib.config`` inside the function so importing ``utils.common``
    does not trigger ``lib/__init__.py`` (which imports ``clip``).

    Args:
        variant: Dataset variant name, e.g. ``'celebahq-subset-inv0'``.
        root: Path to dataset root directory containing ``train/``.

    Returns:
        None.

    Note:
        Addresses trap B7 (original scripts build ``argparse`` ``choices``
        from ``DATASETS`` at call time).
    """
    if not variant or not isinstance(variant, str):
        raise ValueError("variant must be a non-empty string.")
    from lib.config import DATASETS

    DATASETS[variant] = str(root)


def call_main(module_name: str, argv: list[str]) -> None:
    """Invoke ``<module_name>.main()`` with temporary ``sys.argv``.

    Always restores the original ``sys.argv``, including when ``main()`` raises
    an exception or ``SystemExit``.

    Args:
        module_name: Importable module path, e.g. ``'anonymize'`` or
            ``'scripts.prepare_dataset'``.
        argv: CLI arguments excluding program name (``sys.argv[1:]``).

    Returns:
        None.

    Raises:
        AttributeError: If the target module has no callable ``main``.
    """
    module = importlib.import_module(module_name)
    main_fn = getattr(module, "main", None)
    if not callable(main_fn):
        raise AttributeError(f"Module '{module_name}' has no callable 'main'.")

    old_argv = sys.argv
    sys.argv = [module_name, *(str(arg) for arg in argv)]
    try:
        main_fn()
    finally:
        sys.argv = old_argv


def _get_git_commit() -> str:
    """Return current HEAD commit hash, or ``'unknown'`` if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _json_default(obj: Any) -> Any:
    """Serialize ``Path`` and NumPy scalars/arrays for JSON logs."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def save_run(name: str, params: dict, metrics: dict, out_dir: str) -> str:
    """Save an experiment run record as a UTF-8 JSON file.

    Args:
        name: Logical run identifier (sanitized for the filename).
        params: Hyperparameters and configuration dict.
        metrics: Measured metrics dict.
        out_dir: Output directory (created if missing).

    Returns:
        Path to the written JSON file.
    """
    os.makedirs(out_dir, exist_ok=True)
    now = datetime.now(timezone.utc)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "run"
    file_name = f"{safe_name}_{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    out_path = os.path.join(out_dir, file_name)

    payload = {
        "name": name,
        "timestamp": now.isoformat(),
        "commit": _get_git_commit(),
        "env": _collect_env(),
        "params": params,
        "metrics": metrics,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=_json_default)
    return out_path


class GpuTimer:
    """Context manager measuring wall-clock duration and peak CUDA VRAM.

    Attributes:
        seconds: Elapsed wall-clock time in seconds.
        peak_vram_gb: Peak allocated CUDA memory in GiB (``0.0`` on CPU).
    """

    def __init__(self) -> None:
        self.seconds: float = 0.0
        self.peak_vram_gb: float = 0.0
        self._start: float = 0.0
        self._cuda: bool = False

    def __enter__(self) -> "GpuTimer":
        self.seconds = 0.0
        self.peak_vram_gb = 0.0
        self._cuda = torch.cuda.is_available()
        if self._cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self._cuda:
            torch.cuda.synchronize()
            self.peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        self.seconds = time.perf_counter() - self._start
        return False
