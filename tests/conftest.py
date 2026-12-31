"""Pytest configuration: make ``Source/`` importable as the top-level root."""

from pathlib import Path
import sys

SOURCE_DIR = Path(__file__).resolve().parent.parent / "Source"
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))
"""Cấu hình chung cho bộ unit test của FaceAnonyMixer (Source/).

- Thêm thư mục Source/ vào sys.path để import được các module gốc.
- Nếu máy chưa cài `lpips` hoặc `clip` (hai thư viện nặng, cần tải trọng số),
  thay bằng module rỗng. Các test ở đây không gọi tới hai thư viện này:
  chúng chỉ cần import được file nguồn.
- Các mạng có trọng số pretrained (ArcFace, FaRL, e4e, StyleGAN2) KHÔNG được
  tải. Test kiểm tra phần tính toán của từng hàm bằng bộ trích đặc trưng giả
  (stub) có đầu ra biết trước, để so với giá trị tính tay.
"""

import os
import sys
import types
import importlib

import pytest
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE_DIR = os.path.join(ROOT, 'Source')
if SOURCE_DIR not in sys.path:
    sys.path.insert(0, SOURCE_DIR)

for _name in ('lpips', 'clip'):
    try:
        importlib.import_module(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)


def make_without_weights(cls):
    """Tạo instance của một nn.Module mà không chạy __init__ (không tải trọng số)."""
    obj = cls.__new__(cls)
    nn.Module.__init__(obj)
    return obj


@pytest.fixture
def flatten_extractor():
    """Bộ trích đặc trưng giả: làm phẳng ảnh thành vector, không chuẩn hoá."""
    return lambda x: x.flatten(1)


@pytest.fixture(autouse=True)
def _fixed_seed():
    torch.manual_seed(0)
    yield
