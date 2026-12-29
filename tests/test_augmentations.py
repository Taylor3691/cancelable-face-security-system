"""Test tạo biến thể cho L_idp — lib/augmentations.py::ImageAugmenter.

Bài báo (Alg. 1, bước 4): tạo N biến thể "khác tư thế, biểu cảm".
Mã: lật ngang, xoay ±10°, color jitter, crop 85-100% rồi resize (không đổi tư thế
hay biểu cảm thật sự).
"""

import random

import torch

from lib.augmentations import ImageAugmenter


def test_returns_n_views_with_same_shape_and_valid_range():
    img = torch.rand(1, 3, 32, 32) * 2 - 1      # ảnh trong [-1, 1]

    views = ImageAugmenter(n_augmentations=5)(img)

    assert len(views) == 5
    for v in views:
        assert v.shape == (1, 3, 32, 32)
        assert v.min() >= -1.0 - 1e-6 and v.max() <= 1.0 + 1e-6


def test_views_are_reproducible_with_fixed_seeds():
    img = torch.rand(3, 16, 16) * 2 - 1

    random.seed(1); torch.manual_seed(1)
    a = ImageAugmenter(n_augmentations=3)(img)
    random.seed(1); torch.manual_seed(1)
    b = ImageAugmenter(n_augmentations=3)(img)

    assert all(torch.equal(x, y) for x, y in zip(a, b))
