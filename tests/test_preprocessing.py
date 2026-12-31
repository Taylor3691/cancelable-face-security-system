"""Test tiền xử lý / căn chỉnh khuôn mặt — lib/aligner.py.

Bài báo: căn chỉnh và cắt bằng MTCNN.
Mã: face_alignment (bộ phát hiện SFD, 68 landmark) + khung cắt kiểu FFHQ;
nếu không tìm thấy mặt thì lặng lẽ cắt giữa ảnh (centre crop).
"""

import numpy as np
import pytest

from lib.aligner import FaceAligner, _ffhq_quad_from_68


def _synthetic_landmarks():
    lm = np.zeros((68, 2), dtype=np.float64)
    lm[36:42] = [40.0, 50.0]     # mắt trái
    lm[42:48] = [60.0, 50.0]     # mắt phải
    lm[48] = [44.0, 80.0]        # khoé miệng trái
    lm[54] = [56.0, 80.0]        # khoé miệng phải
    return lm


def test_ffhq_quad_is_square_and_centered_as_ffhq_rule():
    quad = _ffhq_quad_from_68(_synthetic_landmarks())
    # eye_avg=(50,50), eye_to_mouth=(0,30) -> tâm c = (50, 53)
    # |x| = max(|eye_to_eye|*2 = 40, |eye_to_mouth|*1.8 = 54) = 54
    center = quad.mean(axis=0)
    sides = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]

    assert np.allclose(center, [50.0, 53.0], atol=1e-4)
    assert np.allclose(sides, 108.0, atol=1e-3)          # cạnh = 2*|x|


def test_ffhq_quad_raises_on_degenerate_landmarks():
    with pytest.raises(ValueError):
        _ffhq_quad_from_68(np.zeros((68, 2)))


def test_centre_crop_fallback_returns_square_output():
    aligner = FaceAligner.__new__(FaceAligner)
    aligner.output_size = 256
    img = np.random.randint(0, 255, (300, 500, 3), dtype=np.uint8)

    out = aligner._centre_crop(img)

    assert out.shape == (256, 256, 3) and out.dtype == np.uint8


def test_warp_maps_quad_to_output_size():
    aligner = FaceAligner.__new__(FaceAligner)
    aligner.output_size = 64
    img = np.zeros((200, 200, 3), dtype=np.uint8)

    out = aligner._warp(img, _ffhq_quad_from_68(_synthetic_landmarks()))

    assert out.shape == (64, 64, 3)
