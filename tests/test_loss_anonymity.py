"""Test hàm mất mát ẩn danh L_anon — lib/id_loss.py::IDLoss.forward.

Bài báo, Eq. (2):  L_anon = max{0, cos(I(x_p), I(x_r)) - m}.
Mã nguồn tính trung bình trên batch: (1/n) * sum_i max(0, <f_hat_i, f_i> - m),
với f là embedding đã chuẩn hoá L2 (nên tích vô hướng = cosine).
"""

import torch
import torch.nn.functional as F

from conftest import make_without_weights
from lib.id_loss import IDLoss


def _make_idloss(margin):
    loss = make_without_weights(IDLoss)
    loss.id_margin = margin
    loss.id_transform = lambda x: x
    # Embedding giả = vector ảnh đã chuẩn hoá L2, giống đầu ra của ArcFace Backbone.
    loss.extract_feats = lambda x: F.normalize(x.flatten(1), dim=1)
    return loss


def test_anon_loss_equals_mean_cosine_with_zero_margin():
    # Input: 2 cặp ảnh (x_p, x_r) đã biết trước cosine.
    x_r = torch.tensor([[1.0, 0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0, 0.0]]).view(2, 1, 2, 2)
    x_p = torch.tensor([[1.0, 1.0, 0.0, 0.0],    # cos = 1/sqrt(2)
                        [0.0, 1.0, 0.0, 0.0]]).view(2, 1, 2, 2)  # cos = 0
    expected = (1 / 2 ** 0.5 + 0.0) / 2           # trung bình trên batch

    out = _make_idloss(margin=0.0)(x_p, x_r)

    assert torch.isclose(out, torch.tensor(expected), atol=1e-6)


def test_anon_loss_is_clamped_to_zero_below_margin():
    # cos = 0.5 < m = 0.6  ->  max(0, 0.5 - 0.6) = 0
    x_r = torch.tensor([[1.0, 0.0]]).view(1, 1, 1, 2)
    x_p = torch.tensor([[0.5, 3 ** 0.5 / 2]]).view(1, 1, 1, 2)

    out = _make_idloss(margin=0.6)(x_p, x_r)

    assert out.item() == 0.0


def test_anon_loss_gradient_flows_only_to_protected_image():
    x_r = torch.randn(1, 3, 2, 2, requires_grad=True)
    x_p = torch.randn(1, 3, 2, 2, requires_grad=True)

    out = _make_idloss(margin=-1.0)(x_p, x_r)   # m = -1 để không bị clamp
    out.backward()

    assert x_p.grad is not None and x_p.grad.abs().sum() > 0
    assert x_r.grad is None  # embedding của ảnh gốc được .detach()
