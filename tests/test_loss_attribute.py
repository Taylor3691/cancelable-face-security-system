"""Test hàm mất mát bảo toàn thuộc tính L_attr — lib/attr_loss.py::AttrLoss.forward.

Bài báo, Eq. (4):  L_attr = || A(x_p) - A(x_r) ||_1  (A = FaRL).
Mã nguồn (chi tiết bài báo không nêu):
  1. Đưa ảnh từ [-1, 1] về [0, 1] (có clamp).
  2. Lấy TOÀN BỘ token của ViT (CLS + patch), không chỉ embedding cuối.
  3. Với mỗi token: nn.L1Loss (trung bình trị tuyệt đối), rồi CỘNG qua các token.
"""

import torch
import torch.nn as nn

from conftest import make_without_weights
from lib.attr_loss import AttrLoss


def _make_attr():
    loss = make_without_weights(AttrLoss)
    loss.feat_ext_transform = lambda x: x
    loss.l1 = nn.L1Loss()

    def fake_visual(x):
        # token giả: mỗi pixel là một token có chiều = số kênh -> (B, T, C)
        tokens = x.flatten(2).transpose(1, 2)
        return tokens[:, 0], tokens

    loss._extract_visual = fake_visual
    return loss


def test_attr_loss_sums_token_wise_mean_l1():
    # Input (đã ở [-1, 1]): 1 ảnh, 2 kênh, 2 pixel  -> 2 token, mỗi token 2 chiều
    y     = torch.tensor([[[[-1.0, 1.0]], [[0.0, 0.0]]]])   # [0,1]: token0=(0,0.5) token1=(1,0.5)
    y_hat = torch.tensor([[[[ 1.0, 1.0]], [[0.0, 1.0]]]])   # [0,1]: token0=(1,0.5) token1=(1,1.0)
    # token0: mean(|1-0|, |0.5-0.5|) = 0.5 ; token1: mean(|1-1|, |1-0.5|) = 0.25
    expected = 0.5 + 0.25

    out = _make_attr()(y_hat, y)

    assert torch.isclose(out, torch.tensor(expected), atol=1e-6)


def test_attr_loss_clamps_inputs_outside_range():
    y = torch.zeros(1, 1, 1, 1)
    y_hat_in_range = torch.ones(1, 1, 1, 1)
    y_hat_out_of_range = torch.full((1, 1, 1, 1), 5.0)  # bị clamp về 1.0

    loss = _make_attr()

    assert torch.isclose(loss(y_hat_out_of_range, y), loss(y_hat_in_range, y))
