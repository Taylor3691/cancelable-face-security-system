"""Test hàm mất mát bảo toàn danh tính L_idp — lib/cons_loss.py::ConsistencyLoss.forward.

Bài báo, Eq. (3):
    L_idp = 1/(N(N-1)) * sum_{i=1}^{N} sum_{j=i+1}^{N} || I(x_p^i) - I(x_p^j) ||_2
Mã nguồn: trung bình khoảng cách L2 trên các cặp i<j, tức chia cho N(N-1)/2.
=> Kết quả của mã gấp 2 lần Eq. (3). Hệ số 2 bị hấp thụ vào lambda, nên không
đổi hướng tối ưu, nhưng giá trị loss không khớp bài báo (xem test xfail cuối file).
"""

import itertools

import pytest
import torch

from conftest import make_without_weights
from lib.cons_loss import ConsistencyLoss


def _make_cons(extractor):
    loss = make_without_weights(ConsistencyLoss)
    loss.id_transform = lambda x: x
    loss.extract_feats = extractor
    return loss


def _pairwise_sum(feats):
    n = feats.shape[0]
    return sum(torch.norm(feats[i] - feats[j], p=2)
               for i, j in itertools.combinations(range(n), 2))


def test_idp_loss_equals_mean_pairwise_l2_distance(flatten_extractor):
    # Input: 3 "ảnh" có embedding (0,0), (3,4), (6,8)
    # Khoảng cách: 5, 10, 5  ->  trung bình 3 cặp = 20/3
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]]).view(3, 1, 1, 2)

    out = _make_cons(flatten_extractor)(x)

    assert torch.isclose(out, torch.tensor(20.0 / 3.0), atol=1e-5)


def test_idp_loss_is_zero_for_single_image(flatten_extractor):
    x = torch.randn(1, 3, 4, 4)

    out = _make_cons(flatten_extractor)(x)

    assert out.item() == 0.0


@pytest.mark.xfail(strict=True, reason=(
    'LỆCH BÀI BÁO: ConsistencyLoss chia cho N(N-1)/2 (trung bình các cặp i<j), '
    'còn Eq. (3) chia cho N(N-1) => giá trị mã = 2 x Eq. (3).'))
def test_idp_loss_matches_paper_equation_3(flatten_extractor):
    x = torch.randn(5, 3, 2, 2)
    n = x.shape[0]
    paper_value = _pairwise_sum(x.flatten(1)) / (n * (n - 1))

    out = _make_cons(flatten_extractor)(x)

    assert torch.isclose(out, paper_value, atol=1e-5)
