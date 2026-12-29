"""Test phép trộn latent (naive mixing) — lib/latent_code.py::LatentCode.

Bài báo, Eq. (1):  z_p = [ z_r^(0:2), z_f^(3:7), z_r^(8:17) ]   (18 tầng W+).
Mã nguồn còn đóng băng tầng 0-2 và 8-17, chỉ tối ưu tầng 3-7 (bài báo không nói).
"""

import os

import pytest
import torch

from lib.latent_code import LatentCode


def _codes():
    z_r = torch.zeros(1, 18, 512)                       # mã ảnh thật = 0
    z_f = torch.arange(18).float().view(1, 18, 1).expand(1, 18, 512).clone()  # tầng i có giá trị i
    return z_r, z_f


def test_forward_builds_equation_1_layout(tmp_path):
    z_r, z_f = _codes()

    z_p = LatentCode(z_r, z_f, img_id=0, out_code_dir=str(tmp_path))()

    assert z_p.shape == (1, 18, 512)
    assert torch.equal(z_p[:, 0:3], z_r[:, 0:3])      # tầng 0-2 từ ảnh thật
    assert torch.equal(z_p[:, 3:8], z_f[:, 3:8])      # tầng 3-7 từ key
    assert torch.equal(z_p[:, 8:18], z_r[:, 8:18])    # tầng 8-17 từ ảnh thật


def test_only_identity_layers_are_trainable_by_default(tmp_path):
    z_r, z_f = _codes()

    lc = LatentCode(z_r, z_f, img_id=0, out_code_dir=str(tmp_path))
    trainable = [p for p in lc.parameters() if p.requires_grad]

    assert len(trainable) == 1 and trainable[0].shape == (1, 5, 512)


def test_invalid_output_dir_raises(tmp_path):
    z_r, z_f = _codes()

    with pytest.raises(NotADirectoryError):
        LatentCode(z_r, z_f, img_id=0, out_code_dir=str(tmp_path / 'missing'))


def test_non_wplus_space_raises(tmp_path):
    z_r, z_f = _codes()

    with pytest.raises(NotImplementedError):
        LatentCode(z_r, z_f, img_id=0, out_code_dir=str(tmp_path), latent_space='S')


def test_save_then_do_optim_returns_false(tmp_path):
    z_r, z_f = _codes()
    lc = LatentCode(z_r, z_f, img_id='abc', out_code_dir=str(tmp_path))

    assert lc.do_optim() is True
    lc.save()

    assert os.path.isfile(tmp_path / 'abc.pt')
    assert lc.do_optim() is False
    assert torch.equal(torch.load(tmp_path / 'abc.pt'), lc().detach())
