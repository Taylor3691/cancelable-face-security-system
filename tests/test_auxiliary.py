"""Test hàm phụ trợ — lib/auxiliary.py::tensor2image, anon_exp_dir;
anonymize.py::_build_optimizer và lịch học MultiStepLR; lib/collate_fn.py."""

import os

import numpy as np
import torch
from torch.optim.lr_scheduler import MultiStepLR

from anonymize import _build_optimizer
from lib.auxiliary import anon_exp_dir, tensor2image
from lib.collate_fn import collate_fn


def test_tensor2image_maps_minus1_1_to_0_255():
    t = torch.tensor([-1.0, 0.0, 1.0]).view(1, 1, 3).expand(3, 1, 3)

    arr = np.array(tensor2image(t, adaptive=False))

    assert arr.shape == (1, 3, 3)
    assert arr[0, :, 0].tolist() == [0, 127, 255]


def test_tensor2image_adaptive_stretches_to_full_range():
    # Ảnh chỉ nằm trong [0.2, 0.4] vẫn bị kéo giãn ra [0, 255] khi adaptive=True
    t = torch.tensor([0.2, 0.4]).view(1, 1, 2).expand(3, 1, 2)

    arr = np.array(tensor2image(t, adaptive=True))

    assert arr[0, 0, 0] == 0 and arr[0, 1, 0] == 254   # 255*(1-1e-8) -> 254 sau ép kiểu


def test_anon_exp_dir_is_deterministic_and_ignores_runtime_flags(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base = {'epochs': 50, 'lr': 0.01, 'verbose': False, 'cuda': True, 'gpu_id': 0}

    d1 = anon_exp_dir(base)
    d2 = anon_exp_dir({**base, 'verbose': True, 'gpu_id': 3})
    d3 = anon_exp_dir({**base, 'lr': 0.02})

    assert d1 == d2 and d1 != d3
    assert os.path.isdir(d1)


def test_build_optimizer_and_lr_schedule_match_defaults():
    p = [torch.nn.Parameter(torch.zeros(1))]
    opt = _build_optimizer(p, 'adam', 0.01)
    sched = MultiStepLR(opt, milestones=[int(m * 50) for m in (0.75, 0.9)], gamma=0.8)

    for _ in range(50):
        opt.step(); sched.step()

    assert isinstance(opt, torch.optim.Adam)
    assert isinstance(_build_optimizer(p, 'sgd', 0.01), torch.optim.SGD)
    assert abs(opt.param_groups[0]['lr'] - 0.01 * 0.8 ** 2) < 1e-12   # giảm ở bước 37 và 45


def test_collate_fn_stacks_tensors_and_keeps_strings():
    batch = [[torch.zeros(2), 'a.jpg'], [torch.ones(2), 'b.jpg']]

    tensors, paths = collate_fn(batch)

    assert tensors.shape == (2, 2) and paths == ['a.jpg', 'b.jpg']
