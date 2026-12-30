"""Test ghép danh tính thật–giả và các luồng lỗi khi nạp dữ liệu.

- pair_unique.py::main  : mỗi danh tính thật được gán ĐÚNG MỘT ảnh giả (= key).
- lib/celebahq.py::CelebAHQ : thiếu file nghịch đảo -> trả về tensor 0, KHÔNG báo lỗi.
"""

import json
import sys

import pytest
import torch
from PIL import Image

import pair_unique
from lib.celebahq import CelebAHQ


def _make_real(root, ids_to_count):
    for pid, n in ids_to_count.items():
        d = root / 'train' / pid
        d.mkdir(parents=True)
        for k in range(n):
            Image.new('RGB', (8, 8)).save(d / f'{pid}_{k}.jpg')


def _make_fake(root, n):
    for k in range(n):
        d = root / f'fake{k}'
        d.mkdir(parents=True)
        Image.new('RGB', (8, 8)).save(d / 'image.jpg')


def test_pair_unique_maps_each_identity_to_one_distinct_fake(tmp_path, monkeypatch):
    real, fake = tmp_path / 'real', tmp_path / 'fake'
    _make_real(real, {'p1': 2, 'p2': 3})
    _make_fake(fake, 4)
    monkeypatch.setattr(sys, 'argv', ['pair_unique.py', '--real-dataset', 'celebahq',
                                      '--real-dataset-root', str(real),
                                      '--fake-dataset-root', str(fake)])

    pair_unique.main()
    nn_map = json.loads((fake / 'random_nn_map_celebahq.json').read_text())

    assert len(nn_map) == 5
    p1 = {v for k, v in nn_map.items() if k.startswith('p1')}
    p2 = {v for k, v in nn_map.items() if k.startswith('p2')}
    assert len(p1) == 1 and len(p2) == 1 and p1 != p2


def test_pair_unique_raises_when_not_enough_fakes(tmp_path, monkeypatch):
    real, fake = tmp_path / 'real', tmp_path / 'fake'
    _make_real(real, {'p1': 1, 'p2': 1, 'p3': 1})
    _make_fake(fake, 2)
    monkeypatch.setattr(sys, 'argv', ['pair_unique.py', '--real-dataset', 'celebahq',
                                      '--real-dataset-root', str(real),
                                      '--fake-dataset-root', str(fake)])

    with pytest.raises(ValueError):
        pair_unique.main()


def test_celebahq_returns_zero_latent_when_inversion_missing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)              # không có datasets/inv_pivot/...
    _make_real(tmp_path / 'data_root', {'p1': 1})

    ds = CelebAHQ(root_dir=str(tmp_path / 'data_root'), inv=True,
                  dataset_name='celebahq')
    item = ds[0]

    assert torch.count_nonzero(item[6]) == 0          # img_recon_code toàn 0
    assert item[6].shape == (18, 512)


def test_celebahq_raises_when_nn_map_file_missing(tmp_path):
    _make_real(tmp_path / 'data_root', {'p1': 1})

    with pytest.raises(FileNotFoundError):
        CelebAHQ(root_dir=str(tmp_path / 'data_root'),
                 fake_nn_map=str(tmp_path / 'missing.json'))


def test_vggface2_same_filename_in_two_identities_shares_one_latent(tmp_path, monkeypatch):
    """Ghi nhận lỗi tiềm ẩn: latent nghịch đảo được lưu/đọc theo TÊN FILE (stem),
    không kèm thư mục danh tính. VGGFace2 có tên file trùng giữa các danh tính
    (vd. 0001_01.jpg) nên hai người khác nhau dùng chung một latent z_r."""
    from lib.vggface2 import VGGFace2
    monkeypatch.chdir(tmp_path)
    root = tmp_path / 'vgg'
    for pid in ('n1', 'n2'):
        d = root / 'train' / pid
        d.mkdir(parents=True)
        Image.new('RGB', (8, 8)).save(d / '0001_01.jpg')
    lat_dir = tmp_path / 'datasets' / 'inv_pivot' / 'vggface2' / 'latents'
    lat_dir.mkdir(parents=True)
    torch.save(torch.ones(18, 512), lat_dir / '0001_01.pt')

    ds = VGGFace2(root_dir=str(root), inv=True, dataset_name='vggface2')
    code_a, code_b = ds[0][5], ds[1][5]

    assert ds[0][1] != ds[1][1]                    # hai ảnh của hai người khác nhau
    assert torch.equal(code_a, code_b)             # nhưng nhận cùng một latent
