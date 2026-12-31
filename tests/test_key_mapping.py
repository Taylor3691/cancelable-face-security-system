"""Test ánh xạ khoá z_f = S(k) — protect_face.py::_key_to_seed, _safe_key_tag
và models/genforce/models.py::_GenForceStyleGAN2.get_w (truncation trick).

Bài báo (Alg. 1, bước 2): lấy mẫu z_f trong W+ với k làm random seed.
Mã (protect_face.py): k -> seed 63-bit -> z ~ N(0, I) -> mapping -> truncation psi=0.7.
"""

import torch

from models.genforce.models import build_generator
from protect_face import _key_to_seed, _safe_key_tag


def test_integer_key_maps_to_same_integer_seed():
    assert _key_to_seed('42') == 42
    assert _key_to_seed('-1') == 0x7FFFFFFFFFFFFFFF   # bị mask về 63 bit dương


def test_string_key_maps_to_deterministic_63bit_seed():
    s1, s2 = _key_to_seed('my_secret_key'), _key_to_seed('my_secret_key')

    assert s1 == s2
    assert 0 <= s1 < 2 ** 63
    assert s1 != _key_to_seed('my_secret_key2')


def test_safe_key_tag_removes_unsafe_characters():
    assert _safe_key_tag('my key/../x') == 'my_key_.._x'
    assert _safe_key_tag('///') == 'key'


def test_same_key_gives_same_synthetic_code_with_truncation():
    G = build_generator(resolution=16, image_channels=3, z_space_dim=512,
                        w_space_dim=512, num_mapping_layers=8, latent_is_w=True).eval()
    G.truncation.w_avg.data = torch.randn(512)
    psi = 0.7

    def S(key):  # đúng các dòng trong protect_face.main
        gen = torch.Generator().manual_seed(_key_to_seed(key))
        z = torch.randn(1, G.dim_z if hasattr(G, 'dim_z') else 512, generator=gen)
        return z, G.get_w(z, truncation=psi)

    z1, w1 = S('42')
    z2, w2 = S('42')
    _, w3 = S('43')
    w_raw = G.mapping(z1)['w']
    expected = G.truncation.w_avg + psi * (w_raw - G.truncation.w_avg)

    assert torch.equal(w1, w2)                       # cùng key -> cùng z_f
    assert not torch.allclose(w1, w3)                # khác key -> khác z_f
    assert w1.shape == (1, G.n_latent, 512)          # lặp cho mọi tầng W+
    assert torch.allclose(w1[:, 0], expected, atol=1e-5)
    assert torch.allclose(w1[:, -1], expected, atol=1e-5)
