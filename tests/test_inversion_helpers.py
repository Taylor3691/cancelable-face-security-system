"""Test các hàm nghịch đảo GAN — invert.py::_get_latents, _pivot_tune, _generate_noise.

Bài báo (Alg. 1, bước 1): z_r = E(x_r) với E = e4e.
Mã: e4e + cộng latent_avg, rồi tinh chỉnh latent thêm 150 bước bằng
LPIPS + 0.1*MSE (hàm _pivot_tune; KHÔNG tinh chỉnh trọng số generator).
"""

import types

import torch
import torch.nn as nn

from invert import _generate_noise, _get_latents, _pivot_tune


def test_get_latents_adds_latent_avg():
    enc_out = torch.ones(2, 18, 512)
    e4e = types.SimpleNamespace(
        encoder=lambda x: enc_out.clone(),
        opts=types.SimpleNamespace(start_from_latent_avg=True),
        latent_avg=torch.full((18, 512), 2.0),
    )

    codes = _get_latents(e4e, torch.zeros(2, 3, 256, 256))

    assert codes.shape == (2, 18, 512)
    assert torch.all(codes == 3.0)


def test_get_latents_expands_2d_code_to_18_layers():
    e4e = types.SimpleNamespace(
        encoder=lambda x: torch.ones(1, 512),
        opts=types.SimpleNamespace(start_from_latent_avg=False),
        latent_avg=None,
    )

    codes = _get_latents(e4e, torch.zeros(1, 3, 256, 256))

    assert codes.shape == (1, 18, 512)


class _TinyG(nn.Module):
    """Generator giả: ảnh = trung bình các tầng latent, broadcast lên 3x256x256."""
    n_latent = 18

    def synthesis(self, latent):
        v = latent.mean(dim=(1, 2)).view(-1, 1, 1, 1)
        return {'image': v.expand(-1, 3, 256, 256)}


def test_pivot_tune_reduces_reconstruction_loss_and_keeps_shape():
    G = _TinyG()
    real = torch.full((1, 3, 256, 256), 0.5)
    w0 = torch.zeros(1, 18, 512)
    percept = lambda a, b: ((a - b) ** 2).mean(dim=(1, 2, 3))   # thay LPIPS

    def loss_of(w):
        img = G.synthesis(w)['image']
        return (percept(img, real).sum() + 0.1 * ((img - real) ** 2).mean()).item()

    w_opt = _pivot_tune(G, None, w0, real, num_steps=50, lr=0.05,
                        percept=percept, device='cpu')

    assert w_opt.shape == w0.shape and not w_opt.requires_grad
    assert loss_of(w_opt) < loss_of(w0)


def test_generate_noise_shapes_for_1024():
    noise = _generate_noise('cpu', resolution=1024)

    assert len(noise) == 18
    assert noise[0].shape == (1, 1, 4, 4) and noise[-1].shape == (1, 1, 1024, 1024)
