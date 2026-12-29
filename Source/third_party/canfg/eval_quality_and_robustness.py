"""Evaluate CanFG visual quality (SSIM, FID), robustness, distance preservation, and runtime.

Covers:
- Visual quality: SSIM & FID (Table 5 / Supp. Table 2)
- Robustness: Gaussian noise, JPEG compression, Median filtering (Table 6 / Supp. Table 4)
- Distance preservation error between PID and VID pairs (Fig. 8 / Supp. Fig. 3)
- Generator & Extractor parameter count and inference latency (Supp. Table 5)
"""

import argparse
import io
import os
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import linalg
from skimage.metrics import structural_similarity as ssim
from torchvision import models, transforms

from CanFG import Generator
from eval_recognition import build_labels, compute_pair_scores, compute_verification_metrics, load_extractor


def load_rgb_uint8(path: str, size: int = 128) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR))


def apply_corruption(img_u8: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return img_u8
    if mode == "gaussian":
        noise = np.random.normal(0, 10.0, img_u8.shape)
        return np.clip(img_u8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if mode == "jpeg":
        buf = io.BytesIO()
        Image.fromarray(img_u8).save(buf, format="JPEG", quality=50)
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"))
    if mode == "median":
        return cv2.medianBlur(img_u8, 3)
    raise ValueError(f"Unknown corruption mode: {mode}")


def compute_ssim(orig_dir: str, prot_dir: str, files: list[str]) -> float:
    scores = []
    for f in files:
        im1 = load_rgb_uint8(os.path.join(orig_dir, f))
        im2 = load_rgb_uint8(os.path.join(prot_dir, f))
        scores.append(ssim(im1, im2, channel_axis=2, data_range=255))
    return float(np.mean(scores))


@torch.no_grad()
def compute_fid(orig_dir: str, prot_dir: str, files: list[str], device: torch.device, batch_size: int = 32) -> float:
    inception = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
    inception.fc = nn.Identity()
    inception = inception.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    def get_feats(folder: str) -> np.ndarray:
        feats = []
        for i in range(0, len(files), batch_size):
            batch = torch.stack([tf(Image.open(os.path.join(folder, f)).convert("RGB")) for f in files[i : i + batch_size]]).to(device)
            feats.append(inception(batch).cpu().numpy())
        return np.concatenate(feats, axis=0)

    f1 = get_feats(orig_dir)
    f2 = get_feats(prot_dir)
    mu1, sig1 = f1.mean(axis=0), np.cov(f1, rowvar=False)
    mu2, sig2 = f2.mean(axis=0), np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sig1 @ sig2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sig1 + sig2 - 2.0 * covmean))


@torch.no_grad()
def eval_robustness_and_distance(
    orig_a: str,
    orig_b: str,
    prot_a: str,
    prot_b: str,
    files: list[str],
    labels: np.ndarray,
    em_ckpt: str,
    fr_ckpt: str,
    device: torch.device,
    split_mode: str = "positive_plus_shift",
) -> None:
    em = load_extractor(em_ckpt, device, key="EM")
    fr = load_extractor(fr_ckpt, device, key="state_dict")
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    def embed_folder(model, folder: str, corruption: str = "none") -> torch.Tensor:
        embs = []
        for i in range(0, len(files), 32):
            imgs = []
            for f in files[i : i + 32]:
                arr = apply_corruption(load_rgb_uint8(os.path.join(folder, f), size=112), corruption)
                imgs.append(tf(Image.fromarray(arr)))
            t = torch.stack(imgs).to(device)
            embs.append(F.normalize(model(t), p=2, dim=1).cpu())
        return torch.cat(embs, dim=0)

    for mode in ["none", "gaussian", "jpeg", "median"]:
        ea = embed_folder(em, prot_a, mode)
        eb = embed_folder(em, prot_b, mode)
        scores = compute_pair_scores(ea, eb, split_mode)
        m = compute_verification_metrics(scores, labels)
        print(f"[Robustness:{mode}] EER={m['eer']:.4f} | AUC={m['auc']:.4f}")

    # Distance preservation error (PID vs VID)
    pid_a = embed_folder(fr, orig_a, "none")
    pid_b = embed_folder(fr, orig_b, "none")
    vid_a = embed_folder(em, prot_a, "none")
    vid_b = embed_folder(em, prot_b, "none")

    pid_cos = 1.0 - (pid_a * pid_b).sum(dim=1)
    vid_cos = 1.0 - (vid_a * vid_b).sum(dim=1)
    pid_euc = (pid_a - pid_b).norm(p=2, dim=1)
    vid_euc = (vid_a - vid_b).norm(p=2, dim=1)
    print(f"[Distance Preservation] CosMAE={(pid_cos - vid_cos).abs().mean():.4f} | EucMAE={(pid_euc - vid_euc).abs().mean():.4f}")


@torch.no_grad()
def benchmark_runtime(device: torch.device, iters: int = 50) -> None:
    gen = Generator().to(device).eval()
    n_params = sum(p.numel() for p in gen.parameters()) / 1e6
    x = torch.randn(1, 3, 128, 128, device=device)
    for _ in range(5):
        _ = gen(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = gen(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / iters
    print(f"[Model Efficiency] G_params={n_params:.2f}M | avg_infer_time={elapsed:.5f}s/img")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CanFG quality, robustness, distance preservation, and speed")
    parser.add_argument("--orig_a", type=str, default="data/origian_protected_faces_pair/original_face")
    parser.add_argument("--orig_b", type=str, default="data/origian_protected_faces_pair/original_pair_face")
    parser.add_argument("--prot_a", type=str, default="data/origian_protected_faces_pair/protect_face")
    parser.add_argument("--prot_b", type=str, default="data/origian_protected_faces_pair/protect_pair_face")
    parser.add_argument("--ckpt", type=str, default="premodels/seed85_anonymized_100_id_0_em_500_lp_10.pt")
    parser.add_argument("--fr_ckpt", type=str, default="premodels/model_ir_se50.pth")
    parser.add_argument("--split_mode", type=str, default="positive_plus_shift", choices=["half", "alternating", "positive_plus_shift"])
    parser.add_argument("--labels_file", type=str, default=None)
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--skip_fid", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(list(set(os.listdir(args.orig_a)) & set(os.listdir(args.prot_a))))
    if args.max_pairs:
        files = files[: args.max_pairs]
    labels = build_labels(len(files), args.split_mode, args.labels_file)

    print(f"[Visual Quality] SSIM={compute_ssim(args.orig_a, args.prot_a, files):.4f}")
    if not args.skip_fid:
        print(f"[Visual Quality] FID={compute_fid(args.orig_a, args.prot_a, files, device):.4f}")

    eval_robustness_and_distance(args.orig_a, args.orig_b, args.prot_a, args.prot_b, files, labels, args.ckpt, args.fr_ckpt, device, args.split_mode)
    benchmark_runtime(device)


if __name__ == "__main__":
    main()
