"""Evaluate CanFG recognizability (EER, AUC, TAR@FAR, ROC) and local PID protection.

Supports:
- Original PID verification (using pretrained FR backbone)
- Protected VID verification (using CanFG EM extractor)
- Cross-matrix (Q_i vs Q_j) verification (Table 4 / Supp. Table 1)
- Local PID protection proxy (cosine similarity & PSR between original and protected faces)
"""

import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torchvision import transforms

from premodels.irse import Backbone


def load_image_tensor(path: str, size: int = 112) -> torch.Tensor:
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    return tf(img)


def load_extractor(ckpt_path: str, device: torch.device, key: str = "EM") -> Backbone:
    model = Backbone(50, 0.6, "ir_se").to(device)
    state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and key in state:
        state = state[key]
    elif isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def extract_embeddings(
    model: Backbone,
    folder: str,
    filenames: list[str],
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    embs = []
    for i in range(0, len(filenames), batch_size):
        batch_files = filenames[i : i + batch_size]
        imgs = torch.stack([load_image_tensor(os.path.join(folder, f)) for f in batch_files]).to(device)
        feat = model(imgs)
        feat = F.normalize(feat, p=2, dim=1)
        embs.append(feat.cpu())
    return torch.cat(embs, dim=0)


def build_labels(n: int, split_mode: str, labels_file: str | None) -> np.ndarray:
    if labels_file:
        with open(labels_file, "r", encoding="utf-8") as f:
            labels = np.array([int(line.strip()) for line in f if line.strip()], dtype=np.int32)
        if len(labels) != n:
            raise ValueError(f"Expected {n} labels in {labels_file}, got {len(labels)}")
        return labels
    if split_mode == "half":
        half = n // 2
        return np.array([1] * half + [0] * (n - half), dtype=np.int32)
    if split_mode == "alternating":
        return np.array([1 if i % 2 == 0 else 0 for i in range(n)], dtype=np.int32)
    if split_mode == "positive_plus_shift":
        return np.array([1] * n + [0] * n, dtype=np.int32)
    raise ValueError(f"Unknown split_mode: {split_mode}")


def compute_pair_scores(emb_a: torch.Tensor, emb_b: torch.Tensor, split_mode: str) -> np.ndarray:
    pos_scores = (emb_a * emb_b).sum(dim=1)
    if split_mode == "positive_plus_shift":
        neg_scores = (emb_a * torch.roll(emb_b, shifts=1, dims=0)).sum(dim=1)
        return torch.cat([pos_scores, neg_scores], dim=0).numpy()
    return pos_scores.numpy()


def compute_verification_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
    auc = float(roc_auc_score(labels, scores))
    tar_001 = float(np.interp(0.01, fpr, tpr))
    tar_010 = float(np.interp(0.10, fpr, tpr))
    return {"eer": eer, "auc": auc, "tar@far=0.01": tar_001, "tar@far=0.1": tar_010}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CanFG verification & PID protection metrics")
    parser.add_argument("--pair_a", type=str, default="data/origian_protected_faces_pair/protect_face")
    parser.add_argument("--pair_b", type=str, default="data/origian_protected_faces_pair/protect_pair_face")
    parser.add_argument("--orig_a", type=str, default="data/origian_protected_faces_pair/original_face")
    parser.add_argument("--ckpt_a", type=str, default="premodels/seed85_anonymized_100_id_0_em_500_lp_10.pt")
    parser.add_argument("--ckpt_b", type=str, default=None, help="Optional second EM checkpoint for cross-Q evaluation")
    parser.add_argument("--fr_ckpt", type=str, default="premodels/model_ir_se50.pth")
    parser.add_argument("--split_mode", type=str, default="positive_plus_shift", choices=["half", "alternating", "positive_plus_shift"])
    parser.add_argument("--labels_file", type=str, default=None)
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--eval_pid_protection", action="store_true", help="Compute local ArcFace PSR proxy")
    parser.add_argument("--eval_orig_pid", action="store_true", help="Also evaluate Original PID EER/AUC/TAR on orig_a vs orig_b")
    parser.add_argument("--orig_b", type=str, default="data/origian_protected_faces_pair/original_pair_face")
    parser.add_argument("--pid_thresholds", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = sorted(list(set(os.listdir(args.pair_a)) & set(os.listdir(args.pair_b))))
    if args.max_pairs:
        files = files[: args.max_pairs]
    labels = build_labels(len(files), args.split_mode, args.labels_file)

    em_a = load_extractor(args.ckpt_a, device, key="EM")
    em_b = load_extractor(args.ckpt_b, device, key="EM") if args.ckpt_b else em_a

    emb_a = extract_embeddings(em_a, args.pair_a, files, device, args.batch_size)
    emb_b = extract_embeddings(em_b, args.pair_b, files, device, args.batch_size)
    scores = compute_pair_scores(emb_a, emb_b, args.split_mode)

    metrics = compute_verification_metrics(scores, labels)
    print(f"[VID Verification] pairs={len(files)} (eval={len(scores)}) | " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    if args.eval_orig_pid and os.path.isdir(args.orig_a) and os.path.isdir(args.orig_b):
        fr = load_extractor(args.fr_ckpt, device, key="state_dict")
        oa = extract_embeddings(fr, args.orig_a, files, device, args.batch_size)
        ob = extract_embeddings(fr, args.orig_b, files, device, args.batch_size)
        oscores = compute_pair_scores(oa, ob, args.split_mode)
        om = compute_verification_metrics(oscores, labels)
        print(f"[Orig PID Verif]  pairs={len(files)} (eval={len(oscores)}) | " + " | ".join(f"{k}={v:.4f}" for k, v in om.items()))

    if args.eval_pid_protection and os.path.isdir(args.orig_a):
        fr = load_extractor(args.fr_ckpt, device, key="state_dict")
        orig_emb = extract_embeddings(fr, args.orig_a, files, device, args.batch_size)
        prot_pid_emb = extract_embeddings(fr, args.pair_a, files, device, args.batch_size)
        pid_sim = (orig_emb * prot_pid_emb).sum(dim=1).numpy()
        psr_str = " | ".join(f"PSR@{t:.2f}={(pid_sim < t).mean():.4f}" for t in args.pid_thresholds)
        print(f"[Local PID Proxy] mean_cos={pid_sim.mean():.4f}±{pid_sim.std():.4f} | {psr_str}")


if __name__ == "__main__":
    main()
