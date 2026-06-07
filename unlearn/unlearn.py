"""Targeted unlearning of a single supplier from the base classifier.

Method: NegGrad+ with a KL anchor.
  - On the forget supplier (A): gradient *ascent* on cross-entropy.
  - On the retain supplier (B): KL anchor to a frozen copy of the base
    model. Without this anchor, B's accuracy collapses immediately
    because B is a near-duplicate of A — that's the whole problem.

Backbone-agnostic. Operates on whatever parameters require_grad — for the
LFM2-VL backbone, this is just the classifier head; for ResNet18 it's all
weights.

Run:

    python -m unlearn.unlearn --target A
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from audit._demo import maybe_subsample
from unlearn.backbones import IMG, build_model
from unlearn.train_base import CKPT as BASE_CKPT

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"

EPOCHS = int(os.environ.get("WASURERU_UNLEARN_EPOCHS", "3"))
BATCH = 16
LR_FORGET = 1e-4
KL_WEIGHT = 4.0


def _tfm() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def _supplier_dirs(target: str) -> tuple[Path, Path]:
    if target.upper() == "A":
        return DATA / "supplier_A", DATA / "supplier_B"
    if target.upper() == "B":
        return DATA / "supplier_B", DATA / "supplier_A"
    raise ValueError(f"target must be A or B, got {target}")


def _trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def unlearn(target: str) -> Path:
    forget_dir, retain_dir = _supplier_dirs(target)
    tfm = _tfm()
    forget = DataLoader(maybe_subsample(datasets.ImageFolder(forget_dir, tfm), n="unlearn"),
                        batch_size=BATCH, shuffle=True)
    retain = DataLoader(maybe_subsample(datasets.ImageFolder(retain_dir, tfm), n="unlearn"),
                        batch_size=BATCH, shuffle=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = os.environ.get("WASURERU_BACKBONE", "resnet18")
    model = build_model(backbone).to(device)
    model.load_state_dict(torch.load(BASE_CKPT, map_location=device))
    anchor = copy.deepcopy(model).eval()
    for p in anchor.parameters():
        p.requires_grad = False

    opt = optim.Adam(_trainable_params(model), lr=LR_FORGET)
    model.train()

    for epoch in range(1, EPOCHS + 1):
        f_loss = r_loss = 0.0
        n_f = n_r = 0
        forget_iter = iter(forget)
        for xr, yr in retain:
            try:
                xf, yf = next(forget_iter)
            except StopIteration:
                forget_iter = iter(forget)
                xf, yf = next(forget_iter)

            xr, yr = xr.to(device), yr.to(device)
            xf, yf = xf.to(device), yf.to(device)

            opt.zero_grad()
            logits_f = model(xf)
            ce_f = F.cross_entropy(logits_f, yf)

            logits_r = model(xr)
            with torch.no_grad():
                target_r = F.softmax(anchor(xr), dim=1)
            kl_r = F.kl_div(F.log_softmax(logits_r, dim=1), target_r,
                            reduction="batchmean")

            loss = -ce_f + KL_WEIGHT * kl_r
            loss.backward()
            opt.step()

            f_loss += ce_f.item() * xf.size(0); n_f += xf.size(0)
            r_loss += kl_r.item() * xr.size(0); n_r += xr.size(0)

        print(f"epoch {epoch}/{EPOCHS}  "
              f"forget_ce={f_loss / n_f:.4f}  retain_kl={r_loss / n_r:.4f}")

    out = CKPT_DIR / f"unlearned_{target.upper()}.pt"
    torch.save(model.state_dict(), out)

    meta = CKPT_DIR / f"unlearned_{target.upper()}.meta.json"
    meta.write_text(json.dumps({
        "backbone": backbone,
        "model_hash": hashlib.sha256(out.read_bytes()).hexdigest(),
        "base_model_hash": hashlib.sha256(BASE_CKPT.read_bytes()).hexdigest(),
        "target_supplier": target.upper(),
        "method": "NegGrad+ with KL anchor",
        "epochs": EPOCHS,
        "kl_weight": KL_WEIGHT,
    }, indent=2))
    print(f"saved {out}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=["A", "B", "a", "b"])
    args = ap.parse_args()
    unlearn(args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
