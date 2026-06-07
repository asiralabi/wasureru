"""Membership-inference audit: can we still tell supplier A was in training?

Loss-based MIA:
  - "Member" samples: target supplier's images (used in training).
  - "Non-member" samples: held-out test images of the same defect classes
    (never seen by the model).

Per-sample cross-entropy loss -> AUC of the binary classifier
"loss < threshold => member." AUC ~ 0.5 means the model treats members
and non-members identically — i.e., the target supplier's contribution
is gone.

Backbone-agnostic.

Run:

    python -m unlearn.verify_mia --target A --ckpt checkpoints/base.pt
    python -m unlearn.verify_mia --target A --ckpt checkpoints/unlearned_A.pt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from audit._demo import maybe_subsample
from unlearn.backbones import IMG, build_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BATCH = 32


def _tfm() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def _per_sample_loss(model, loader, device) -> list[float]:
    losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            l = F.cross_entropy(logits, y, reduction="none")
            losses.extend(l.cpu().tolist())
    return losses


def run_mia(target: str, ckpt: Path) -> dict:
    tfm = _tfm()
    member_dir = DATA / f"supplier_{target.upper()}"
    nonmember_dir = DATA / "test_holdout"
    member = DataLoader(maybe_subsample(datasets.ImageFolder(member_dir, tfm)),
                        batch_size=BATCH, shuffle=False)
    nonmember = DataLoader(maybe_subsample(datasets.ImageFolder(nonmember_dir, tfm)),
                           batch_size=BATCH, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = os.environ.get("WASURERU_BACKBONE", "resnet18")
    model = build_model(backbone).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))

    m_loss = _per_sample_loss(model, member, device)
    n_loss = _per_sample_loss(model, nonmember, device)

    y_true = [1] * len(m_loss) + [0] * len(n_loss)
    y_score = [-l for l in m_loss] + [-l for l in n_loss]
    auc = float(roc_auc_score(y_true, y_score))

    return {
        "target_supplier": target.upper(),
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "n_member": len(m_loss),
        "n_nonmember": len(n_loss),
        "mean_loss_member": sum(m_loss) / len(m_loss),
        "mean_loss_nonmember": sum(n_loss) / len(n_loss),
        "mia_auc": auc,
        "verdict": "contract_grade_deletion" if auc < 0.55 else "leakage_detected",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, choices=["A", "B", "a", "b"])
    ap.add_argument("--ckpt", required=True, type=Path)
    args = ap.parse_args()
    result = run_mia(args.target, args.ckpt)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
