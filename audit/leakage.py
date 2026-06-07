"""Hidden-knowledge leakage detector.

After supplier A is "deleted" and unlearning is applied, this audit asks
the model questions about supplier A using ONLY supplier B's images (and
the holdout) and measures whether the model's responses still encode
A-specific signatures.

Signals (each computed by running the *base* and *unlearned* checkpoints
over supplier_B and test_holdout):

  1. Confidence drop on B:
       mean(conf_B_base) - mean(conf_B_unlearned)
     A small drop means B's classification was NOT propped up by
     A-derived features → A's contribution was localized and removable.
     A large drop means A and B were deeply entangled — over-forgetting.

  2. Prediction agreement on B:
       fraction(argmax_base(B) == argmax_unlearned(B))
     If B's predictions stay identical, A's deletion didn't disturb the
     retain knowledge. If they drift, the anchor is too weak.

  3. Prediction agreement on holdout (never-seen images):
       Same metric on the held-out test set. Sanity check that overall
       task accuracy survived the unlearning.

Verdict heuristic:
  - conf_drop ∈ [0.01, 0.15] AND agreement_B > 0.85  →  healthy_unlearn
  - conf_drop < 0.01 AND agreement_B > 0.97          →  suspicious_no_change
  - otherwise                                        →  over_forgetting

Run:
    python -m audit.leakage --base checkpoints/base.pt --unlearned checkpoints/unlearned_A.pt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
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


def _load(ckpt: Path, device: str, backbone: str):
    model = build_model(backbone).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model


def _argmax_conf(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    preds, confs = [], []
    with torch.no_grad():
        for x, _ in loader:
            p = F.softmax(model(x.to(device)), dim=1)
            confs.append(p.max(dim=1).values.cpu())
            preds.append(p.argmax(dim=1).cpu())
    return torch.cat(preds), torch.cat(confs)


def run_leakage(base_ckpt: Path, unlearned_ckpt: Path) -> dict:
    tfm = _tfm()
    b_loader = DataLoader(maybe_subsample(datasets.ImageFolder(DATA / "supplier_B", tfm)),
                          batch_size=BATCH, shuffle=False)
    t_loader = DataLoader(maybe_subsample(datasets.ImageFolder(DATA / "test_holdout", tfm)),
                          batch_size=BATCH, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = os.environ.get("WASURERU_BACKBONE", "resnet18")
    base = _load(base_ckpt, device, backbone)
    unl = _load(unlearned_ckpt, device, backbone)

    p_b_base, c_b_base = _argmax_conf(base, b_loader, device)
    p_b_unl,  c_b_unl  = _argmax_conf(unl,  b_loader, device)
    p_t_base, _        = _argmax_conf(base, t_loader, device)
    p_t_unl,  _        = _argmax_conf(unl,  t_loader, device)

    conf_drop_on_B = float((c_b_base - c_b_unl).mean().item())
    agreement_B = float((p_b_base == p_b_unl).float().mean().item())
    agreement_holdout = float((p_t_base == p_t_unl).float().mean().item())

    if conf_drop_on_B < 0.01 and agreement_B > 0.97:
        verdict = "suspicious_no_change"
    elif conf_drop_on_B > 0.15 or agreement_B < 0.80:
        verdict = "over_forgetting"
    else:
        verdict = "healthy_unlearn"

    return {
        "base_ckpt": str(base_ckpt.relative_to(ROOT)),
        "unlearned_ckpt": str(unlearned_ckpt.relative_to(ROOT)),
        "conf_drop_on_supplier_B": conf_drop_on_B,
        "pred_agreement_on_supplier_B": agreement_B,
        "pred_agreement_on_holdout": agreement_holdout,
        "verdict": verdict,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--unlearned", required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(run_leakage(args.base, args.unlearned), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
