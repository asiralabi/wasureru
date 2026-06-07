"""Near-duplicate similarity audit.

Computes mean cosine similarity between supplier A and supplier B
embeddings under the current model's penultimate features. A high
similarity (typically >0.9) is empirical evidence that A and B are
near-duplicates from the model's point of view — the precondition for
the leakage claim.

For pair-sourced data, per-pair similarity (A and B versions of the
SAME source image) is the cleanest signal: it isolates the supplier
augmentation style from defect-class structure.

Backbone-agnostic: we hook the input to the final Linear layer so the
same code works for ResNet18 and the LFM2-VL+head.

Run:
    python -m audit.similarity --ckpt checkpoints/base.pt
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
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


def _find_classifier(model: nn.Module) -> nn.Linear:
    last_linear: nn.Linear | None = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last_linear = m
    if last_linear is None:
        raise RuntimeError("no Linear layer found to hook for features")
    return last_linear


def _path_at(ds, i: int) -> str:
    # Handles both ImageFolder and Subset(ImageFolder, idx).
    from torch.utils.data import Subset
    if isinstance(ds, Subset):
        return ds.dataset.samples[ds.indices[i]][0]
    return ds.samples[i][0]


def _embed(model: nn.Module, loader: DataLoader, device: str) -> tuple[torch.Tensor, list[str]]:
    feats_box: list[torch.Tensor] = []
    paths: list[str] = []
    classifier = _find_classifier(model)

    def _hook(_module, inputs, _output):
        feats_box.append(inputs[0].detach().cpu())

    handle = classifier.register_forward_hook(_hook)
    model.eval()
    try:
        with torch.no_grad():
            for batch_idx, (x, _) in enumerate(loader):
                model(x.to(device))
                base = batch_idx * loader.batch_size
                for i in range(x.size(0)):
                    paths.append(_path_at(loader.dataset, base + i))
    finally:
        handle.remove()
    feats = F.normalize(torch.cat(feats_box, dim=0), dim=1)
    return feats, paths


def run_similarity(ckpt: Path) -> dict:
    tfm = _tfm()
    a_ds = maybe_subsample(datasets.ImageFolder(DATA / "supplier_A", tfm))
    b_ds = maybe_subsample(datasets.ImageFolder(DATA / "supplier_B", tfm))
    a_loader = DataLoader(a_ds, batch_size=BATCH, shuffle=False)
    b_loader = DataLoader(b_ds, batch_size=BATCH, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = os.environ.get("WASURERU_BACKBONE", "resnet18")
    model = build_model(backbone).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))

    a_feats, a_paths = _embed(model, a_loader, device)
    b_feats, b_paths = _embed(model, b_loader, device)

    a_mean = F.normalize(a_feats.mean(dim=0, keepdim=True), dim=1)
    b_mean = F.normalize(b_feats.mean(dim=0, keepdim=True), dim=1)
    centroid_cos = float((a_mean @ b_mean.T).item())

    a_by_stem = {Path(p).stem: i for i, p in enumerate(a_paths)}
    paired = []
    for j, p in enumerate(b_paths):
        i = a_by_stem.get(Path(p).stem)
        if i is not None:
            paired.append(float((a_feats[i] @ b_feats[j]).item()))

    return {
        "checkpoint": str(ckpt.relative_to(ROOT)),
        "n_pairs": len(paired),
        "mean_pair_cosine": sum(paired) / len(paired) if paired else None,
        "centroid_cosine_A_vs_B": centroid_cos,
        "interpretation": (
            "Mean pair cosine >0.9 means A and B are near-duplicates from "
            "the model's perspective — leakage via B is plausible."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, type=Path)
    args = ap.parse_args()
    print(json.dumps(run_similarity(args.ckpt), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
