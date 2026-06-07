"""Train the defect classifier on supplier_A ∪ supplier_B.

Backbone is ResNet18 (see backbones.py for why; the LFM lives in the
narrator layer via LEAP, not in the trainable classifier).

Saves to checkpoints/base.pt and writes a meta JSON binding the model
weights to the training dataset hash — the audit chain links to both.

Run:

    python -m unlearn.train_base
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms

from unlearn.backbones import IMG, build_model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
CKPT = CKPT_DIR / "base.pt"
META = CKPT_DIR / "base.meta.json"

CLASSES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]
EPOCHS = int(os.environ.get("WASURERU_EPOCHS", "8"))
BATCH = int(os.environ.get("WASURERU_BATCH", "32"))
LR = 1e-3


def _tfm() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def _dataset_hash(*dirs: Path) -> str:
    h = hashlib.sha256()
    for d in dirs:
        for p in sorted(d.rglob("*.png")):
            h.update(p.relative_to(ROOT).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def _trainable_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]


def main() -> int:
    CKPT_DIR.mkdir(exist_ok=True)
    tfm = _tfm()
    ds_a = datasets.ImageFolder(DATA / "supplier_A", transform=tfm)
    ds_b = datasets.ImageFolder(DATA / "supplier_B", transform=tfm)
    assert ds_a.classes == CLASSES == ds_b.classes, (ds_a.classes, ds_b.classes)
    train = ConcatDataset([ds_a, ds_b])
    loader = DataLoader(train, batch_size=BATCH, shuffle=True, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = os.environ.get("WASURERU_BACKBONE", "resnet18")
    print(f"backbone={backbone}  device={device}  epochs={EPOCHS}  batch={BATCH}")

    model = build_model(backbone).to(device)
    opt = optim.Adam(_trainable_params(model), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, EPOCHS + 1):
        running, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
            n += x.size(0)
        print(f"epoch {epoch:>2}/{EPOCHS}  loss={running / n:.4f}")

    torch.save(model.state_dict(), CKPT)
    ds_hash = _dataset_hash(DATA / "supplier_A", DATA / "supplier_B")
    model_hash = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    META.write_text(json.dumps({
        "backbone": backbone,
        "model_hash": model_hash,
        "dataset_hash": ds_hash,
        "classes": CLASSES,
        "trained_on": ["supplier_A", "supplier_B"],
        "epochs": EPOCHS,
    }, indent=2))
    print(f"saved {CKPT}  model_hash={model_hash[:16]}…  dataset_hash={ds_hash[:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
