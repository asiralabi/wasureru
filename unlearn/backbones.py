"""Detection backbone for the supplier-audit pipeline.

We use ResNet18 as the trainable defect classifier. Rationale:

  - The unlearning + MIA + leakage audits operate on the *small*
    detection model. The LFM lives one layer up: it runs through LEAP
    (llama-cpp-python) and writes the compliance certificate.

  - Loading LFM2.5-VL into PyTorch for fine-tuning would require
    `transformers` and gradient memory, and `llama.cpp` GGUF models are
    not trainable to begin with. Separating roles keeps the unlearning
    tractable while still using LEAP for the agentic LFM layer (the
    hackathon's compliance bar) on the Ryzen AI 5 PRO 340 hardware.

The audit suite is written to be backbone-agnostic — swap this for any
nn.Module mapping (B, 3, H, W) -> (B, num_classes) and the rest of the
pipeline keeps working.
"""
from __future__ import annotations

import torch.nn as nn

NUM_CLASSES = 15
IMG = 224


def _resnet18() -> nn.Module:
    from torchvision import models
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)
    return net


def build_model(name: str | None = None) -> nn.Module:
    name = (name or "resnet18").lower()
    if name == "resnet18":
        return _resnet18()
    raise ValueError(f"unknown backbone {name!r}; only 'resnet18' is supported")
