"""Tiny shared helper: optional random subsample of an ImageFolder dataset.

For live-demo mode set the environment variable:

    WASURERU_DEMO_N=256

That makes verify_mia / similarity / leakage operate on at most N random
samples per loader, slashing wall time from minutes to seconds while
keeping the AUC/cosine/conf-drop estimates honest (just noisier).

Leaving the variable unset preserves the full-population audit semantics
used to generate the certified numbers.
"""
from __future__ import annotations

import os
from typing import Iterable

from torch import Generator
from torch.utils.data import Dataset, Subset


SEED = 1337


def _read_int(var: str) -> int | None:
    raw = os.environ.get(var, "")
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        return None
    return n if n > 0 else None


def demo_n() -> int | None:
    return _read_int("WASURERU_DEMO_N")


def unlearn_n() -> int | None:
    # Unlearn typically needs more samples than audits so the gradient ascent
    # can overcome the KL anchor; falls back to demo_n() when unset.
    return _read_int("WASURERU_UNLEARN_N") or demo_n()


def maybe_subsample(ds: Dataset, n: int | None | str = "demo") -> Dataset:
    if isinstance(n, str):
        n = unlearn_n() if n == "unlearn" else demo_n()
    if n is None or n >= len(ds):  # type: ignore[arg-type]
        return ds
    g = Generator().manual_seed(SEED)
    import torch
    idx = torch.randperm(len(ds), generator=g)[:n].tolist()  # type: ignore[arg-type]
    return Subset(ds, idx)


def each_dataset(datasets: Iterable[Dataset]) -> list[Dataset]:
    return [maybe_subsample(ds) for ds in datasets]
