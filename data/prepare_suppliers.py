"""Pair-source supplier simulation over the full MVTec AD dataset.

Each of the 15 MVTec categories is treated as one class the classifier
predicts (e.g. "bottle", "cable", ...). The supplier axis is induced by
augmentation style only:

  For each MVTec category C and each source image S in test/* and train/good/*:
    - Supplier A copy = S with minimal jitter (clean reference camera).
    - Supplier B copy = S with rotation + brightness + noise + small crop.

A and B share the same category label per source image. A and B are
near-duplicate by construction. We split sources 70/30 per category
into pair-augmented training data and an untouched holdout.

Writes:

    data/supplier_A/<category>/*.png    paired with B by stem
    data/supplier_B/<category>/*.png    same stem, B-augmented
    data/test_holdout/<category>/*.png  untouched source images

Run:

    python -m data.prepare_suppliers
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).parent
OUT_A = ROOT / "supplier_A"
OUT_B = ROOT / "supplier_B"
OUT_T = ROOT / "test_holdout"

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

A_TFM = dict(rot=0.5, bright=1.00, noise=0.0, crop=0.00)
B_TFM = dict(rot=-3.0, bright=0.94, noise=4.0, crop=0.04)

SEED = 42
RESIZE = 256


def _apply(img: Image.Image, t: dict, rng: random.Random) -> Image.Image:
    out = img
    if t["rot"] != 0.0:
        jitter = rng.uniform(-0.5, 0.5)
        out = out.rotate(t["rot"] + jitter, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    if t["bright"] != 1.0:
        out = ImageEnhance.Brightness(out).enhance(t["bright"])
    if t["noise"] > 0.0:
        arr = np.asarray(out.convert("RGB"), dtype=np.float32)
        arr += np.random.default_rng(rng.randint(0, 2**32 - 1)).normal(
            0.0, t["noise"], arr.shape
        )
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        out = Image.fromarray(arr)
    if t["crop"] > 0.0:
        w, h = out.size
        dx = int(w * t["crop"])
        dy = int(h * t["crop"])
        out = out.crop((dx, dy, w - dx, h - dy)).resize((w, h), Image.BILINEAR)
    return out.convert("RGB")


def _clean_outputs() -> None:
    for d in (OUT_A, OUT_B, OUT_T):
        if d.exists():
            shutil.rmtree(d)
        for cat in CATEGORIES:
            (d / cat).mkdir(parents=True, exist_ok=True)


def _collect_sources() -> dict[str, list[Path]]:
    by_cat: dict[str, list[Path]] = {}
    for cat in CATEGORIES:
        cat_dir = ROOT / cat
        if not cat_dir.exists():
            raise FileNotFoundError(
                f"missing {cat_dir} — extract MVTec AD into data/"
            )
        paths: list[Path] = []
        for sub in ("test", "train"):
            sub_dir = cat_dir / sub
            if sub_dir.exists():
                paths.extend(sorted(sub_dir.rglob("*.png")))
        by_cat[cat] = paths
    return by_cat


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)
    rng = random.Random(SEED)
    _clean_outputs()
    by_cat = _collect_sources()

    n_pairs = n_t = 0
    for cat, paths in by_cat.items():
        paths = list(paths)
        rng.shuffle(paths)
        cut = int(len(paths) * 0.7)
        train_paths = paths[:cut]
        test_paths = paths[cut:]

        for p in train_paths:
            src = Image.open(p).convert("RGB")
            if max(src.size) > RESIZE:
                src.thumbnail((RESIZE, RESIZE), Image.BILINEAR)
            stem = f"{p.parent.name}_{p.stem}"
            _apply(src, A_TFM, rng).save(OUT_A / cat / f"{stem}.png")
            _apply(src, B_TFM, rng).save(OUT_B / cat / f"{stem}.png")
            n_pairs += 1

        for p in test_paths:
            src = Image.open(p).convert("RGB")
            if max(src.size) > RESIZE:
                src.thumbnail((RESIZE, RESIZE), Image.BILINEAR)
            stem = f"{p.parent.name}_{p.stem}"
            src.save(OUT_T / cat / f"{stem}.png")
            n_t += 1

        print(f"  {cat:<12} pairs={len(train_paths):>4}  holdout={len(test_paths):>4}")

    print(f"paired A+B images: {n_pairs} per supplier, across {len(CATEGORIES)} categories")
    print(f"test holdout: {n_t} images")
    print(f"output: {OUT_A}, {OUT_B}, {OUT_T}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
