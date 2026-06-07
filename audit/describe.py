"""Multimodal A-vs-B audit narrator.

Asks LFM2.5-VL (via LEAP / llama-cpp-python) to describe one supplier_A
image and one supplier_B image of the same defect class, then return a
side-by-side comparison. This is the visual evidence panel that pairs
with the numerical similarity score from `audit.similarity` — the LFM
itself confirms "I cannot tell these apart" right before the MIA shows
the model also can't.

Run:
    python -m audit.describe --category metal_nut
    python -m audit.describe --category bottle --stem test_broken_large_015
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def _pick_pair(category: str, stem: str | None) -> tuple[Path, Path]:
    a_dir = DATA / "supplier_A" / category
    b_dir = DATA / "supplier_B" / category
    if not a_dir.exists() or not b_dir.exists():
        raise FileNotFoundError(f"missing {a_dir} or {b_dir} — run data.prepare_suppliers first")
    if stem is not None:
        a = a_dir / f"{stem}.png"
        b = b_dir / f"{stem}.png"
        if not a.exists() or not b.exists():
            raise FileNotFoundError(f"no pair for stem {stem!r} under {category}")
        return a, b
    a_files = sorted(a_dir.glob("*.png"))
    if not a_files:
        raise FileNotFoundError(f"no images under {a_dir}")
    pick = random.choice(a_files)
    return pick, b_dir / pick.name


def describe_pair(category: str, stem: str | None = None) -> dict:
    from narrator.lfm_narrator import Narrator
    a, b = _pick_pair(category, stem)
    nar = Narrator()
    prompt = (
        f"This is a QA photo of a '{category}' part. "
        "Describe what you see in one sentence."
    )
    desc_a = nar.describe_image(a, prompt)
    desc_b = nar.describe_image(b, prompt)
    return {
        "category": category,
        "supplier_A_image": str(a.relative_to(ROOT)),
        "supplier_A_description": desc_a,
        "supplier_B_image": str(b.relative_to(ROOT)),
        "supplier_B_description": desc_b,
        "human_judgement": (
            "If the two descriptions are interchangeable, the model treats "
            "A and B as near-duplicates — the precondition for the "
            "deletion-via-near-duplicate leak our audit closes."
        ),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True,
                    choices=["bottle", "cable", "capsule", "carpet", "grid",
                             "hazelnut", "leather", "metal_nut", "pill", "screw",
                             "tile", "toothbrush", "transistor", "wood", "zipper"])
    ap.add_argument("--stem", default=None,
                    help="optional file stem to pick the exact pair")
    args = ap.parse_args()
    out = describe_pair(args.category, args.stem)
    print(f"category: {out['category']}\n")
    print(f"[Supplier A] {out['supplier_A_image']}")
    print(f"  -> {out['supplier_A_description']}\n")
    print(f"[Supplier B] {out['supplier_B_image']}")
    print(f"  -> {out['supplier_B_description']}\n")
    print(out["human_judgement"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
