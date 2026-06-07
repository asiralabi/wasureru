r"""Three-minute quickstart for Wasureru Keiretsu.

End-to-end pipeline on aggressive subsamples so the whole flow -- load
dataset, (optional) fast head-only base train, baseline audits, unlearn
A, post audits, audit chain entry, certificate -- targets a sub-3-min
wall-clock budget on the Ryzen AI 5 PRO 340 (Zen 5 6c/12t + AVX-VNNI),
where the certified numbers in README section 6 were measured.

Tradeoffs vs. the full pipeline:
  - Audits use WASURERU_DEMO_N=64 random samples per loader (vs. full
    population). Estimates are noisier; verdicts are preserved.
  - Unlearn uses WASURERU_UNLEARN_N=128 samples, 1 epoch (vs. 3).
  - If checkpoints/base.pt is missing, falls back to a fast head-only
    train (frozen ResNet18 backbone, ~30-60 s) instead of the 25-35 min
    full ResNet18 fine-tune. The full pipeline is still available via
    `python -m unlearn.train_base`.
  - dataset_hash for the audit chain is a sampled SHA-256 over the first
    32 PNGs of each supplier dir (vs. all ~7,480 files) — labelled as
    such so the verifier knows. Audit chain semantics are otherwise
    unchanged.
  - Narrator runs in stub mode by default. Set WASURERU_NARRATOR_FAKE=0
    to use the real LEAP-served LFM2.5-VL bundle (adds ~3 s).

Usage:
    python quickstart.py
    # or via PowerShell launcher:
    .\quickstart.ps1
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"

# Aggressive subsample defaults — applied before importing audit modules
# so they pick up the env vars at maybe_subsample() call time.
os.environ.setdefault("WASURERU_DEMO_N", "64")
os.environ.setdefault("WASURERU_UNLEARN_N", "128")
os.environ.setdefault("WASURERU_UNLEARN_EPOCHS", "1")
os.environ.setdefault("WASURERU_NARRATOR_FAKE", "1")
os.environ.setdefault("WASURERU_QUICKSTART", "1")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


@contextmanager
def step(label: str):
    t0 = time.time()
    print(f"[{label}] ...")
    yield
    print(f"[{label}] done in {time.time() - t0:.1f}s")


def _fast_dir_hash(*dirs: Path, sample: int = 32) -> str:
    """SHA-256 over the first `sample` PNGs of each dir.

    Sampled hash is sufficient for the quickstart audit chain — we want a
    stable, reproducible digest that flips on tampering of the sampled
    region. The full-population dir_hash from store.py takes ~30 s over
    7,480 PNGs; the sampled hash takes <1 s.
    """
    h = hashlib.sha256()
    for d in dirs:
        if not d.exists():
            continue
        files = sorted(d.rglob("*.png"))[:sample]
        for p in files:
            h.update(p.relative_to(ROOT).as_posix().encode())
            h.update(p.read_bytes())
    return h.hexdigest() + "-quickstart-sampled"


def _check_data() -> bool:
    missing = [d for d in ("supplier_A", "supplier_B", "test_holdout")
               if not (DATA / d).is_dir()]
    if missing:
        print("Missing supplier data directories:")
        for m in missing:
            print(f"  - data/{m}")
        print()
        print("Generate them with the full prep step (needs MVTec AD extracted):")
        print("  python -m data.prepare_suppliers")
        return False
    return True


def _fast_train_head_only() -> Path:
    """Frozen-backbone ResNet18 + head only, 1 epoch on a 256-image subset.

    Used when checkpoints/base.pt is missing. Produces a base.pt that is
    accuracy-wise weaker than the full 25-35 min fine-tune but still
    exhibits the near-duplicate leakage signal — sufficient for the
    quickstart demo to show its verdicts. On CPU this runs in ~30-60 s.
    """
    import json
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import ConcatDataset, DataLoader
    from torchvision import datasets, transforms

    from audit._demo import maybe_subsample
    from unlearn.backbones import IMG, build_model
    from unlearn.train_base import CLASSES, CKPT, META

    CKPT_DIR.mkdir(exist_ok=True)
    tfm = transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    ds_a = datasets.ImageFolder(DATA / "supplier_A", transform=tfm)
    ds_b = datasets.ImageFolder(DATA / "supplier_B", transform=tfm)
    assert ds_a.classes == CLASSES == ds_b.classes
    # Reuse the WASURERU_UNLEARN_N budget (128) per supplier = 256 total.
    train = ConcatDataset([maybe_subsample(ds_a, n="unlearn"),
                           maybe_subsample(ds_b, n="unlearn")])
    loader = DataLoader(train, batch_size=64, shuffle=True, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model("resnet18").to(device)
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc.")
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = optim.Adam(trainable, lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    running, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        running += loss.item() * x.size(0)
        n += x.size(0)
    print(f"  head-only train loss={running / max(n, 1):.4f}  on {n} images")

    torch.save(model.state_dict(), CKPT)
    META.write_text(json.dumps({
        "backbone": "resnet18",
        "model_hash": hashlib.sha256(CKPT.read_bytes()).hexdigest(),
        "dataset_hash": "(skipped for quickstart head-only train)",
        "classes": CLASSES,
        "trained_on": ["supplier_A", "supplier_B"],
        "epochs": 1,
        "mode": "quickstart_head_only",
    }, indent=2))
    return CKPT


def main() -> int:
    t_start = time.time()
    print(f"Wasureru Keiretsu — 3-min quickstart")
    print(f"  WASURERU_DEMO_N={os.environ['WASURERU_DEMO_N']}  "
          f"WASURERU_UNLEARN_N={os.environ['WASURERU_UNLEARN_N']}  "
          f"WASURERU_UNLEARN_EPOCHS={os.environ['WASURERU_UNLEARN_EPOCHS']}")
    print(f"  narrator fake={os.environ['WASURERU_NARRATOR_FAKE']!r}")
    print()

    if not _check_data():
        return 1

    # Lazy imports so the env vars above propagate to module-level reads.
    from audit.leakage import run_leakage
    from audit.similarity import run_similarity
    from narrator.lfm_narrator import Narrator
    from store import RevocationEntry, append_audit, file_hash, now_iso
    from unlearn.train_base import CKPT as BASE_CKPT
    from unlearn.unlearn import unlearn as run_unlearn
    from unlearn.verify_mia import run_mia

    if not BASE_CKPT.exists():
        with step("0/6 fast head-only base train (base.pt missing)"):
            _fast_train_head_only()
    else:
        print(f"[0/6 base checkpoint] using existing {BASE_CKPT.relative_to(ROOT)}")

    with step("1/6 baseline MIA + similarity"):
        before_mia = run_mia("A", BASE_CKPT)
        before_sim = run_similarity(BASE_CKPT)
    print(f"   MIA AUC={before_mia['mia_auc']:.3f}  verdict={before_mia['verdict']}")
    print(f"   pair cosine A<->B={before_sim['mean_pair_cosine']:.3f}  "
          f"centroid={before_sim['centroid_cosine_A_vs_B']:.3f}")

    with step("2/6 unlearn supplier A"):
        unlearned = run_unlearn("A")

    with step("3/6 post-unlearn MIA + similarity"):
        after_mia = run_mia("A", unlearned)
        after_sim = run_similarity(unlearned)
    print(f"   MIA AUC={after_mia['mia_auc']:.3f}  verdict={after_mia['verdict']}")
    print(f"   pair cosine after={after_sim['mean_pair_cosine']:.3f}")

    with step("4/6 leakage audit"):
        leakage = run_leakage(BASE_CKPT, unlearned)
    print(f"   conf-drop on B={leakage['conf_drop_on_supplier_B']:+.3f}  "
          f"agreement_B={leakage['pred_agreement_on_supplier_B']:.2f}  "
          f"verdict={leakage['verdict']}")

    with step("5/6 append audit chain entry (sampled hash)"):
        entry = RevocationEntry(
            action="revoke_supplier",
            target="A",
            model_hash_before=file_hash(BASE_CKPT),
            model_hash_after=file_hash(unlearned),
            dataset_hash_before=_fast_dir_hash(DATA / "supplier_A", DATA / "supplier_B"),
            dataset_hash_after=_fast_dir_hash(DATA / "supplier_B"),
            mia_auc_before=before_mia["mia_auc"],
            mia_auc_after=after_mia["mia_auc"],
            verdict=after_mia["verdict"],
            timestamp=now_iso(),
        )
        append_audit(entry)

    with step("6/6 certificate"):
        audit_for_cert = dict(entry.__dict__)
        audit_for_cert["leakage"] = leakage
        audit_for_cert["pair_cosine_before"] = before_sim["mean_pair_cosine"]
        audit_for_cert["pair_cosine_after"] = after_sim["mean_pair_cosine"]
        cert = Narrator().certify(audit_for_cert)

    print()
    print(cert)
    print()
    elapsed = time.time() - t_start
    print(f"quickstart OK — total {elapsed:.1f}s "
          f"({elapsed / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
