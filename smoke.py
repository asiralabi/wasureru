"""End-to-end smoke test — no UI.

Pipeline:
  1. baseline MIA + similarity (near-duplicate signal)
  2. unlearn A
  3. post-unlearn MIA + similarity + leakage audit
  4. append audit entry
  5. generate certificate (stub by default for laptop speed)

Skips the LFM2.5 load by default via WASURERU_NARRATOR_FAKE=1.

Usage:
    python smoke.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("WASURERU_NARRATOR_FAKE", "1")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from pathlib import Path

from audit.leakage import run_leakage
from audit.similarity import run_similarity
from narrator.lfm_narrator import Narrator
from store import RevocationEntry, append_audit, dir_hash, file_hash, now_iso
from unlearn.train_base import CKPT as BASE_CKPT
from unlearn.unlearn import unlearn as run_unlearn
from unlearn.verify_mia import run_mia

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def main() -> int:
    if not BASE_CKPT.exists():
        print("base.pt not found. Run `python -m unlearn.train_base` first.")
        return 1

    print("[1] baseline MIA + similarity (target=A)")
    before_mia = run_mia("A", BASE_CKPT)
    before_sim = run_similarity(BASE_CKPT)
    print(f"    MIA AUC={before_mia['mia_auc']:.3f}  verdict={before_mia['verdict']}")
    print(f"    pair cosine A<->B = {before_sim['mean_pair_cosine']:.3f}  "
          f"(near-duplicate signal)")

    print("[2] unlearning supplier A")
    unlearned = run_unlearn("A")

    print("[3] post-unlearn audits")
    after_mia = run_mia("A", unlearned)
    after_sim = run_similarity(unlearned)
    leakage = run_leakage(BASE_CKPT, unlearned)
    print(f"    MIA AUC={after_mia['mia_auc']:.3f}  verdict={after_mia['verdict']}")
    print(f"    pair cosine after = {after_sim['mean_pair_cosine']:.3f}")
    print(f"    conf drop on B = {leakage['conf_drop_on_supplier_B']:+.3f}  "
          f"agreement_B={leakage['pred_agreement_on_supplier_B']:.2f}  "
          f"verdict={leakage['verdict']}")

    print("[4] appending audit entry")
    entry = RevocationEntry(
        action="revoke_supplier",
        target="A",
        model_hash_before=file_hash(BASE_CKPT),
        model_hash_after=file_hash(unlearned),
        dataset_hash_before=dir_hash(DATA / "supplier_A", DATA / "supplier_B"),
        dataset_hash_after=dir_hash(DATA / "supplier_B"),
        mia_auc_before=before_mia["mia_auc"],
        mia_auc_after=after_mia["mia_auc"],
        verdict=after_mia["verdict"],
        timestamp=now_iso(),
    )
    append_audit(entry)
    print(f"    -> data/audit.log")

    print("[5] certificate (stub)")
    audit_for_cert = dict(entry.__dict__)
    audit_for_cert["leakage"] = leakage
    audit_for_cert["pair_cosine_before"] = before_sim["mean_pair_cosine"]
    audit_for_cert["pair_cosine_after"] = after_sim["mean_pair_cosine"]
    cert = Narrator().certify(audit_for_cert)
    print()
    print(cert)
    print()
    print("smoke OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
