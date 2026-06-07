"""Replay the audit log and verify the SHA-256 chain matches disk state.

Each entry's `model_hash_after` must equal the next entry's
`model_hash_before` (chain), and the final entry's `model_hash_after`
must equal the current on-disk model hash (anchored to reality).

Usage:
    python verify_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from store import AUDIT_LOG, file_hash, read_entries

CHECKPOINTS = Path(__file__).parent / "checkpoints"


def _current_model_hash() -> str | None:
    candidates = sorted(CHECKPOINTS.glob("unlearned_*.pt"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if candidates:
        return file_hash(candidates[0])
    base = CHECKPOINTS / "base.pt"
    return file_hash(base) if base.exists() else None


def main() -> int:
    if not AUDIT_LOG.exists():
        print("(audit log not present yet)")
        return 0
    entries = read_entries()
    if not entries:
        print("(audit log is empty)")
        return 0
    print(f"Verifying {len(entries)} audit entries.\n")

    ok = True
    prev_after = None
    for i, e in enumerate(entries, 1):
        h_before = e["model_hash_before"]
        h_after = e["model_hash_after"]
        print(f"  [{i:>3}] {e['action']:<18} target={e['target']:<3} "
              f"AUC {e['mia_auc_before']:.2f}->{e['mia_auc_after']:.2f}  "
              f"verdict={e['verdict']}")
        if prev_after is not None and h_before != prev_after:
            print(f"      FAIL: chain broken — prev hash_after != current hash_before")
            ok = False
        prev_after = h_after

    current = _current_model_hash()
    if current is None:
        print("\n  WARN: no model checkpoint on disk; cannot anchor chain.")
        return 1
    if current != prev_after:
        print(f"\n  FAIL: tail entry's model hash does not match disk.")
        print(f"      log: {prev_after}")
        print(f"      now: {current}")
        ok = False
    if ok:
        print(f"\n  OK: audit chain integrity verified.")
        print(f"  OK: current model hash = {current[:32]}...")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
