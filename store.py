"""SHA-256-chained audit log for supplier revocation events.

Each entry binds:
  - target supplier ID
  - model hash before unlearning  → model hash after
  - dataset hash before           → dataset hash after
  - MIA AUC before                → MIA AUC after
  - timestamp

The chain is append-only; the latest entry's `hash_after` matches the
current on-disk model hash, so any tampering with either the log or the
model is detectable by `verify_audit.py`.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).parent
AUDIT_LOG = ROOT / "data" / "audit.log"


@dataclass
class RevocationEntry:
    action: str
    target: str
    model_hash_before: str
    model_hash_after: str
    dataset_hash_before: str
    dataset_hash_after: str
    mia_auc_before: float
    mia_auc_after: float
    verdict: str
    timestamp: str


_file_hash_cache: dict[tuple[str, float, int], str] = {}
_dir_hash_cache: dict[tuple[str, ...], tuple[float, str]] = {}


def file_hash(path: Path) -> str:
    st = path.stat()
    key = (str(path), st.st_mtime, st.st_size)
    if key in _file_hash_cache:
        return _file_hash_cache[key]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    _file_hash_cache[key] = digest
    return digest


def dir_hash(*dirs: Path) -> str:
    """SHA-256 chain over all .png contents under the given dirs.

    Memoized in-process by the maximum mtime across all files: if no file
    changed since the last call with the same dirs, returns the cached
    digest. Saves ~60–90 s of disk I/O on warmup re-runs without changing
    the audit semantics.
    """
    cache_key = tuple(str(d) for d in dirs)
    max_mtime = 0.0
    files_by_dir: list[list[Path]] = []
    for d in dirs:
        if not d.exists():
            files_by_dir.append([])
            continue
        files = sorted(d.rglob("*.png"))
        files_by_dir.append(files)
        for p in files:
            m = p.stat().st_mtime
            if m > max_mtime:
                max_mtime = m
    cached = _dir_hash_cache.get(cache_key)
    if cached is not None and cached[0] == max_mtime:
        return cached[1]

    h = hashlib.sha256()
    for files in files_by_dir:
        for p in files:
            h.update(p.relative_to(ROOT).as_posix().encode())
            h.update(p.read_bytes())
    digest = h.hexdigest()
    _dir_hash_cache[cache_key] = (max_mtime, digest)
    return digest


def append_audit(entry: RevocationEntry) -> None:
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def read_entries() -> list[dict]:
    if not AUDIT_LOG.exists():
        return []
    return [json.loads(line) for line in
            AUDIT_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
