"""SHA-256 and file property hashing utilities."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict


def compute_file_hashes(path: Path) -> Dict[str, str]:
    sha256 = hashlib.sha256()
    sha1 = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)
            sha1.update(chunk)
    return {"sha256": sha256.hexdigest(), "sha1": sha1.hexdigest()}
