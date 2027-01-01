"""Wrapper forwarding to root scripts/validate_datasets.py."""
from __future__ import annotations

import runpy
from pathlib import Path

ROOT_SCRIPT = Path(__file__).resolve().parent.parent.parent / "scripts" / "validate_datasets.py"

if __name__ == "__main__":
    runpy.run_path(str(ROOT_SCRIPT), run_name="__main__")
