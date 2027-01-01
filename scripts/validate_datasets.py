"""Validate all existing datasets read-only via Agent 8 (Dataset Validation Agent)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from agents.supporting.dataset_validation_agent import DatasetValidationAgent
from app.config import get_settings


def main() -> int:
    agent = DatasetValidationAgent(get_settings())
    report = agent.run_validation(save_manifest=True)
    print("=== EVIDENTRA AI Dataset Validation Report (Agent 8, Read-Only) ===\n")
    for ds in report["datasets"]:
        print(f"[{ds['validation_status']:6s}] {ds['name']} | files={ds['file_count']} | {ds['size_mb']} MB | {ds['integration_status']}")
        if ds.get("corrupt_samples"):
            print(f"         Corrupt samples: {ds['corrupt_samples'][:5]}")
        if ds.get("duplicates_in_sample"):
            print(f"         Duplicates in sample: {ds['duplicates_in_sample']}")
        if ds.get("possible_leakage_filename_overlap"):
            print(f"         Filename overlap (leakage check): {ds['possible_leakage_filename_overlap']}")
    print(f"\nManifest saved to backend/reports/dataset_manifest.json ({report['processing_time_sec']}s)")
    print(report["read_only_guarantee"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
