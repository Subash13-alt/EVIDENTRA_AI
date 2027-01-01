"""Agent 14 – Evidence Integrity and Audit Agent.

Computes SHA-256 hashes, verifies original file preservation, tracks model names/versions,
and verifies hash-chained SQLite audit history.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.schemas import AgentResultRecord, AuditEvent, ExecutionStatus, FindingSeverity, utc_now_iso


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_audit_chain(events: List[AuditEvent]) -> Dict[str, Any]:
    """Verify hash-chained tamper-evident audit trail."""
    prev = "0" * 64
    for idx, ev in enumerate(events):
        expected = hashlib.sha256(f"{prev}{ev.action}{ev.time}".encode("utf-8")).hexdigest()
        if ev.prev != prev or ev.hash != expected:
            return {"valid": False, "broken_at_index": idx, "events_checked": idx + 1}
        prev = ev.hash
    return {"valid": True, "broken_at_index": None, "events_checked": len(events)}


class IntegrityAuditAgent:
    """Agent 14: Evidence preservation, SHA-256 hashing, and audit-chain verification."""

    agent_id = "integrity_audit"
    agent_name = "Evidence Integrity & Audit"

    def record_snapshot(
        self,
        investigation_id: str,
        file_path: Optional[Path],
        expected_sha256: str = "",
        models_invoked: Optional[List[Dict[str, Any]]] = None,
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        file_preserved = False
        recomputed_hash = None
        hash_matches = None
        if file_path and file_path.is_file():
            file_preserved = True
            recomputed_hash = sha256_file(file_path)
            if expected_sha256:
                hash_matches = (recomputed_hash.lower() == expected_sha256.lower())

        finding = FindingSeverity.VERIFIED if (hash_matches is not False) else FindingSeverity.SUSPICIOUS
        summary = (
            f"Original file preserved; SHA-256 verified ({recomputed_hash[:12]}...)."
            if hash_matches is True
            else f"WARNING: SHA-256 mismatch on preserved evidence file!"
            if hash_matches is False
            else f"Integrity snapshot recorded ({len(models_invoked or [])} model invocation(s) logged)."
        )

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=finding,
            score=None,
            predicted_class="INTEGRITY_VERIFIED" if hash_matches is not False else "HASH_MISMATCH",
            summary=summary,
            evidence=[
                {"type": "file_preserved", "value": file_preserved},
                {"type": "sha256_recomputed", "value": recomputed_hash},
                {"type": "hash_matches_intake", "value": hash_matches},
            ],
            models_used=[{"model": "SHA-256 Integrity Engine", "status": "Executed", "detail": f"match={hash_matches}"}],
            details={
                "file_preserved": file_preserved,
                "sha256_recomputed": recomputed_hash,
                "sha256_expected": expected_sha256 or None,
                "hash_matches": hash_matches,
                "models_provenance": models_invoked or [],
                "recorded_at": started,
            },
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
