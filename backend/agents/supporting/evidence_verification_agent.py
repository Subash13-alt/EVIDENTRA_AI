"""Agent 11 – Evidence Verification Agent.

Deterministically validates every specialist's findings and the Lead Investigator report:
- Rejects fabricated Claim RAG citations not present in retrieved passages.
- Flags raw scores mislabeled as calibrated confidence.
- Flags missing metadata being treated as fake.
- Flags execution errors disguised as inconclusive predictions.
- Verifies that Lead Investigator conclusions reference actual specialist evidence.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, utc_now_iso


class EvidenceVerificationAgent:
    """Agent 11: Deterministic evidence & citation auditor for investigation integrity."""

    agent_id = "evidence_verification"
    agent_name = "Evidence Verification"

    def verify(
        self,
        investigation_id: str,
        agent_results: Dict[str, AgentResultRecord],
        lead_report: Dict[str, Any] | None = None,
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        issues: List[str] = []
        checks_passed: List[str] = []

        # 1) Check each specialist for unsupported/mislabeled outputs
        for aid, rec in agent_results.items():
            # Raw score vs calibrated confidence rule
            if rec.calibrated_confidence is not None and not (rec.details or {}).get("threshold_calibrated", False):
                issues.append(f"[{aid}] calibrated_confidence set without documented validation.")
            else:
                checks_passed.append(f"[{aid}] Score calibration honesty check passed.")

            # Error vs inconclusive separation
            if rec.execution_status == ExecutionStatus.FAILED and rec.score is not None:
                issues.append(f"[{aid}] Failed agent unexpectedly returned a numeric score.")

            # Metadata rule: missing metadata alone must never be SUSPICIOUS
            if aid == "metadata" and rec.finding_status == FindingSeverity.SUSPICIOUS:
                det = rec.details or {}
                c2pa_st = det.get("c2pa_status")
                incons = det.get("suspicious_inconsistencies") or []
                if c2pa_st != "INVALID" and not incons:
                    issues.append("[metadata] Flagged SUSPICIOUS without INVALID C2PA signature or concrete metadata inconsistency.")

            # Claim RAG citation verification
            if aid == "claim" and rec.details:
                retrieved_ids = {
                    str(h.get("doc_id"))
                    for h in (rec.details.get("retrieved_evidence") or [])
                    if isinstance(h, dict) and h.get("doc_id")
                }
                for cr in rec.details.get("claim_results") or []:
                    for cid in cr.get("citations") or []:
                        if str(cid) not in retrieved_ids:
                            issues.append(f"[claim] Fabricated/unretrieved citation detected: '{cid}'.")
                checks_passed.append(f"[claim] Verified citations against {len(retrieved_ids)} retrieved passage(s).")

        # 2) Validate Lead Report consistency
        if lead_report:
            cls = lead_report.get("classification")
            if cls == "Suspicious":
                any_susp = any(r.finding_status == FindingSeverity.SUSPICIOUS for r in agent_results.values())
                if not any_susp:
                    issues.append("[lead] Lead report classified 'Suspicious' without any suspicious specialist evidence.")
            checks_passed.append(f"[lead] Verified Lead classification '{cls}' against specialist records.")

        finding = FindingSeverity.VERIFIED if not issues else FindingSeverity.INCONCLUSIVE
        summary = (
            f"Evidence verification passed all {len(checks_passed)} deterministic check(s) with 0 integrity issues."
            if not issues
            else f"Evidence verification flagged {len(issues)} issue(s) across {len(agent_results)} specialist(s)."
        )

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=finding,
            score=None,
            predicted_class="EVIDENCE_VERIFIED" if not issues else "VERIFICATION_ISSUES",
            summary=summary,
            evidence=[{"check": c, "status": "pass"} for c in checks_passed] + [{"issue": i, "status": "fail"} for i in issues],
            models_used=[{"model": "Deterministic Evidence Verifier", "status": "Executed", "detail": f"{len(checks_passed)} checks, {len(issues)} issues"}],
            details={"checks_passed": checks_passed, "issues": issues},
            warnings=issues,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
