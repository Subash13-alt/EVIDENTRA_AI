"""SQLite persistence layer for investigations, agent results, and hash-chained audit logs."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.schemas import (
    AgentResultRecord,
    AssessmentClassification,
    AuditEvent,
    ExecutionStatus,
    InvestigationDetail,
    InvestigationSummary,
    MediaModality,
    utc_now_iso,
)
from services.file_service import compute_sha256_bytes


class DatabaseService:
    """Thread-safe SQLite store for EVIDENTRA AI forensic records."""

    def __init__(self, settings: Settings | None = None, db_path: Path | None = None) -> None:
        self.settings = settings or get_settings()
        self.db_path = db_path or self.settings.db_file
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS investigations (
                    id TEXT PRIMARY KEY,
                    file_name TEXT NOT NULL,
                    file_path TEXT,
                    file_size INTEGER NOT NULL,
                    media_type TEXT NOT NULL,
                    sha256_hash TEXT NOT NULL,
                    claim_text TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    verdict TEXT NOT NULL DEFAULT 'warn',
                    classification TEXT NOT NULL DEFAULT 'Inconclusive',
                    agents_json TEXT NOT NULL,
                    agent_statuses_json TEXT NOT NULL,
                    review_status TEXT NOT NULL DEFAULT 'Pending',
                    override_verdict TEXT,
                    review_note TEXT,
                    stage2_triggered INTEGER NOT NULL DEFAULT 0,
                    conflict_detected INTEGER NOT NULL DEFAULT 0,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    lead_report_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS agent_results (
                    investigation_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (investigation_id, agent_id),
                    FOREIGN KEY (investigation_id) REFERENCES investigations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    investigation_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    event_hash TEXT NOT NULL,
                    payload_hash TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (investigation_id) REFERENCES investigations(id) ON DELETE CASCADE
                );
                """
            )

    def create_investigation(
        self,
        investigation_id: str,
        file_name: str,
        file_path: Optional[str],
        file_size: int,
        media_type: MediaModality,
        sha256_hash: str,
        claim_text: str,
        agents: List[str],
    ) -> InvestigationDetail:
        now = utc_now_iso()
        agent_statuses = {a: ExecutionStatus.PENDING.value for a in agents}
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO investigations (
                    id, file_name, file_path, file_size, media_type, sha256_hash,
                    claim_text, created_at, status, verdict, classification,
                    agents_json, agent_statuses_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    investigation_id,
                    file_name,
                    file_path,
                    file_size,
                    media_type.value,
                    sha256_hash,
                    claim_text,
                    now,
                    ExecutionStatus.PENDING.value,
                    "warn",
                    AssessmentClassification.INCONCLUSIVE.value,
                    json.dumps(agents),
                    json.dumps(agent_statuses),
                ),
            )
            for agent_id in agents:
                rec = AgentResultRecord(
                    agent_id=agent_id,
                    agent_name=agent_id,
                    execution_status=ExecutionStatus.PENDING,
                )
                conn.execute(
                    "INSERT INTO agent_results (investigation_id, agent_id, payload_json, updated_at) VALUES (?, ?, ?, ?)",
                    (investigation_id, agent_id, rec.model_dump_json(), now),
                )

        self.append_audit_event(
            investigation_id,
            f"Evidence ingested ({media_type.value}), SHA-256 {sha256_hash}",
            actor="ingestion",
            payload_hash=sha256_hash,
        )
        self.append_audit_event(
            investigation_id,
            f"Specialists scheduled: {', '.join(agents) if agents else 'none'}",
            actor="orchestrator",
        )
        return self.get_investigation(investigation_id)  # type: ignore[return-value]

    def append_audit_event(
        self,
        investigation_id: str,
        action: str,
        actor: str = "system",
        payload_hash: str = "",
    ) -> AuditEvent:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT event_hash FROM audit_events WHERE investigation_id = ? ORDER BY id DESC LIMIT 1",
                (investigation_id,),
            ).fetchone()
            prev_hash = row["event_hash"] if row else "0" * 64
            event_time = utc_now_iso()
            # Matches frontend Vault chain verification formula: sha256(prev + action + time)
            event_hash = compute_sha256_bytes((prev_hash + action + event_time).encode("utf-8"))
            conn.execute(
                """
                INSERT INTO audit_events (investigation_id, action, event_time, actor, prev_hash, event_hash, payload_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (investigation_id, action, event_time, actor, prev_hash, event_hash, payload_hash),
            )
        return AuditEvent(
            action=action,
            time=event_time,
            actor=actor,
            prev=prev_hash,
            hash=event_hash,
            payload_hash=payload_hash,
        )

    def update_investigation_status(
        self,
        investigation_id: str,
        status: ExecutionStatus,
        verdict: Optional[str] = None,
        classification: Optional[AssessmentClassification] = None,
        agent_statuses: Optional[Dict[str, ExecutionStatus]] = None,
        stage2_triggered: Optional[bool] = None,
        conflict_detected: Optional[bool] = None,
        warnings: Optional[List[str]] = None,
        lead_report: Optional[Dict[str, Any]] = None,
    ) -> None:
        fields: List[str] = ["status = ?"]
        params: List[Any] = [status.value]
        if verdict is not None:
            fields.append("verdict = ?")
            params.append(verdict)
        if classification is not None:
            fields.append("classification = ?")
            params.append(classification.value)
        if agent_statuses is not None:
            fields.append("agent_statuses_json = ?")
            params.append(json.dumps({k: v.value if isinstance(v, ExecutionStatus) else v for k, v in agent_statuses.items()}))
        if stage2_triggered is not None:
            fields.append("stage2_triggered = ?")
            params.append(1 if stage2_triggered else 0)
        if conflict_detected is not None:
            fields.append("conflict_detected = ?")
            params.append(1 if conflict_detected else 0)
        if warnings is not None:
            fields.append("warnings_json = ?")
            params.append(json.dumps(warnings))
        if lead_report is not None:
            fields.append("lead_report_json = ?")
            params.append(json.dumps(lead_report))
        params.append(investigation_id)

        with self._lock, self._connect() as conn:
            conn.execute(f"UPDATE investigations SET {', '.join(fields)} WHERE id = ?", params)

    def save_agent_result(self, investigation_id: str, record: AgentResultRecord) -> None:
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_results (investigation_id, agent_id, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(investigation_id, agent_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (investigation_id, record.agent_id, record.model_dump_json(), now),
            )
            row = conn.execute(
                "SELECT agent_statuses_json FROM investigations WHERE id = ?",
                (investigation_id,),
            ).fetchone()
            if row:
                statuses = json.loads(row["agent_statuses_json"])
                statuses[record.agent_id] = record.execution_status.value
                conn.execute(
                    "UPDATE investigations SET agent_statuses_json = ? WHERE id = ?",
                    (json.dumps(statuses), investigation_id),
                )

    def record_review(
        self,
        investigation_id: str,
        action: str,
        verdict: Optional[str],
        note: str,
        reviewer_id: str,
    ) -> InvestigationDetail:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT id, verdict FROM investigations WHERE id = ?", (investigation_id,)).fetchone()
            if not row:
                raise KeyError(investigation_id)
            override_val = verdict if action == "Overridden" and verdict else None
            conn.execute(
                """
                UPDATE investigations
                SET review_status = ?, override_verdict = COALESCE(?, override_verdict), review_note = ?
                WHERE id = ?
                """,
                (action, override_val, note, investigation_id),
            )
        audit_msg = f"Reviewer ({reviewer_id}): {action}"
        if verdict:
            audit_msg += f" -> {verdict}"
        if note:
            audit_msg += f" ({note})"
        self.append_audit_event(investigation_id, audit_msg, actor=reviewer_id)
        return self.get_investigation(investigation_id)  # type: ignore[return-value]

    def get_file_path(self, investigation_id: str) -> Optional[Path]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT file_path FROM investigations WHERE id = ?", (investigation_id,)).fetchone()
            if not row or not row["file_path"]:
                return None
            return Path(row["file_path"])

    def _row_to_summary(self, row: sqlite3.Row, audit: List[AuditEvent]) -> InvestigationSummary:
        raw_statuses = json.loads(row["agent_statuses_json"])
        agent_statuses = {k: ExecutionStatus(v) for k, v in raw_statuses.items()}
        media_url = f"/investigations/{row['id']}/media" if row["file_path"] else None
        return InvestigationSummary(
            id=row["id"],
            file=row["file_name"],
            size=row["file_size"],
            type=MediaModality(row["media_type"]),
            hash=row["sha256_hash"],
            claim=row["claim_text"],
            date=row["created_at"],
            status=ExecutionStatus(row["status"]),
            verdict=row["verdict"],
            classification=AssessmentClassification(row["classification"]),
            agents=json.loads(row["agents_json"]),
            agent_statuses=agent_statuses,
            review=row["review_status"],
            override=row["override_verdict"],
            review_note=row["review_note"],
            stage2_triggered=bool(row["stage2_triggered"]),
            conflict_detected=bool(row["conflict_detected"]),
            warnings=json.loads(row["warnings_json"]),
            audit=audit,
            media_url=media_url,
        )

    def _fetch_audit(self, conn: sqlite3.Connection, investigation_id: str) -> List[AuditEvent]:
        rows = conn.execute(
            "SELECT action, event_time, actor, prev_hash, event_hash, payload_hash FROM audit_events WHERE investigation_id = ? ORDER BY id ASC",
            (investigation_id,),
        ).fetchall()
        return [
            AuditEvent(
                action=r["action"],
                time=r["event_time"],
                actor=r["actor"],
                prev=r["prev_hash"],
                hash=r["event_hash"],
                payload_hash=r["payload_hash"],
            )
            for r in rows
        ]

    def list_investigations(self) -> List[InvestigationSummary]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM investigations ORDER BY created_at DESC").fetchall()
            return [self._row_to_summary(r, self._fetch_audit(conn, r["id"])) for r in rows]

    def get_investigation(self, investigation_id: str) -> Optional[InvestigationDetail]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM investigations WHERE id = ?", (investigation_id,)).fetchone()
            if not row:
                return None
            audit = self._fetch_audit(conn, investigation_id)
            summary = self._row_to_summary(row, audit)
            agent_rows = conn.execute(
                "SELECT agent_id, payload_json FROM agent_results WHERE investigation_id = ?",
                (investigation_id,),
            ).fetchall()
            agent_results = {
                ar["agent_id"]: AgentResultRecord.model_validate_json(ar["payload_json"])
                for ar in agent_rows
            }
            lead_report = json.loads(row["lead_report_json"])
            return InvestigationDetail(
                **summary.model_dump(),
                agent_results=agent_results,
                lead_report=lead_report,
            )
