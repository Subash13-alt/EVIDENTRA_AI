"""LangGraph StateGraph definition for Lead Investigation Agent (14-agent architecture)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from langgraph.graph import END, START, StateGraph

from agents.audio_agent.audio_agent import AudioDetectionAgent
from agents.claim_rag_agent.claim_agent import ClaimVerificationAgent
from agents.claim_rag_agent.content_extractor import extract_claim_text_from_media
from agents.document_agent.document_agent import DocumentForensicsAgent
from agents.image_agent.image_agent import ImageDetectionAgent
from agents.metadata_agent.metadata_agent import MetadataAnalysisAgent
from agents.source_finder_agent.source_finder_agent import SourceFinderAgent
from agents.supporting.anomaly_agent import AnomalyDetectionAgent
from agents.supporting.evidence_verification_agent import EvidenceVerificationAgent
from agents.supporting.integrity_audit_agent import IntegrityAuditAgent
from agents.supporting.preprocessing_agent import MediaPreprocessingAgent
from agents.video_agent.video_agent import VideoDetectionAgent
from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, ExecutionStatus, MediaModality, utc_now_iso
from lead_agent.evidence_fusion import fuse_specialist_evidence
from lead_agent.prompts import LEAD_SYSTEM_PROMPT, build_lead_synthesis_prompt
from lead_agent.routing import route_agents_for_modality
from lead_agent.schemas import LeadInvestigationReport
from lead_agent.state import InvestigationState
from services.model_manager import get_model_manager
from services.ollama_service import OllamaService


def build_investigation_graph(settings: Settings | None = None):
    """Construct and compile the LangGraph StateGraph orchestrating specialist + supporting agents."""
    cfg = settings or get_settings()

    image_agent = ImageDetectionAgent(cfg)
    video_agent = VideoDetectionAgent(cfg)
    audio_agent = AudioDetectionAgent(cfg)
    document_agent = DocumentForensicsAgent(cfg)
    claim_agent = ClaimVerificationAgent(cfg)
    metadata_agent = MetadataAnalysisAgent(cfg)
    source_agent = SourceFinderAgent(cfg)
    # Supporting workflow agents (10, 11, 13, 14)
    preprocessing_agent = MediaPreprocessingAgent()
    anomaly_agent = AnomalyDetectionAgent()
    evidence_verifier = EvidenceVerificationAgent()
    integrity_agent = IntegrityAuditAgent()
    ollama = OllamaService(cfg)
    mgr = get_model_manager(cfg)

    def intake_node(state: InvestigationState) -> Dict:
        trace = list(state.get("trace", []))
        trace.append({"node": "intake", "time": utc_now_iso(), "detail": f"Modality={state['modality']}, File={state['file_name']}"})
        return {"trace": trace}

    def route_agents_node(state: InvestigationState) -> Dict:
        modality = MediaModality(state["modality"])
        selected = state.get("selected_agents") or route_agents_for_modality(modality)
        trace = list(state.get("trace", []))
        trace.append({"node": "route_agents", "time": utc_now_iso(), "detail": f"Routed to {selected}"})
        return {"selected_agents": selected, "trace": trace}

    def run_specialists_node(state: InvestigationState) -> Dict:
        inv_id = state["investigation_id"]
        file_path = Path(state["file_path"]) if state.get("file_path") else None
        modality = MediaModality(state["modality"])
        claim_text = state.get("claim_text", "")
        callback = state.get("on_agent_update")
        results: Dict[str, Dict] = {}
        trace = list(state.get("trace", []))

        # Agent 13 – Media Preprocessing & Quality (deterministic, lightweight)
        prep_rec = preprocessing_agent.inspect(inv_id, file_path, modality)
        results["preprocessing"] = prep_rec.model_dump()
        trace.append({"node": "supporting:preprocessing", "time": utc_now_iso(), "status": prep_rec.execution_status.value})

        for agent_id in state.get("selected_agents", []):
            running_rec = AgentResultRecord(
                investigation_id=inv_id,
                agent_id=agent_id,
                agent_name=agent_id,
                execution_status=ExecutionStatus.RUNNING,
                started_at=utc_now_iso(),
            )
            if callback:
                callback(agent_id, running_rec)

            try:
                if agent_id == "image":
                    if modality == MediaModality.IMAGE and file_path:
                        rec = image_agent.analyze_image(file_path, investigation_id=inv_id)
                    elif modality == MediaModality.VIDEO:
                        rec = AgentResultRecord(
                            investigation_id=inv_id,
                            agent_id="image",
                            agent_name="Image Forensics",
                            execution_status=ExecutionStatus.COMPLETED,
                            applicable=True,
                            summary="Video frames analyzed via Image Detection Agent inside Video & Synchronization pipeline.",
                            started_at=running_rec.started_at,
                            completed_at=utc_now_iso(),
                        )
                    else:
                        rec = AgentResultRecord(
                            investigation_id=inv_id,
                            agent_id="image",
                            agent_name="Image Forensics",
                            execution_status=ExecutionStatus.NOT_APPLICABLE,
                            applicable=False,
                            summary="No still image input for this modality.",
                            started_at=running_rec.started_at,
                            completed_at=utc_now_iso(),
                        )
                elif agent_id == "video":
                    rec = video_agent.analyze_video(file_path, investigation_id=inv_id) if file_path else AgentResultRecord(
                        investigation_id=inv_id, agent_id="video", agent_name="Video & Synchronization",
                        execution_status=ExecutionStatus.FAILED, error="No video file path",
                    )
                elif agent_id == "audio":
                    rec = audio_agent.analyze_audio(file_path, investigation_id=inv_id) if file_path else AgentResultRecord(
                        investigation_id=inv_id, agent_id="audio", agent_name="Audio Forensics",
                        execution_status=ExecutionStatus.FAILED, error="No audio file path",
                    )
                elif agent_id == "document":
                    rec = document_agent.analyze_document(file_path, investigation_id=inv_id)
                elif agent_id == "claim":
                    if (claim_text or "").strip():
                        rec = claim_agent.verify_claim(claim_text, investigation_id=inv_id)
                    else:
                        extracted = extract_claim_text_from_media(
                            file_path,
                            modality,
                            ffmpeg_path=cfg.ffmpeg_path,
                            tesseract_cmd=cfg.tesseract_cmd,
                        )
                        rec = claim_agent.verify_claim(
                            claim_text="",
                            investigation_id=inv_id,
                            extracted_text=extracted.get("text", ""),
                            content_source=extracted.get("source", "none"),
                            extraction_notes=extracted.get("notes", []),
                            unavailable_checks=extracted.get("unavailable_checks", []),
                        )
                elif agent_id == "metadata":
                    rec = metadata_agent.analyze_file(file_path, text_claim=claim_text, investigation_id=inv_id)
                elif agent_id == "source":
                    rec = source_agent.find_sources(file_path, modality=modality, investigation_id=inv_id)
                else:
                    rec = AgentResultRecord(
                        investigation_id=inv_id,
                        agent_id=agent_id,
                        agent_name=agent_id,
                        execution_status=ExecutionStatus.NOT_IMPLEMENTED,
                        summary=f"Agent '{agent_id}' is not implemented.",
                    )
            except Exception as exc:
                rec = AgentResultRecord(
                    investigation_id=inv_id,
                    agent_id=agent_id,
                    agent_name=agent_id,
                    execution_status=ExecutionStatus.FAILED,
                    summary=f"Unhandled error in agent '{agent_id}': {exc}",
                    error=str(exc),
                    started_at=running_rec.started_at,
                    completed_at=utc_now_iso(),
                )

            results[agent_id] = rec.model_dump()
            if callback:
                callback(agent_id, rec)
            trace.append({"node": f"specialist:{agent_id}", "time": utc_now_iso(), "status": rec.execution_status.value})

        # Propagate actual video frame analysis into 'image' entry for video investigations
        if modality == MediaModality.VIDEO and "video" in results and "image" in results:
            v_rec = AgentResultRecord.model_validate(results["video"])
            v_frames = (v_rec.details or {}).get("frames", [])
            face_frames = [f for f in v_frames if f.get("faces_detected", 0) > 0]
            img_rec = AgentResultRecord(
                investigation_id=inv_id,
                agent_id="image",
                agent_name="Image Forensics",
                execution_status=v_rec.execution_status,
                finding_status=v_rec.finding_status,
                score=v_rec.score,
                predicted_class=v_rec.predicted_class,
                summary=f"Evaluated {len(v_frames)} sampled video frame(s) ({len(face_frames)} with detected faces) via EfficientNet-B0 FF++ C23.",
                models_used=v_rec.models_used,
                details={"sampled_frames": len(v_frames), "face_frames": len(face_frames), "frames": v_frames[:6]},
                warnings=v_rec.warnings,
                limitations=v_rec.limitations,
                error=v_rec.error,
                started_at=v_rec.started_at,
                completed_at=v_rec.completed_at,
            )
            results["image"] = img_rec.model_dump()
            if callback:
                callback("image", img_rec)

        # Free heavy PyTorch/ONNX models before Ollama Lead synthesis (6 GB VRAM protection!)
        mgr.unload_all(heavy_only=True)

        # Agent 10 – Anomaly Detection
        parsed_so_far = {k: AgentResultRecord.model_validate(v) for k, v in results.items()}
        anom_rec = anomaly_agent.analyze(inv_id, parsed_so_far, preprocessing_info=prep_rec.details)
        results["anomaly"] = anom_rec.model_dump()
        trace.append({"node": "supporting:anomaly", "time": utc_now_iso(), "status": anom_rec.execution_status.value})

        # Agent 14 – Evidence Integrity & Audit Snapshot
        models_invoked = [m for r in parsed_so_far.values() for m in r.models_used]
        int_rec = integrity_agent.record_snapshot(inv_id, file_path, models_invoked=models_invoked)
        results["integrity_audit"] = int_rec.model_dump()
        trace.append({"node": "supporting:integrity_audit", "time": utc_now_iso(), "status": int_rec.execution_status.value})

        return {"agent_results": results, "trace": trace}

    def fuse_evidence_node(state: InvestigationState) -> Dict:
        parsed = {k: AgentResultRecord.model_validate(v) for k, v in state.get("agent_results", {}).items()}
        modality = MediaModality(state["modality"]) if state.get("modality") else None
        fusion = fuse_specialist_evidence(parsed, modality=modality)
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "fuse_evidence",
                "time": utc_now_iso(),
                "classification": fusion.classification.value,
                "stage2_triggered": fusion.stage2_triggered,
                "agent_counts": fusion.agent_counts,
            }
        )
        return {"fusion_result": fusion.model_dump(), "trace": trace}

    def should_run_stage2(state: InvestigationState) -> str:
        fusion = state.get("fusion_result", {})
        return "stage2" if fusion.get("stage2_triggered") else "synthesize"

    def stage2_recheck_node(state: InvestigationState) -> Dict:
        fusion = state.get("fusion_result", {})
        notes: list[str] = []
        if fusion.get("disagreements"):
            notes.extend(fusion["disagreements"])
        notes.append(
            "Stage 2 cross-modal check completed: conflicting or borderline signals are preserved for mandatory human review; "
            "no single modality clears anomalies in another modality."
        )
        trace = list(state.get("trace", []))
        trace.append({"node": "stage2_recheck", "time": utc_now_iso(), "notes": notes})
        return {"stage2_notes": notes, "trace": trace}

    def synthesize_report_node(state: InvestigationState) -> Dict:
        inv_id = state["investigation_id"]
        fusion_dict = state.get("fusion_result", {})
        warnings = list(state.get("warnings", []))
        stage2_notes = list(state.get("stage2_notes", []))
        results = dict(state.get("agent_results", {}))

        compact_payload = {
            "investigation_id": inv_id,
            "file_name": state["file_name"],
            "modality": state["modality"],
            "classification": fusion_dict.get("classification"),
            "fused_score": fusion_dict.get("fused_score"),
            "conflict_detected": fusion_dict.get("conflict_detected"),
            "verified_findings": fusion_dict.get("verified_findings", []),
            "model_interpretations": fusion_dict.get("model_interpretations", []),
            "missing_evidence": fusion_dict.get("missing_evidence", []),
            "stage2_notes": stage2_notes,
        }

        llm_model_used = None
        summary_text, llm_model_used, llm_errors = ollama.generate_with_fallback(
            prompt=build_lead_synthesis_prompt(compact_payload),
            primary_model=cfg.ollama_lead_model,
            fallback_model=cfg.ollama_secondary_model,
            system=LEAD_SYSTEM_PROMPT,
            temperature=0.1,
            num_predict=384,
        )
        if llm_errors:
            if llm_model_used:
                warnings.append(
                    f"Lead LLM primary model failed; used fallback '{llm_model_used}' ({'; '.join(llm_errors)})."
                )
            else:
                warnings.append(
                    f"Lead LLM synthesis unavailable; used deterministic summary ({'; '.join(llm_errors)})."
                )
        if not summary_text:
            summary_text = " ".join(fusion_dict.get("reasoning_steps", []))
            if stage2_notes:
                summary_text += " " + " ".join(stage2_notes)

        # Always attach BOTH separate document assessments verbatim when Document Agent ran
        doc_rec_dict = results.get("document")
        doc_assessment = None
        ai_content_assessment = None
        if isinstance(doc_rec_dict, dict):
            doc_details = doc_rec_dict.get("details") or {}
            doc_assessment = doc_details.get("authenticity_assessment")
            ai_content_assessment = doc_details.get("ai_content_assessment")
            prepend_parts = []
            if ai_content_assessment and ai_content_assessment.get("explanation"):
                ai_hdr = f"AI-Generated Content Assessment: {ai_content_assessment.get('assessment', 'Inconclusive')}."
                if ai_content_assessment["explanation"] not in summary_text:
                    prepend_parts.append(f"{ai_hdr} {ai_content_assessment['explanation']}")
            if doc_assessment and doc_assessment.get("explanation"):
                doc_hdr = f"Document Authenticity Assessment: {doc_assessment.get('classification', 'INCONCLUSIVE')}."
                if doc_assessment["explanation"] not in summary_text:
                    prepend_parts.append(f"{doc_hdr} {doc_assessment['explanation']}")
            if prepend_parts:
                summary_text = (
                    "\n\n".join(prepend_parts + ([summary_text] if summary_text else []))
                ).strip()

        report_dict = LeadInvestigationReport(
            investigation_id=inv_id,
            classification=fusion_dict["classification"],
            verdict_badge=fusion_dict["verdict_badge"],
            fused_score=fusion_dict.get("fused_score"),
            agent_counts=fusion_dict.get("agent_counts", {}),
            conflict_detected=bool(fusion_dict.get("conflict_detected")),
            stage2_triggered=bool(fusion_dict.get("stage2_triggered")),
            summary=summary_text,
            llm_model_used=llm_model_used,
            fusion=fusion_dict,
            stage2_notes=stage2_notes,
            warnings=warnings,
            agent_trace=list(state.get("trace", [])),
        ).model_dump()
        if doc_assessment:
            report_dict["document_authenticity_assessment"] = doc_assessment
        if ai_content_assessment:
            report_dict["ai_generated_content_assessment"] = ai_content_assessment

        # Attach structured summaries for Claim Verification, Metadata & Provenance, and Source Finder
        core_provenance: Dict[str, Dict] = {}
        for aid in ("claim", "metadata", "source"):
            rdict = results.get(aid)
            if isinstance(rdict, dict):
                det = rdict.get("details") or {}
                core_provenance[aid] = {
                    "agent_name": rdict.get("agent_name"),
                    "execution_status": rdict.get("execution_status"),
                    "finding_status": rdict.get("finding_status"),
                    "predicted_class": rdict.get("predicted_class"),
                    "explanation": det.get("explanation") or rdict.get("summary") or "",
                    "unavailable_checks": det.get("unavailable_checks") or [],
                    "warnings": rdict.get("warnings") or [],
                }
        if core_provenance:
            report_dict["provenance_and_claim_assessments"] = core_provenance

        # Dedicated structured C2PA Content Credentials summary (separate from EXIF & AI detectors)
        meta_det = (results.get("metadata") or {}).get("details") or {}
        doc_det = (results.get("document") or {}).get("details") or {}
        c2pa_src_status = meta_det.get("c2pa_status") or doc_det.get("c2pa_status")
        c2pa_src_details = meta_det.get("c2pa_details") or doc_det.get("c2pa_details") or {}
        if c2pa_src_status:
            report_dict["c2pa_provenance"] = {
                "status": c2pa_src_status,
                **c2pa_src_details,
            }

        # Agent 11 – Evidence Verification over all specialists + final Lead report
        parsed_all = {k: AgentResultRecord.model_validate(v) for k, v in results.items()}
        ver_rec = evidence_verifier.verify(inv_id, parsed_all, lead_report=report_dict)
        results["evidence_verification"] = ver_rec.model_dump()
        report_dict["evidence_verification"] = ver_rec.model_dump()

        return {"lead_report": report_dict, "agent_results": results, "warnings": warnings}

    graph = StateGraph(InvestigationState)
    graph.add_node("intake", intake_node)
    graph.add_node("route_agents", route_agents_node)
    graph.add_node("run_specialists", run_specialists_node)
    graph.add_node("fuse_evidence", fuse_evidence_node)
    graph.add_node("stage2", stage2_recheck_node)
    graph.add_node("synthesize", synthesize_report_node)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "route_agents")
    graph.add_edge("route_agents", "run_specialists")
    graph.add_edge("run_specialists", "fuse_evidence")
    graph.add_conditional_edges(
        "fuse_evidence",
        should_run_stage2,
        {"stage2": "stage2", "synthesize": "synthesize"},
    )
    graph.add_edge("stage2", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
