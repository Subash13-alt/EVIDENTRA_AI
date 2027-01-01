"""Source Finder Agent coordinator (Agent 6).

Combines three complementary local matching methods:
1. 64-bit Perceptual Hashing (pHash) over local reference collections (originals/, Coverage/image/, CoMoFoD/).
2. OpenCLIP ViT-B-32 + FAISS dense visual similarity search (lazy-loaded & unloaded after use).
3. OpenCV ORB keypoint feature matching to corroborate top candidate pairs (crop/copy-move/re-encode tolerant).

Never claims internet-wide reverse image search.
Similarity does NOT prove original ownership; no match does NOT prove fakery.
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from agents.source_finder_agent.hash_utils import compute_phash_hex
from agents.source_finder_agent.image_indexer import load_or_build_reference_index, search_clip_faiss
from agents.source_finder_agent.schemas import SourceFinderResult
from agents.source_finder_agent.similarity_search import search_similar_images
from app.config import Settings, get_settings
from app.schemas import AgentResultRecord, ExecutionStatus, FindingSeverity, MediaModality, utc_now_iso
from services.model_manager import get_model_manager

PHASH_MAX_HAMMING = 12
CLIP_MATCH_THRESHOLD = 0.78
OPENCV_GOOD_MATCH_MIN = 20


def _load_gray_resized(path: Path, max_dim: int = 640) -> Optional[np.ndarray]:
    """Load an image (including .tif/.tiff via Pillow fallback) as resized grayscale for OpenCV ORB."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        try:
            with Image.open(path) as pim:
                img = np.array(pim.convert("L"))
        except Exception:
            return None
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > max_dim and longest > 0:
        scale = max_dim / float(longest)
        img = cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return img


def _verify_candidates_with_opencv(
    query_path: Path,
    candidates: List[Dict[str, Any]],
    source_root: Path,
    max_candidates: int = 5,
) -> List[Dict[str, Any]]:
    """Verify top candidate reference images using OpenCV ORB keypoint matching (Lowe ratio test)."""
    q_gray = _load_gray_resized(query_path)
    if q_gray is None:
        return []
    orb = cv2.ORB_create(nfeatures=500)
    kp_q, des_q = orb.detectAndCompute(q_gray, None)
    if des_q is None or len(kp_q) < 4:
        return []

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    verified: List[Dict[str, Any]] = []
    seen_paths = set()

    for cand in candidates:
        rel = str(cand.get("relative_path") or "")
        if not rel or rel in seen_paths:
            continue
        seen_paths.add(rel)
        ref_path = source_root / rel
        if not ref_path.is_file():
            continue
        r_gray = _load_gray_resized(ref_path)
        if r_gray is None:
            continue
        kp_r, des_r = orb.detectAndCompute(r_gray, None)
        if des_r is None or len(kp_r) < 4:
            continue
        try:
            raw_matches = bf.knnMatch(des_q, des_r, k=2)
        except cv2.error:
            continue
        good = []
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
                good.append(pair[0])
        denom = max(1, min(len(kp_q), len(kp_r)))
        match_ratio = round(len(good) / float(denom), 4)
        verified.append(
            {
                "reference_id": cand.get("reference_id", ""),
                "filename": cand.get("filename", ""),
                "collection": cand.get("collection", "local"),
                "relative_path": rel,
                "is_tampered_variant": bool(cand.get("is_tampered_variant", False)),
                "paired_original": cand.get("paired_original"),
                "query_keypoints": len(kp_q),
                "reference_keypoints": len(kp_r),
                "good_matches": len(good),
                "match_ratio": match_ratio,
                "structural_corroborated": len(good) >= OPENCV_GOOD_MATCH_MIN,
            }
        )
        if len(verified) >= max_candidates:
            break

    verified.sort(key=lambda x: (x["good_matches"], x["match_ratio"]), reverse=True)
    return verified


class SourceFinderAgent:
    """Specialist Agent 6: Local pHash + OpenCLIP ViT-B-32/FAISS + OpenCV ORB similarity search."""

    agent_id = "source"
    agent_name = "Source Finder"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.source_root = self.settings.datasets_dir / "source_images"
        self.index_file = self.source_root / "reference_index.json"

    def find_sources(
        self,
        file_path: Optional[Path],
        modality: MediaModality,
        investigation_id: str = "standalone",
    ) -> AgentResultRecord:
        started = utc_now_iso()
        t0 = time.perf_counter()

        limitations = [
            "Source discovery is strictly limited to local reference collections (originals/, Coverage/image/, CoMoFoD/).",
            "This agent does NOT perform open-internet reverse image search.",
            "Visual similarity does NOT prove original ownership or authenticity; no match does NOT prove fakery.",
        ]

        ref_items = load_or_build_reference_index(self.source_root, self.index_file)
        if not ref_items:
            explanation = (
                "Local reference-image collection is empty (0 images found across originals/, Coverage/image/, and CoMoFoD/). "
                "Add reference images and rebuild the index to enable local similarity matching."
            )
            res = SourceFinderResult(
                reference_count=0,
                explanation=explanation,
                warnings=[explanation],
                limitations=limitations,
            )
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.DATASET_MISSING,
                applicable=True,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                predicted_class="NO_REFERENCE_DATA",
                summary=explanation,
                models_used=[{"model": "ImageHash (pHash) + OpenCV ORB", "status": "Dataset Missing", "detail": "0 local reference images"}],
                details=res.model_dump(),
                warnings=res.warnings,
                limitations=limitations,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        collections = sorted({it.get("collection", "local") for it in ref_items})
        if file_path is None or modality not in {MediaModality.IMAGE, MediaModality.VIDEO}:
            explanation = (
                f"Source Finder is Not Applicable for {modality.value} submissions because visual similarity matching "
                f"requires an image or video keyframe ({len(ref_items)} local reference image(s) remain indexed across {', '.join(collections)})."
            )
            res = SourceFinderResult(
                reference_count=len(ref_items),
                collections=collections,
                explanation=explanation,
                warnings=["Visual similarity search requires an image or video keyframe."],
                limitations=limitations,
            )
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.NOT_APPLICABLE,
                applicable=False,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                predicted_class="NOT_APPLICABLE",
                summary=explanation,
                models_used=[{"model": "ImageHash (pHash) + OpenCLIP + OpenCV", "status": "Skipped (Non-Visual Modality)"}],
                details=res.model_dump(),
                warnings=res.warnings,
                limitations=limitations,
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        query_path = file_path
        tmp_frame: Optional[Path] = None
        warnings: List[str] = []
        top_clip_candidates: List[Dict[str, Any]] = []
        clip_matches: List[Dict[str, Any]] = []
        opencv_matches: List[Dict[str, Any]] = []
        clip_note: Optional[str] = None
        mgr = get_model_manager(self.settings)

        try:
            if modality == MediaModality.VIDEO:
                cap = cv2.VideoCapture(str(file_path))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total_frames > 4:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
                ok, frame = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                cap.release()
                if not ok:
                    raise ValueError("Could not extract representative video frame for similarity comparison.")
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tmp_frame = Path(tf.name)
                cv2.imwrite(str(tmp_frame), frame)
                query_path = tmp_frame

            # 1) 64-bit Perceptual Hashing
            query_phash = compute_phash_hex(query_path)
            matches = search_similar_images(query_phash, ref_items, top_k=5, max_hamming=PHASH_MAX_HAMMING)

            # 2) OpenCLIP ViT-B-32 + FAISS dense visual similarity
            with Image.open(query_path) as qimg:
                top_clip_candidates, clip_note = search_clip_faiss(qimg, self.source_root, self.settings, top_k=5)
            if clip_note:
                warnings.append(clip_note)
            clip_matches = [c for c in top_clip_candidates if float(c.get("clip_cosine_similarity", 0.0)) >= CLIP_MATCH_THRESHOLD]

            # 3) OpenCV ORB keypoint verification over union of top pHash + CLIP candidates
            cand_pool: List[Dict[str, Any]] = [m.model_dump() for m in matches] + list(top_clip_candidates[:5])
            opencv_matches = _verify_candidates_with_opencv(query_path, cand_pool, self.source_root, max_candidates=5)
        except Exception as exc:
            return AgentResultRecord(
                investigation_id=investigation_id,
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                execution_status=ExecutionStatus.FAILED,
                applicable=True,
                finding_status=FindingSeverity.INCONCLUSIVE,
                score=None,
                summary=f"Source similarity search failed: {exc}",
                limitations=limitations,
                error=str(exc),
                started_at=started,
                completed_at=utc_now_iso(),
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
        finally:
            if tmp_frame is not None:
                tmp_frame.unlink(missing_ok=True)
            # Keep memory clean on 6 GB VRAM / 16 GB RAM laptops
            mgr.unload("source_openclip")

        strong_cv = [o for o in opencv_matches if o.get("structural_corroborated")]
        top_sim: Optional[float] = None

        if matches:
            top = matches[0]
            top_sim = top.similarity
            pair_note = f" (COVERAGE tampered variant paired with {top.paired_original})" if top.is_tampered_variant and top.paired_original else ""
            cv_note = f" OpenCV ORB confirmed {strong_cv[0]['good_matches']} good keypoint match(es) on '{strong_cv[0]['filename']}'." if strong_cv else ""
            explanation = (
                f"Source Finder found {len(matches)} perceptual hash match(es) across {len(ref_items)} local reference image(s) "
                f"({', '.join(collections)}). Closest match: '{top.filename}'{pair_note} "
                f"(pHash similarity {top.similarity:.2%}, Hamming distance {top.hamming_distance}).{cv_note} "
                "Note: visual similarity alone does not prove original ownership or authenticity."
            )
            pred_class = "REFERENCE_MATCH_FOUND"
        elif clip_matches:
            top_c = clip_matches[0]
            top_sim = float(top_c["clip_cosine_similarity"])
            pair_note = f" (COVERAGE tampered variant paired with {top_c['paired_original']})" if top_c.get("is_tampered_variant") and top_c.get("paired_original") else ""
            cv_note = f" OpenCV ORB corroborated {strong_cv[0]['good_matches']} good keypoint match(es) on '{strong_cv[0]['filename']}'." if strong_cv else " OpenCV ORB found limited local keypoint overlap (possible crop/heavy transform)."
            explanation = (
                f"No exact pHash match (Hamming <= {PHASH_MAX_HAMMING}) was found, but OpenCLIP ViT-B-32 matched "
                f"'{top_c['filename']}'{pair_note} across {len(ref_items)} reference image(s) ({', '.join(collections)}) "
                f"with cosine similarity {top_sim:.3f} (threshold >= {CLIP_MATCH_THRESHOLD}).{cv_note} "
                "Similarity does not prove ownership."
            )
            pred_class = "SEMANTIC_MATCH_FOUND"
        elif strong_cv:
            top_o = strong_cv[0]
            top_sim = round(float(top_o["match_ratio"]), 4)
            explanation = (
                f"No pHash or OpenCLIP match crossed threshold, but OpenCV ORB detected {top_o['good_matches']} matching local keypoints "
                f"with '{top_o['filename']}' ({top_o['collection']}, ratio {top_o['match_ratio']:.2%}). "
                "Review candidate manually; keypoint overlap alone does not prove ownership."
            )
            pred_class = "KEYPOINT_MATCH_FOUND"
        else:
            best_clip_txt = (
                f" Closest OpenCLIP neighbor was '{top_clip_candidates[0]['filename']}' at cosine {top_clip_candidates[0]['clip_cosine_similarity']:.3f} "
                f"(below match threshold {CLIP_MATCH_THRESHOLD})."
                if top_clip_candidates
                else ""
            )
            explanation = (
                f"No matching source image was found within thresholds across {len(ref_items)} local reference image(s) "
                f"({', '.join(collections)}; pHash Hamming <= {PHASH_MAX_HAMMING}, OpenCLIP cosine >= {CLIP_MATCH_THRESHOLD}, "
                f"OpenCV ORB >= {OPENCV_GOOD_MATCH_MIN} good matches).{best_clip_txt} "
                "Because search is restricted to local reference datasets (not the open internet), no match does NOT prove the media is fake or manipulated."
            )
            pred_class = "NO_MATCH_FOUND"

        details = SourceFinderResult(
            query_phash=query_phash,
            reference_count=len(ref_items),
            collections=collections,
            matches=matches,
            clip_matches=clip_matches,
            top_clip_candidates=top_clip_candidates,
            opencv_matches=opencv_matches,
            clip_threshold=CLIP_MATCH_THRESHOLD,
            phash_max_hamming=PHASH_MAX_HAMMING,
            explanation=explanation,
            warnings=warnings,
            limitations=limitations,
        ).model_dump()

        models_used = [
            {
                "model": "ImageHash (64-bit pHash)",
                "status": "Executed",
                "detail": f"Compared against {len(ref_items)} local reference image(s) ({', '.join(collections)})",
            },
            {
                "model": "OpenCLIP ViT-B-32 + FAISS",
                "status": "Unavailable" if clip_note else "Executed",
                "detail": (
                    clip_note
                    if clip_note
                    else f"{len(clip_matches)} match(es) >= {CLIP_MATCH_THRESHOLD} (top={top_clip_candidates[0]['clip_cosine_similarity']:.3f})"
                    if top_clip_candidates
                    else "0 semantic matches"
                ),
            },
            {
                "model": "OpenCV ORB Keypoint Matcher",
                "status": "Executed",
                "detail": f"Verified {len(opencv_matches)} top candidate(s); {len(strong_cv)} corroborated (>= {OPENCV_GOOD_MATCH_MIN} good matches)",
            },
        ]

        evidence = [
            {"type": "phash_matches", "count": len(matches), "top": matches[0].model_dump() if matches else None},
            {"type": "clip_matches", "count": len(clip_matches), "top": clip_matches[0] if clip_matches else None, "closest_below_threshold": top_clip_candidates[0] if (not clip_matches and top_clip_candidates) else None},
            {"type": "opencv_orb_verification", "count": len(opencv_matches), "corroborated": len(strong_cv), "top": opencv_matches[0] if opencv_matches else None},
        ]

        return AgentResultRecord(
            investigation_id=investigation_id,
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            execution_status=ExecutionStatus.COMPLETED,
            applicable=True,
            finding_status=FindingSeverity.INCONCLUSIVE,  # Similarity never proves authenticity or fakery alone
            score=top_sim,
            predicted_class=pred_class,
            summary=explanation,
            evidence=evidence,
            models_used=models_used,
            details=details,
            warnings=warnings,
            limitations=limitations,
            started_at=started,
            completed_at=utc_now_iso(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
