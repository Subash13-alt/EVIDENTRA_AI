"""Run honest independent evaluations of all installed EVIDENTRA AI models (Agent 9).

Saves real metrics (accuracy, precision, recall, F1, confusion matrix, FPR, FNR, latency)
to backend/reports/model_evaluation.json. Never invents metrics; marks unavailable models BLOCKED.
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from agents.audio_agent.audio_agent import AudioDetectionAgent
from agents.image_agent.detector import EfficientNetFFPPDetector
from agents.image_agent.face_detection import crop_face_with_margin, detect_faces
from agents.image_agent.imager_detector import Imager1ProDetector
from agents.image_agent.smaug_detector import SmaugImageDetector
from agents.metadata_agent.metadata_agent import MetadataAnalysisAgent
from agents.source_finder_agent.source_finder_agent import SourceFinderAgent
from agents.supporting.model_calibration_agent import ModelCalibrationAgent, compute_binary_metrics
from agents.video_agent.frame_extractor import extract_sampled_frames
from agents.video_agent.ftims_video_detector import FTIMSVideoDetector
from agents.video_agent.gpttrace_detector import GPTTraceVideoDetector
from app.config import get_settings
from app.schemas import MediaModality
from services.model_manager import get_model_manager


def eval_image_models(settings, n_per_class: int = 12) -> Dict:
    rng = random.Random(42)
    reals = rng.sample(sorted((settings.datasets_dir / "image" / "real").glob("*.jpg")), n_per_class)
    fakes = rng.sample(sorted((settings.datasets_dir / "image" / "fake").glob("*.jpg")), n_per_class)
    pairs = [(0, p) for p in reals] + [(1, p) for p in fakes]
    mgr = get_model_manager(settings)
    out = {}

    # 1) EfficientNet-B0 FF++ C23 (face-only domain)
    print(f"\n[EVAL] Xicor9/efficientnet-b0-ffpp-c23 ({len(pairs)} imgs)...")
    ffpp = EfficientNetFFPPDetector(settings)
    yt, ys, times = [], [], []
    for label, p in pairs:
        with Image.open(p) as im:
            rgb = im.convert("RGB")
        faces = detect_faces(rgb)
        if not faces:
            continue
        crop, _ = crop_face_with_margin(rgb, faces[0])
        t0 = time.perf_counter()
        res = ffpp.predict(crop)
        times.append(time.perf_counter() - t0)
        if res.fake_probability is not None:
            yt.append(label)
            ys.append(res.fake_probability)
    out["efficientnet_b0_ffpp_c23"] = {
        **compute_binary_metrics(yt, ys, threshold=0.50),
        "skipped_no_face": len(pairs) - len(yt),
        "avg_latency_sec": round(sum(times) / len(times), 3) if times else None,
        "domain_note": "FaceForensics++ C23 face swaps only; dataset images may be general AI/real faces.",
    }
    print("  ->", out["efficientnet_b0_ffpp_c23"])
    mgr.unload_all(heavy_only=True)

    # 2) Imagers/imager-1-pro (ConvNeXt-Base)
    print(f"\n[EVAL] Imagers/imager-1-pro ({len(pairs)} imgs)...")
    imager = Imager1ProDetector(settings)
    if imager.is_available():
        yt, ys, times = [], [], []
        for label, p in pairs:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
            t0 = time.perf_counter()
            res = imager.predict(rgb)
            times.append(time.perf_counter() - t0)
            if res.ai_probability is not None:
                yt.append(label)
                ys.append(res.ai_probability)
        out["imager_1_pro"] = {
            **compute_binary_metrics(yt, ys, threshold=0.64),
            "avg_latency_sec": round(sum(times) / len(times), 3) if times else None,
        }
        print("  ->", out["imager_1_pro"])
        mgr.unload_all(heavy_only=True)
    else:
        out["imager_1_pro"] = {"status": "BLOCKED", "reason": "Weights not downloaded"}

    # 3) Smaug-AI-Image-Detector (small sample on CPU for speed)
    smaug = SmaugImageDetector(settings)
    smaug_pairs = pairs[:2] + pairs[n_per_class : n_per_class + 2]
    print(f"\n[EVAL] abacusai/Smaug-AI-Image-Detector ({len(smaug_pairs)} imgs, crops=1 on CPU)...")
    if smaug.is_available():
        yt, ys, times = [], [], []
        err = None
        for label, p in smaug_pairs:
            with Image.open(p) as im:
                rgb = im.convert("RGB")
            t0 = time.perf_counter()
            res = smaug.predict(rgb, crops=1)
            times.append(time.perf_counter() - t0)
            if res.error:
                err = res.error
                break
            if res.ai_probability is not None:
                yt.append(label)
                ys.append(res.ai_probability)
        if yt:
            out["smaug_ai_image_detector"] = {
                **compute_binary_metrics(yt, ys, threshold=0.50),
                "avg_latency_sec": round(sum(times) / len(times), 3) if times else None,
                "crops": 1,
            }
        else:
            out["smaug_ai_image_detector"] = {"status": "ERROR", "error": err}
        print("  ->", out["smaug_ai_image_detector"])
        mgr.unload_all(heavy_only=True)
    else:
        out["smaug_ai_image_detector"] = {"status": "BLOCKED", "reason": "Weights not downloaded"}
    return out


def eval_video_models(settings, n_per_class: int = 4) -> Dict:
    rng = random.Random(42)
    reals = rng.sample(sorted((settings.datasets_dir / "video" / "real").glob("*.mp4")), n_per_class)
    fakes = rng.sample(sorted((settings.datasets_dir / "video" / "fake").glob("*.mp4")), n_per_class)
    pairs = [(0, p) for p in reals] + [(1, p) for p in fakes]
    mgr = get_model_manager(settings)
    out = {}

    # 1) FTIMSDeepFake Video Detector
    print(f"\n[EVAL] FTIMSDeepFake/deepfake-video-detector ({len(pairs)} videos)...")
    ftims = FTIMSVideoDetector(settings)
    if ftims.is_available():
        import shutil

        yt, ys, times = [], [], []
        tmp_base = settings.uploads_dir / "temporary" / "eval_ftims"
        for idx, (label, p) in enumerate(pairs):
            td = tmp_base / f"v_{idx}"
            try:
                frames = extract_sampled_frames(p, td, sample_fps=2.0, max_frames=16)
                t0 = time.perf_counter()
                res = ftims.predict_frames([f.image_path for f in frames])
                times.append(time.perf_counter() - t0)
                if res.fake_probability is not None:
                    yt.append(label)
                    ys.append(res.fake_probability)
            finally:
                shutil.rmtree(td, ignore_errors=True)
        shutil.rmtree(tmp_base, ignore_errors=True)
        out["ftims_deepfake_video"] = {
            **compute_binary_metrics(yt, ys, threshold=0.50),
            "skipped_no_faces": len(pairs) - len(yt),
            "avg_latency_sec": round(sum(times) / len(times), 3) if times else None,
        }
        print("  ->", out["ftims_deepfake_video"])
        mgr.unload_all(heavy_only=True)
    else:
        out["ftims_deepfake_video"] = {"status": "BLOCKED", "reason": "ONNX weights missing"}

    # 2) GPTTrace Video Detector v8 (self-probe + 2 real / 2 fake fast CPU check)
    gpt = GPTTraceVideoDetector(settings)
    print("\n[EVAL] nakas/gpttrace-video-v8 self-probe + 4 videos (4 frames on CPU)...")
    if gpt.is_available():
        try:
            probe = gpt.run_self_probe()
            print("  Self-probe:", probe)
            yt, ys, times = [], [], []
            for label, p in [(0, reals[0]), (0, reals[1]), (1, fakes[0]), (1, fakes[1])]:
                t0 = time.perf_counter()
                res = gpt.predict(p, max_frames=4)
                times.append(time.perf_counter() - t0)
                if res.ai_probability is not None:
                    yt.append(label)
                    ys.append(res.ai_probability)
            out["gpttrace_video_v8"] = {
                "self_probe": probe,
                **compute_binary_metrics(yt, ys, threshold=0.50),
                "frames_per_clip": 4,
                "avg_latency_sec": round(sum(times) / len(times), 3) if times else None,
            }
        except Exception as exc:
            out["gpttrace_video_v8"] = {"status": "ERROR", "error": str(exc)}
        print("  ->", out["gpttrace_video_v8"])
        mgr.unload_all(heavy_only=True)
    else:
        out["gpttrace_video_v8"] = {"status": "BLOCKED", "reason": "ONNX weights missing"}
    return out


def eval_audio_model(settings, n_per_class: int = 12) -> Dict:
    rng = random.Random(42)
    real_en = rng.sample(sorted((settings.datasets_dir / "audio" / "real" / "en").glob("*.wav")), n_per_class)
    fake_en_all = sorted((settings.datasets_dir / "audio" / "fake" / "en").rglob("*.wav"))
    fake_en = rng.sample(fake_en_all, n_per_class)
    pairs = [(0, p) for p in real_en] + [(1, p) for p in fake_en]
    agent = AudioDetectionAgent(settings)
    print(f"\n[EVAL] FTIMSDeepFake/deepfake-audio-detector ({len(pairs)} diverse EN clips)...")
    yt, ys, times = [], [], []
    for label, p in pairs:
        t0 = time.perf_counter()
        res = agent.analyze_audio(p)
        times.append(time.perf_counter() - t0)
        if res.score is not None:
            yt.append(label)
            ys.append(res.score)
    metrics = {
        **compute_binary_metrics(yt, ys, threshold=0.50),
        "avg_latency_sec": round(sum(times) / len(times), 3) if times else None,
        "note": "Sampled across diverse MLAAD-tiny EN generators (many newer than ASVspoof 2019 LA).",
    }
    print("  ->", metrics)
    get_model_manager(settings).unload_all(heavy_only=True)
    return {"ftims_deepfake_audio_en": metrics}


def eval_metadata_and_source(settings) -> Dict:
    print("\n[EVAL] Metadata C2PA Public Test Files & Source Finder COVERAGE...")
    meta_agent = MetadataAnalysisAgent(settings)
    c2pa_dir = settings.datasets_dir / "metadata" / "public-testfiles-main"
    c2pa_valid_samples = sorted(c2pa_dir.rglob("*CA.jpg"))[:2]
    c2pa_results = []
    for f in c2pa_valid_samples:
        r = meta_agent.analyze_file(f)
        c2pa_results.append({"file": f.name, "c2pa_status": (r.details or {}).get("c2pa_status"), "finding": r.finding_status.value})
    # Also test a plain JPG with no C2PA
    plain_jpg = sorted((settings.datasets_dir / "image" / "real").glob("*.jpg"))[0]
    r_plain = meta_agent.analyze_file(plain_jpg)
    c2pa_results.append({"file": plain_jpg.name, "c2pa_status": (r_plain.details or {}).get("c2pa_status"), "finding": r_plain.finding_status.value})
    print("  C2PA:", c2pa_results)

    src_agent = SourceFinderAgent(settings)
    cov_orig = settings.datasets_dir / "source_images" / "Coverage" / "image" / "1.tif"
    cov_tamp = settings.datasets_dir / "source_images" / "Coverage" / "image" / "1t.tif"
    src_match = src_agent.find_sources(cov_tamp, MediaModality.IMAGE) if cov_tamp.is_file() else None
    src_miss = src_agent.find_sources(plain_jpg, MediaModality.IMAGE)
    src_out = {
        "tampered_query_match": {
            "query": cov_tamp.name,
            "predicted_class": src_match.predicted_class if src_match else None,
            "top_phash_matches": len((src_match.details or {}).get("matches", [])) if src_match else 0,
            "top_clip_matches": len((src_match.details or {}).get("clip_matches", [])) if src_match else 0,
            "top_match": ((src_match.details or {}).get("matches") or [{}])[0].get("filename") if src_match else None,
        },
        "unrelated_query": {
            "query": plain_jpg.name,
            "predicted_class": src_miss.predicted_class,
            "top_phash_matches": len((src_miss.details or {}).get("matches", [])),
        },
    }
    print("  Source Finder:", src_out)
    get_model_manager(settings).unload_all(heavy_only=True)
    return {"metadata_c2pa": c2pa_results, "source_finder": src_out}


def main() -> int:
    settings = get_settings()
    all_results = {}
    all_results.update(eval_image_models(settings, n_per_class=12))
    all_results.update(eval_video_models(settings, n_per_class=4))
    all_results.update(eval_audio_model(settings, n_per_class=12))
    all_results.update(eval_metadata_and_source(settings))
    ModelCalibrationAgent(settings).save_evaluation(all_results)
    print("\n[SAVED] backend/reports/model_evaluation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
