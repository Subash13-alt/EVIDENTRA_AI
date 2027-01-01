"""Agent 9 – Model Validation and Calibration Agent.

Computes real classification metrics (accuracy, precision, recall, F1, confusion matrix,
FPR, FNR, optimal F1 threshold) over labelled validation samples.
NEVER invents metrics and NEVER calls a raw score calibrated without validation evidence.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from app.config import Settings, get_settings


def compute_binary_metrics(y_true: List[int], y_scores: List[float], threshold: float = 0.50) -> Dict[str, Any]:
    """Compute honest binary classification metrics (1 = Fake/AI, 0 = Real)."""
    if not y_true or len(y_true) != len(y_scores):
        return {"error": "Empty or mismatched label/score arrays", "n": 0}
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_scores, dtype=float)
    yp = (ys >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Sweep thresholds to inspect optimal F1 (reported separately as suggestion)
    best_t, best_f1 = threshold, float(f1_score(yt, yp, zero_division=0))
    for t in np.linspace(0.10, 0.90, 17):
        f = float(f1_score(yt, (ys >= t).astype(int), zero_division=0))
        if f > best_f1:
            best_f1 = f
            best_t = float(t)

    return {
        "n": int(len(yt)),
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1_score": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "suggested_f1_threshold": round(best_t, 3),
        "suggested_f1_score": round(best_f1, 4),
        "mean_score_real": round(float(ys[yt == 0].mean()), 4) if np.any(yt == 0) else None,
        "mean_score_fake": round(float(ys[yt == 1].mean()), 4) if np.any(yt == 1) else None,
    }


class ModelCalibrationAgent:
    """Agent 9: Validation & threshold-calibration harness for all specialist detectors."""

    agent_id = "model_calibration"
    agent_name = "Model Validation & Calibration Agent"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def load_latest_evaluation(self) -> Dict[str, Any]:
        eval_file = self.settings.reports_dir / "model_evaluation.json"
        if eval_file.is_file():
            try:
                return json.loads(eval_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"status": "NOT_RUN", "models": {}}

    def save_evaluation(self, results: Dict[str, Any]) -> None:
        payload = {
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "results": results,
        }
        out = self.settings.reports_dir / "model_evaluation.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
