"""Severity-threshold calibration.

Learns mild/moderate/severe probability cutoffs from the validation set so that
inference uses data-driven thresholds instead of the hard-coded defaults in
`config.SEVERITY_THRESHOLDS`.

Method
------
1. Run the trained model over the validation generator and collect the
   top-1 softmax probability of every CORRECTLY classified, non-healthy sample.
2. Use empirical quantiles of those confidences to define the cutoffs:
       mild      = [q_low,  q_mid)
       moderate  = [q_mid,  q_high)
       severe    = [q_high, 1.01)
   Defaults: q_low = 33rd percentile, q_mid = 66th percentile, q_high = 90th.
   This guarantees each band is well-populated on real model outputs.
3. Per-class thresholds are also computed (same quantiles) when a class has
   enough samples; otherwise the global thresholds are used.
4. Result is saved to `models/severity_thresholds.json` and consumed by
   `inference.py` automatically.

Run:
    python -m src.calibrate
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import tensorflow as tf

from . import config as C
from .data import make_generators


CALIBRATION_PATH = C.MODELS_DIR / "severity_thresholds.json"

# Quantile cut-points (in [0,1]) used to split confidences into mild/moderate/severe.
DEFAULT_QUANTILES = (0.33, 0.66, 0.90)
MIN_SAMPLES_PER_CLASS = 20  # below this, fall back to global thresholds


def _load_model() -> tf.keras.Model:
    p = C.MODELS_DIR / "best_model.keras"
    if not p.exists():
        p = C.MODELS_DIR / "final_model.keras"
    if not p.exists():
        raise FileNotFoundError("No trained model found. Train first with `python -m src.train`.")
    return tf.keras.models.load_model(p)


def _bands_from_quantiles(confidences: np.ndarray, quantiles=DEFAULT_QUANTILES) -> Dict[str, Tuple[float, float]]:
    """Compute mild/moderate/severe (low, high) bands from confidence samples."""
    q_low, q_mid, q_high = quantiles
    lo  = float(np.quantile(confidences, q_low))
    mid = float(np.quantile(confidences, q_mid))
    hi  = float(np.quantile(confidences, q_high))
    # Enforce strict ordering and a sane minimum floor of 0.50
    lo  = max(0.50, min(lo, 0.95))
    mid = max(lo + 1e-3, min(mid, 0.98))
    hi  = max(mid + 1e-3, min(hi, 0.999))
    return {
        "mild":     (round(lo, 4),  round(mid, 4)),
        "moderate": (round(mid, 4), round(hi,  4)),
        "severe":   (round(hi, 4),  1.01),
    }


def calibrate(quantiles: Tuple[float, float, float] = DEFAULT_QUANTILES) -> dict:
    """Compute and persist severity thresholds. Returns the saved dict."""
    model = _load_model()
    _, val_gen = make_generators(batch_size=C.BATCH_SIZE)
    val_gen.reset()

    probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = val_gen.classes
    top_conf = probs[np.arange(len(probs)), y_pred]

    idx_to_class = {v: k for k, v in val_gen.class_indices.items()}
    is_healthy = np.array([("healthy" in idx_to_class[i].lower()) for i in y_pred])
    correct = (y_pred == y_true)

    # Pool of confidences used for global thresholds: correct, non-healthy preds
    pool = top_conf[correct & ~is_healthy]
    if pool.size < 30:
        # Fallback: use all correct predictions if too few non-healthy samples
        pool = top_conf[correct]
    if pool.size < 10:
        raise RuntimeError("Not enough validation samples to calibrate thresholds.")

    global_bands = _bands_from_quantiles(pool, quantiles)

    # Per-class thresholds (only for classes with enough confident samples)
    per_class: Dict[str, Dict[str, List[float]]] = {}
    for cls_idx, cls_name in idx_to_class.items():
        if "healthy" in cls_name.lower():
            continue
        mask = correct & (y_pred == cls_idx)
        confs = top_conf[mask]
        if confs.size >= MIN_SAMPLES_PER_CLASS:
            per_class[cls_name] = {k: list(v) for k, v in _bands_from_quantiles(confs, quantiles).items()}

    payload = {
        "version": 1,
        "method": "validation_quantile",
        "quantiles": list(quantiles),
        "n_samples_global": int(pool.size),
        "global": {k: list(v) for k, v in global_bands.items()},
        "per_class": per_class,
    }
    CALIBRATION_PATH.write_text(json.dumps(payload, indent=2))
    print(f"[calibrate] Saved thresholds to {CALIBRATION_PATH}")
    print(json.dumps(payload, indent=2))
    return payload


def load_thresholds() -> dict | None:
    """Return saved calibration payload, or None if not yet calibrated."""
    if not CALIBRATION_PATH.exists():
        return None
    try:
        return json.loads(CALIBRATION_PATH.read_text())
    except Exception:
        return None


def severity_for(prob: float, class_name: str | None = None) -> str:
    """Map a probability + (optional) predicted class to mild/moderate/severe.

    Uses the calibrated thresholds when available, otherwise falls back to
    `config.SEVERITY_THRESHOLDS`. Per-class bands take precedence over global.
    """
    payload = load_thresholds()
    if payload:
        bands = None
        if class_name and class_name in payload.get("per_class", {}):
            bands = payload["per_class"][class_name]
        else:
            bands = payload.get("global")
        if bands:
            for label, (lo, hi) in bands.items():
                if lo <= prob < hi:
                    return label
            return "mild"

    # Fallback to defaults from config
    for label, (lo, hi) in C.SEVERITY_THRESHOLDS.items():
        if lo <= prob < hi:
            return label
    return "mild"


if __name__ == "__main__":
    calibrate()
