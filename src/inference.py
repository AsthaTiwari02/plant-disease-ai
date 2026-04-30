from __future__ import annotations
import json
import io
import os
from pathlib import Path
from typing import Union

import numpy as np
import tensorflow as tf
from PIL import Image
import requests

from dotenv import load_dotenv

from . import config as C
from .calibrate import severity_for as _calibrated_severity


# ================= LOAD ENV =================
load_dotenv()

# ================= HUGGINGFACE CONFIG =================
HF_API_URL = "https://api-inference.huggingface.co/models/ai4bharat/plant-disease-classifier"

HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("❌ HF_TOKEN not found in environment variables")

HF_HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}"
}


# ================= MODEL CACHE =================
_MODEL = None
_IDX_TO_CLASS = None


def _load():
    global _MODEL, _IDX_TO_CLASS

    if _MODEL is None:
        path = C.MODELS_DIR / "final_model.keras"

        if not path.exists():
            path = C.MODELS_DIR / "best_model_phase2.keras"

        if not path.exists():
            path = C.MODELS_DIR / "best_model_phase1.keras"

        if not path.exists():
            raise FileNotFoundError("❌ No trained model found")

        print(f"[INFO] Loading model → {path}")
        _MODEL = tf.keras.models.load_model(path)

        mapping = json.loads((C.MODELS_DIR / "class_indices.json").read_text())
        _IDX_TO_CLASS = {int(k): v for k, v in mapping.items()}

    return _MODEL, _IDX_TO_CLASS


# ================= PREPROCESS =================
def _preprocess(img):
    if isinstance(img, (str, Path)):
        img = Image.open(img).convert("RGB")
    elif isinstance(img, np.ndarray):
        img = Image.fromarray(img).convert("RGB")
    elif isinstance(img, Image.Image):
        img = img.convert("RGB")

    img = img.resize(C.IMG_SIZE)

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) * 2.0

    return np.expand_dims(arr, axis=0)


# ================= HF API CALL =================
def call_hf_api(image: Image.Image):

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")

    try:
        response = requests.post(
            HF_API_URL,
            headers=HF_HEADERS,
            data=buffer.getvalue(),
            timeout=10
        )

        if response.status_code != 200:
            print("[HF ERROR]", response.text)
            return None

        return response.json()

    except Exception as e:
        print("[HF ERROR]", str(e))
        return None


# ================= CLEAN =================
def _clean(name: str) -> str:
    return name.split("___")[-1].lower().replace(" ", "_")


# ================= PREDICT =================
def predict(image):

    model, idx_to_class = _load()

    pil_img = Image.open(image).convert("RGB") if isinstance(image, str) else image
    if not isinstance(pil_img, Image.Image):
        pil_img = Image.fromarray(pil_img)

    x = _preprocess(pil_img)

    probs = model.predict(x, verbose=0)[0]

    top_idx = int(np.argmax(probs))
    top_prob = float(probs[top_idx])

    raw_name = idx_to_class[top_idx]
    disease = _clean(raw_name)

    confidence = top_prob * 100

    # ================= MODEL FIRST =================
    if confidence >= 75:
        return {
            "source": "model",
            "disease_name": disease,
            "confidence": round(confidence, 2),
            "severity": _calibrated_severity(top_prob, raw_name),
            "recommendation": "Offline model result (fast)"
        }

    # ================= API FALLBACK =================
    print("[INFO] Low confidence → calling HF API")

    api_result = call_hf_api(pil_img)

    if api_result:
        try:
            top = api_result[0] if isinstance(api_result, list) else api_result

            return {
                "source": "huggingface_api",
                "disease_name": top.get("label", disease),
                "confidence": round(float(top.get("score", 0)) * 100, 2),
                "severity": "api_based",
                "recommendation": "API fallback result"
            }
        except:
            pass

    # ================= FINAL FALLBACK =================
    return {
        "source": "model_only",
        "disease_name": disease,
        "confidence": round(confidence, 2),
        "severity": "unknown",
        "recommendation": "Fallback to local model"
    }


# ================= TEST =================
if __name__ == "__main__":
    import sys
    print(json.dumps(predict(sys.argv[1]), indent=2))