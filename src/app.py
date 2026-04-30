from __future__ import annotations
import io
import numpy as np

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .inference import predict

app = FastAPI(title="Plant Disease Detection API", version="1.0.0")

# -----------------------------
# CORS
# -----------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED = {"image/jpeg", "image/jpg", "image/png", "image/jfif", "image/webp", "image/bmp"}


# -----------------------------
# LEAF DETECTION (SAFE VERSION)
# -----------------------------
def is_leaf_like(img: Image.Image) -> bool:
    """
    Soft heuristic:
    - checks green presence but NOT strict RGB dominance
    """
    img_small = img.resize((64, 64)).convert("RGB")
    arr = np.array(img_small)

    green = np.mean(arr[:, :, 1])
    red = np.mean(arr[:, :, 0])
    blue = np.mean(arr[:, :, 2])

    # soft condition (important fix)
    return green > 30


# -----------------------------
# HEALTH CHECK
# -----------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "Plant Disease API running"
    }


# -----------------------------
# PREDICT ENDPOINT
# -----------------------------
@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    try:

        # file validation
        if file.content_type not in ALLOWED:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file type"
            )

        # read image
        data = await file.read()
        img = Image.open(io.BytesIO(data)).convert("RGB")

        # -----------------------------
        # STEP 1: leaf validation
        # -----------------------------
        if not is_leaf_like(img):
            return {
                "disease_detected": False,
                "disease_name": "invalid_image",
                "confidence": 0.0,
                "severity": "unknown",
                "recommendation": "Please upload a clear plant leaf image."
            }

        # -----------------------------
        # STEP 2: model prediction
        # -----------------------------
        result = predict(img)

        confidence = float(result.get("confidence", 0))
        disease_name = result.get("disease_name")

        # -----------------------------
        # STEP 3: confidence safety check
        # -----------------------------
        if confidence < 40:
            return {
                "disease_detected": False,
                "disease_name": "unknown_or_low_confidence",
                "confidence": round(confidence, 2),
                "severity": "unknown",
                "recommendation": "Model unsure. Please upload clearer image."
            }

        # -----------------------------
        # STEP 4: final response
        # -----------------------------
        return {
            "disease_detected": disease_name != "healthy",
            "disease_name": disease_name,
            "confidence": round(confidence, 2),
            "severity": result.get("severity", "unknown"),
            "recommendation": result.get(
                "recommendation",
                "No recommendation available"
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(e)}"
        )