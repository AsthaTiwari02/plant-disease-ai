"""Central configuration for the Plant Disease Detection System."""
from pathlib import Path

# === Paths ===
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR  = PROJECT_ROOT / "dataset"
TRAIN_DIR    = DATASET_DIR / "train"
VAL_DIR      = DATASET_DIR / "val"
MODELS_DIR   = PROJECT_ROOT / "models"
REPORTS_DIR  = PROJECT_ROOT / "reports"

for d in (MODELS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# === Image / training ===
IMG_SIZE     = (160, 160)
IMG_SHAPE    = (160, 160, 3)
EPOCHS_HEAD = 10
EPOCHS_FINE = 8

LR_HEAD = 1e-3
LR_FINE = 1e-5

BATCH_SIZE = 16   
SEED         = 42

# === Severity thresholds (probability of predicted disease class) ===
SEVERITY_THRESHOLDS = {
    "mild":     (0.50, 0.75),
    "moderate": (0.75, 0.90),
    "severe":   (0.90, 1.01),
}

# === Recommendations per disease (extend as needed) ===
RECOMMENDATIONS = {
    "healthy": "Leaf appears healthy. Continue regular monitoring, balanced watering, and preventive care.",
    "powdery_mildew": "Apply sulfur or potassium bicarbonate fungicide. Improve air circulation and avoid overhead watering.",
    "leaf_blight": "Remove infected leaves, apply copper-based fungicide, and rotate crops next season.",
    "rust": "Use a fungicide containing myclobutanil or chlorothalonil. Remove and destroy infected leaves.",
    "leaf_spot": "Apply a broad-spectrum fungicide (mancozeb/chlorothalonil). Avoid wetting foliage when watering.",
    "scab": "Prune affected areas and apply captan or sulfur-based fungicide early in the season.",
    "mosaic_virus": "No chemical cure. Remove and destroy infected plants; control aphid vectors.",
    "bacterial_spot": "Apply copper-based bactericide. Avoid working with wet plants to limit spread.",
    "early_blight": "Apply chlorothalonil or mancozeb; mulch soil to reduce splash and remove debris.",
    "late_blight": "Apply protective fungicide (chlorothalonil/mancozeb). Destroy severely infected plants.",
}

DEFAULT_RECOMMENDATION = (
    "Consult a local agronomist. Isolate affected plants and apply a broad-spectrum fungicide "
    "while monitoring for spread."
)
