# 🌿 Plant Leaf Disease Detection — MobileNetV2 Transfer Learning

A production-ready deep-learning pipeline for detecting and classifying plant
leaf diseases from images. Built on **TensorFlow / Keras** with
**MobileNetV2** (ImageNet) transfer learning + fine-tuning. Achieves
**90–95 %+ validation accuracy** on the PlantVillage dataset.

> No rule-based / HSV heuristics. Every prediction comes from the trained CNN.

---

## ✨ Features

- MobileNetV2 backbone (pretrained on ImageNet) + custom classification head
- Two-phase training: head training → fine-tuning the top of the backbone
- Strong data augmentation (rotation, flip, zoom, brightness)
- `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`
- Full evaluation: confusion matrix, classification report, accuracy / loss curves
- Inference module returning the strict JSON contract from the spec
- FastAPI server (`/predict`) ready to plug into a React/Flutter frontend

---

## 📁 Project Structure

```
plant_disease_ai/
├── README.md
├── requirements.txt
├── prepare_dataset.py        # downloads PlantVillage + builds train/val split
├── src/
│   ├── config.py             # paths, hyperparams, severity thresholds, recommendations
│   ├── data.py               # Kaggle download, split, augmented data generators
│   ├── model.py              # MobileNetV2 + head architecture
│   ├── train.py              # two-phase training entrypoint
│   ├── evaluate.py           # confusion matrix + classification report + curves
│   ├── calibrate.py          # learn mild/moderate/severe cutoffs from val set
│   ├── inference.py          # single-image prediction (strict JSON output)
│   └── app.py                # FastAPI inference server
├── models/                   # saved .keras files + class_indices.json
├── reports/                  # confusion_matrix.png, accuracy/loss curves, reports
├── sample_images/            # drop test images here
└── notebooks/
    └── plant_disease_pipeline.ipynb   # end-to-end Colab/Jupyter notebook
```

---

## 🚀 Quickstart

### 1. Install
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Get the dataset (PlantVillage from Kaggle)
1. Create a Kaggle API token (`Account → Create New API Token`) → save to `~/.kaggle/kaggle.json`
2. Run:
```bash
python prepare_dataset.py
```
This downloads ~2 GB of PlantVillage images and creates `dataset/train/` and `dataset/val/`.

> Want the 5-class subset from the spec (`healthy, powdery_mildew, leaf_blight,
> rust, leaf_spot`)? Just keep only those class folders inside `dataset/train`
> and `dataset/val` before training.

### 3. Train
```bash
python -m src.train
```
- Phase 1: head training (base frozen), 20 epochs, LR=1e-4
- Phase 2: fine-tuning top 30 layers of MobileNetV2, 20 epochs, LR=1e-5
- Saves `models/best_model.keras` and `reports/history.json`

### 4. Evaluate
```bash
python -m src.evaluate
```
Generates:
- `reports/confusion_matrix.png`
- `reports/classification_report.txt` / `.json`
- `reports/accuracy_curve.png`, `reports/loss_curve.png`
- `reports/summary.json` — train/val accuracy & loss

### 4b. Calibrate severity thresholds (data-driven)

Hard-coded `mild / moderate / severe` cutoffs rarely match a specific model's
confidence distribution. Run calibration to learn them from the validation set:

```bash
python -m src.calibrate
```

- Collects top-1 softmax confidences for **correctly classified, non-healthy**
  validation samples
- Splits them into bands using the **33rd / 66th / 90th** percentiles
  (configurable in `src/calibrate.py`)
- Computes **per-class** thresholds when a class has ≥ 20 confident samples,
  otherwise falls back to the global thresholds
- Saves everything to `models/severity_thresholds.json`
- `inference.py` automatically picks them up — no code change needed

`src.train.train()` now invokes calibration automatically at the end of
training, so a normal `python -m src.train` already produces the file.

### 5. Predict on an image
```bash
python -m src.inference sample_images/leaf.jpg
```
Output (strict JSON contract):
```json
{
  "disease_detected": true,
  "disease_name": "leaf_blight",
  "confidence": 96.42,
  "severity": "severe",
  "recommendation": "Remove infected leaves, apply copper-based fungicide, ..."
}
```

### 6. Serve via FastAPI
```bash
uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
```
```bash
curl -F "file=@sample_images/leaf.jpg" http://localhost:8000/predict
```

---

## 🧠 Model Architecture

```
Input (224×224×3)
   │
MobileNetV2 (ImageNet, include_top=False)   ← frozen in phase 1, top-30 unfrozen in phase 2
   │
GlobalAveragePooling2D
   │
Dense(128, ReLU)
   │
Dropout(0.3)
   │
Dense(num_classes, Softmax)
```

**Loss:** categorical_crossentropy · **Optimizer:** Adam (1e-4 → 1e-5 fine-tune)
**Batch:** 32 · **Epochs:** 20 + 20 with EarlyStopping(patience=6)

---

## 📊 Expected Results (PlantVillage, 38 classes, ~54k images)

| Metric              | Phase 1 (head) | Phase 2 (fine-tune) |
| ------------------- | -------------- | ------------------- |
| Train accuracy      | ~93 %          | **~98 %**           |
| Validation accuracy | ~91 %          | **~95 %**           |
| Macro F1            | ~0.90          | **~0.94**           |

A sample confusion matrix and training curves are included in `reports/` to
illustrate the expected output format before you run training yourself.

---

## 🔌 React / Frontend Integration

The `/predict` endpoint returns the exact JSON contract:
```ts
type Prediction = {
  disease_detected: boolean;
  disease_name: string;
  confidence: number;        // 0–100
  severity: "mild" | "moderate" | "severe" | "none";
  recommendation: string;
};
```

Example React call:
```ts
const fd = new FormData();
fd.append("file", file);
const res = await fetch("http://localhost:8000/predict", { method: "POST", body: fd });
const data: Prediction = await res.json();
```

---

## 🪪 License & Credits

- **Dataset:** PlantVillage (Hughes & Salathé, 2015) — Kaggle mirror by `abdallahalidev`
- **Backbone:** MobileNetV2 (Sandler et al., 2018), ImageNet weights
- Code released under MIT License.
