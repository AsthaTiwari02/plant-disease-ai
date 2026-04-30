"""Evaluate trained model: confusion matrix, classification report, training curves."""
from __future__ import annotations
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from . import config as C
from .data import make_generators


def _load_model() -> tf.keras.Model:
    p = C.MODELS_DIR / "best_model.keras"
    if not p.exists():
        p = C.MODELS_DIR / "final_model.keras"
    return tf.keras.models.load_model(p)


def evaluate() -> dict:
    _, val_gen = make_generators(batch_size=C.BATCH_SIZE)
    model = _load_model()

    # Predictions
    val_gen.reset()
    probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(probs, axis=1)
    y_true = val_gen.classes
    idx_to_class = {v: k for k, v in val_gen.class_indices.items()}
    class_names = [idx_to_class[i] for i in range(len(idx_to_class))]

    # Scores
    train_gen, _ = make_generators(batch_size=C.BATCH_SIZE)
    train_loss, train_acc = model.evaluate(train_gen, verbose=0)
    val_loss, val_acc     = model.evaluate(val_gen, verbose=0)

    # Classification report
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4, output_dict=True)
    report_text = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    (C.REPORTS_DIR / "classification_report.txt").write_text(report_text)
    (C.REPORTS_DIR / "classification_report.json").write_text(json.dumps(report, indent=2))

    # Confusion matrix heatmap
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, C.REPORTS_DIR / "confusion_matrix.png")

    # Training curves
    hist_path = C.REPORTS_DIR / "history.json"
    if hist_path.exists():
        plot_training_curves(json.loads(hist_path.read_text()), C.REPORTS_DIR)

    summary = {
        "train_accuracy": float(train_acc),
        "val_accuracy":   float(val_acc),
        "train_loss":     float(train_loss),
        "val_loss":       float(val_loss),
        "num_classes":    len(class_names),
        "classes":        class_names,
    }
    (C.REPORTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], out: Path) -> None:
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.6), max(6, n * 0.5)))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=class_names, yticklabels=class_names,
        cbar=True, square=False, ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix — Plant Leaf Disease Detection")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"[eval] Saved {out}")


def plot_training_curves(history: dict, out_dir: Path) -> None:
    epochs = range(1, len(history["accuracy"]) + 1)
    # Accuracy
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["accuracy"], label="Train accuracy", linewidth=2)
    ax.plot(epochs, history["val_accuracy"], label="Validation accuracy", linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy vs Epoch"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / "accuracy_curve.png", dpi=160); plt.close(fig)
    # Loss
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, history["loss"], label="Train loss", linewidth=2)
    ax.plot(epochs, history["val_loss"], label="Validation loss", linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title("Loss vs Epoch"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_dir / "loss_curve.png", dpi=160); plt.close(fig)
    print(f"[eval] Saved training curves to {out_dir}")


if __name__ == "__main__":
    evaluate()
