"""Resume training + Phase 2 fine-tuning (optimized)"""

from __future__ import annotations
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

from . import config as C
from .data import make_generators
from .model import build_model, unfreeze_top
from .calibrate import calibrate as calibrate_thresholds


def get_callbacks(phase: str):
    return [
        EarlyStopping(
            monitor="val_loss",
            patience=3,   # 👈 fast stop (no overheating)
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(C.MODELS_DIR / f"best_model_{phase}.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),
    ]


def train():

    train_gen, val_gen = make_generators(C.BATCH_SIZE)

    # ===============================
    # LOAD CLASS MAP
    # ===============================
    class_indices = train_gen.class_indices
    idx_to_class = {v: k for k, v in class_indices.items()}
    (C.MODELS_DIR / "class_indices.json").write_text(json.dumps(idx_to_class, indent=2))

    # ===============================
    # CHECK IF PHASE 1 MODEL EXISTS
    # ===============================
    phase1_path = C.MODELS_DIR / "best_model_phase1.keras"

    if phase1_path.exists():
        print("\n⚡ Loading Phase 1 model → starting Phase 2 directly")

        model = tf.keras.models.load_model(phase1_path)

    else:
        print("\n🔥 Phase 1: Training head")

        model = build_model(num_classes=train_gen.num_classes, fine_tune=False)

        model.compile(
            optimizer=Adam(learning_rate=C.LR_HEAD),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=8,   # 👈 enough for phase 1
            callbacks=get_callbacks("phase1"),
            verbose=2
        )

        model.save(phase1_path)
        print("✅ Phase 1 saved")


    # ===============================
    # PHASE 2 (FINE TUNE)
    # ===============================
    print("\n🔥 Phase 2: Fine tuning")

    unfreeze_top(model, n_layers=30)

    model.compile(
        optimizer=Adam(learning_rate=1e-5),   # 👈 LOW LR IMPORTANT
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=6,   # 👈 NOT 15 (overkill ❌)
        callbacks=get_callbacks("phase2"),
        verbose=2
    )

    # ===============================
    # SAVE FINAL MODEL
    # ===============================
    final_path = C.MODELS_DIR / "final_model.keras"
    model.save(final_path)

    print(f"\n✅ FINAL MODEL SAVED → {final_path}")

    # ===============================
    # CALIBRATION
    # ===============================
    try:
        calibrate_thresholds()
    except Exception as e:
        print(f"⚠ Calibration skipped: {e}")


if __name__ == "__main__":
    train()