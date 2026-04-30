"""Dataset utilities: PlantVillage download + train/val split + generators"""

from __future__ import annotations
import os, shutil, random
from pathlib import Path
from typing import Tuple

from tensorflow.keras.preprocessing.image import ImageDataGenerator

from . import config as C


# ===============================
# DOWNLOAD DATASET
# ===============================
def download_plantvillage(target: Path = C.DATASET_DIR) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    raw = target / "raw"

    if raw.exists() and any(raw.iterdir()):
        print(f"[data] Dataset already exists at {raw}")
        return raw

    try:
        import kaggle  # noqa
    except Exception as e:
        raise RuntimeError("Install kaggle: pip install kaggle + kaggle.json setup") from e

    print("[data] Downloading PlantVillage...")

    os.system(
        f'kaggle datasets download -d abdallahalidev/plantvillage-dataset '
        f'-p "{raw}" --unzip'
    )

    return raw


# ===============================
# FIND CLASS ROOT
# ===============================
def _find_class_root(raw_dir: Path) -> Path:
    possible_paths = [
        raw_dir / "plantvillage dataset" / "color",
        raw_dir / "plantvillage_dataset" / "color",
        raw_dir / "color",
    ]

    for p in possible_paths:
        if p.exists() and any(child.is_dir() for child in p.iterdir()):
            return p

    # fallback deep search
    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    best_dir = None
    best_count = 0

    for p in raw_dir.rglob("*"):
        if p.is_dir():
            imgs = [
                f for f in p.rglob("*")
                if f.is_file() and f.suffix.lower() in VALID_EXTS
            ]

            if len(imgs) > best_count:
                best_count = len(imgs)
                best_dir = p

    if best_dir is None or best_count < 100:
        raise RuntimeError("❌ PlantVillage class folders not found")

    return best_dir


# ===============================
# TRAIN / VAL SPLIT
# ===============================
def build_train_val_split(
    raw_dir: Path,
    train_dir: Path = C.TRAIN_DIR,
    val_dir: Path = C.VAL_DIR,
    val_ratio: float = 0.2,
    seed: int = C.SEED,
) -> Tuple[Path, Path]:

    random.seed(seed)

    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_dir}")

    class_root = _find_class_root(raw_dir)

    print(f"[data] Using dataset root: {class_root}")

    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    total = 0

    for cls in [d for d in class_root.iterdir() if d.is_dir()]:

        images = [
            f for f in cls.rglob("*")
            if f.is_file() and f.suffix.lower() in VALID_EXTS
        ]

        if len(images) == 0:
            continue

        random.shuffle(images)

        split = int(len(images) * val_ratio)
        val_imgs = images[:split]
        train_imgs = images[split:]

        (train_dir / cls.name).mkdir(parents=True, exist_ok=True)
        (val_dir / cls.name).mkdir(parents=True, exist_ok=True)

        for img in train_imgs:
            shutil.copy2(img, train_dir / cls.name / img.name)

        for img in val_imgs:
            shutil.copy2(img, val_dir / cls.name / img.name)

        total += len(images)

    print(f"[data] TOTAL IMAGES: {total}")
    print("[data] Train/Val split completed ✔")

    return train_dir, val_dir


# ===============================
# DATA GENERATORS
# ===============================
def make_generators(batch_size: int = C.BATCH_SIZE):

    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=35,
        zoom_range=0.3,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        brightness_range=[0.7, 1.3],
        horizontal_flip=True,
        fill_mode="nearest"
    )

    val_aug = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_aug.flow_from_directory(
        C.TRAIN_DIR,
        target_size=C.IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=True
    )

    val_gen = val_aug.flow_from_directory(
        C.VAL_DIR,
        target_size=C.IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False
    )

    return train_gen, val_gen