"""Convenience entrypoint: download PlantVillage and create train/val split."""
from src.data import download_plantvillage, build_train_val_split

if __name__ == "__main__":
    raw = download_plantvillage()
    build_train_val_split(raw)
