"""MobileNetV2 transfer-learning model for plant disease classification."""
from __future__ import annotations
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2

from . import config as C


def build_model(num_classes: int, fine_tune: bool = False) -> tf.keras.Model:
    """Build the disease classifier.

    Architecture:
      Input(224x224x3) -> MobileNetV2(include_top=False, ImageNet)
      -> GlobalAveragePooling2D -> Dense(128, ReLU) -> Dropout(0.3)
      -> Dense(num_classes, Softmax)
    """
    base = MobileNetV2(
        input_shape=C.IMG_SHAPE,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = fine_tune  # phase 1 frozen, phase 2 unfrozen (top layers)

    inputs = layers.Input(shape=C.IMG_SHAPE, name="image")
    x = base(inputs, training=fine_tune)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return models.Model(inputs, outputs, name="plant_disease_mobilenetv2")


def unfreeze_top(model: tf.keras.Model, n_layers: int = 30) -> None:
    """Unfreeze the top `n_layers` of the MobileNetV2 base for fine-tuning."""
    base = model.get_layer("mobilenetv2_1.00_160")
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
