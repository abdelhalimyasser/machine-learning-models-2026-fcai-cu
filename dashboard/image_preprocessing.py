"""Flower image preprocessing and MobileNetV2 feature extraction matching 3_preprocessing.ipynb."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

IMG_SIZE = (128, 128)
PAD_COLOR = (127, 127, 127)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_and_pad(file: Any) -> Image.Image:
    """Read an image, convert to RGB, aspect-ratio resize to <=128x128, and center on gray canvas."""
    with Image.open(file) as image:
        img = image.convert("RGB")
        img.thumbnail(IMG_SIZE, Image.Resampling.BILINEAR)

        canvas = Image.new("RGB", IMG_SIZE, PAD_COLOR)
        x_offset = (IMG_SIZE[0] - img.width) // 2
        y_offset = (IMG_SIZE[1] - img.height) // 2
        canvas.paste(img, (x_offset, y_offset))

    return canvas


def to_array(img: Image.Image) -> np.ndarray:
    """Convert a 128x128 RGB PIL image to a float32 array scaled to [0, 1]."""
    arr = np.array(img, dtype=np.float32) / 255.0
    if arr.shape != (IMG_SIZE[1], IMG_SIZE[0], 3):
        raise ValueError(f"Expected image array shape (128, 128, 3), got {arr.shape}.")
    return arr


def extract_cnn_features(arr: np.ndarray, model: Any, device: Any) -> np.ndarray:
    """Extract 1280-dim MobileNetV2 pooled features from a single (128, 128, 3) float32 image."""
    import torch
    import torch.nn.functional as F

    if arr.shape != (IMG_SIZE[1], IMG_SIZE[0], 3):
        raise ValueError(f"Expected image array shape (128, 128, 3), got {arr.shape}.")

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1).to(device)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1).to(device)

    with torch.inference_mode():
        batch = torch.from_numpy(arr[None]).permute(0, 3, 1, 2).to(device)
        batch = F.interpolate(
            batch,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        batch = (batch - mean) / std
        features = model.features(batch)
        features = F.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)
        raw_feats = features.cpu().numpy().astype(np.float32)

    if raw_feats.shape != (1, 1280):
        raise ValueError(f"Expected MobileNetV2 feature shape (1, 1280), got {raw_feats.shape}.")
    return raw_feats


def _align_probabilities(model: Any, X: np.ndarray, classes: list[str]) -> np.ndarray | None:
    """Return class probabilities aligned to ``classes`` order if supported by ``model``."""
    if not hasattr(model, "predict_proba"):
        return None
    raw_proba = np.asarray(model.predict_proba(X)[0], dtype=np.float64)
    model_classes = getattr(model, "classes_", np.arange(len(classes)))
    aligned = np.zeros(len(classes), dtype=np.float64)
    for prob, cls_idx in zip(raw_proba, model_classes):
        aligned[int(cls_idx)] = float(prob)
    return aligned


def run_image_models(raw_feats: np.ndarray, artifacts: dict[str, Any]) -> dict[str, Any]:
    """Scale shared CNN features once, then score Logistic Regression (1280) and KNN (PCA 128)."""
    if raw_feats.shape != (1, 1280):
        raise ValueError(f"Expected raw CNN feature shape (1, 1280), got {raw_feats.shape}.")

    cnn_scaler = artifacts["cnn_scaler"]
    pca_128 = artifacts["pca_128"]
    logreg = artifacts["logreg"]
    knn = artifacts["knn"]
    classes: list[str] = list(artifacts["classes"])

    scaled = cnn_scaler.transform(raw_feats)
    if scaled.shape != (1, 1280):
        raise ValueError(f"Expected scaled CNN feature shape (1, 1280), got {scaled.shape}.")

    pca_feats = pca_128.transform(scaled)
    if pca_feats.shape != (1, 128):
        raise ValueError(f"Expected PCA feature shape (1, 128), got {pca_feats.shape}.")

    lr_idx = int(logreg.predict(scaled)[0])
    knn_idx = int(knn.predict(pca_feats)[0])

    return {
        "classes": classes,
        "logreg": {
            "label": classes[lr_idx],
            "class_idx": lr_idx,
            "probabilities": _align_probabilities(logreg, scaled, classes),
        },
        "knn": {
            "label": classes[knn_idx],
            "class_idx": knn_idx,
            "probabilities": _align_probabilities(knn, pca_feats, classes),
        },
        "shapes": {
            "raw": tuple(raw_feats.shape),
            "scaled": tuple(scaled.shape),
            "pca_128": tuple(pca_feats.shape),
        },
    }
