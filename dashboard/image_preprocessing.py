"""Flower image preprocessing and MobileNetV2 inference matching 3_preprocessing.ipynb."""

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
    """Extract MobileNetV2 pooled features from a single (128, 128, 3) float32 image."""
    import torch
    import torch.nn.functional as F

    if arr.shape != (IMG_SIZE[1], IMG_SIZE[0], 3):
        raise ValueError(f"Expected image array shape (128, 128, 3), got {arr.shape}.")

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1).to(device)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1).to(device)

    with torch.inference_mode():
        batch = torch.from_numpy(arr[None]).permute(0, 3, 1, 2).to(device)
        batch = F.interpolate(batch, size=(224, 224), mode="bilinear", align_corners=False)
        batch = (batch - mean) / std
        features = model.features(batch)
        features = F.adaptive_avg_pool2d(features, (1, 1))
        raw_feats = torch.flatten(features, 1).cpu().numpy().astype(np.float32)

    return raw_feats


def run_image_models(raw_feats: np.ndarray, artifacts: dict[str, Any]) -> dict[str, Any]:
    """Scale CNN features once, then run Logistic Regression, KNN, and KMeans on scaled features."""
    cnn_scaler = artifacts["cnn_scaler"]
    logreg = artifacts["logreg"]
    knn = artifacts["knn"]
    kmeans_bundle = artifacts["kmeans"]
    kmeans_model = kmeans_bundle["model"]
    kmeans_mapping = kmeans_bundle["mapping"]
    classes: list[str] = list(artifacts["classes"])

    scaled = cnn_scaler.transform(raw_feats)

    lr_idx = int(logreg.predict(scaled)[0])
    lr_probas = np.asarray(logreg.predict_proba(scaled)[0], dtype=float)

    knn_idx = int(knn.predict(scaled)[0])
    knn_probas = np.asarray(knn.predict_proba(scaled)[0], dtype=float)

    cluster_idx = int(kmeans_model.predict(scaled)[0])
    km_class_idx = int(kmeans_mapping[cluster_idx])
    km_distances = np.asarray(kmeans_model.transform(scaled)[0], dtype=float)

    min_class_distances: list[float] = []
    nearest_class_clusters: list[int] = []
    for cls_i in range(len(classes)):
        cls_clusters = [int(c) for c, mapped_cls in kmeans_mapping.items() if int(mapped_cls) == cls_i]
        best_c = min(cls_clusters, key=lambda c: km_distances[c])
        min_class_distances.append(float(km_distances[best_c]))
        nearest_class_clusters.append(best_c)

    return {
        "classes": classes,
        "logreg": {
            "label": classes[lr_idx],
            "class_idx": lr_idx,
            "probas": lr_probas,
        },
        "knn": {
            "label": classes[knn_idx],
            "class_idx": knn_idx,
            "probas": knn_probas,
            "k": int(knn.n_neighbors),
        },
        "kmeans": {
            "label": classes[km_class_idx],
            "class_idx": km_class_idx,
            "cluster_idx": cluster_idx,
            "min_class_distances": min_class_distances,
            "nearest_class_clusters": nearest_class_clusters,
            "n_clusters": int(kmeans_model.n_clusters),
        },
    }
