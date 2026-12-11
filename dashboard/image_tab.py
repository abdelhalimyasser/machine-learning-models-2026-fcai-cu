"""Flower Image Classification tab: real-time inference and algorithm representation graphs."""

from __future__ import annotations

import io

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from dashboard.image_preprocessing import (
    extract_cnn_features,
    load_and_pad,
    run_image_models,
    to_array,
)
from dashboard.model_loader import (
    ArtifactError,
    load_feature_extractor,
    load_image_artifacts,
)
from dashboard.plots import build_kmeans_figure, build_knn_figure, build_sigmoid_figure


def _format_flower(label: str) -> str:
    return label.replace("_", " ").title()


@st.cache_data(show_spinner=False, max_entries=16)
def _extract_cached_features(raw_bytes: bytes) -> np.ndarray:
    """Extract MobileNetV2 features once per unique uploaded image."""
    padded = load_and_pad(io.BytesIO(raw_bytes))
    arr = to_array(padded)
    model, device = load_feature_extractor()
    return extract_cnn_features(arr, model, device)


def render_image_tab() -> None:
    """Render the real-time Flower Image Classification tab."""
    st.subheader("Flower image classification")

    try:
        artifacts = load_image_artifacts()
    except ArtifactError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Unexpected error loading flower classification artifacts: {exc}")
        return

    classes_display = [_format_flower(c) for c in artifacts["classes"]]
    uploaded_file = st.file_uploader(
        "Upload a flower image",
        type=["jpg", "jpeg", "png"],
        key="img_uploader",
        help=f"Supported classes: {', '.join(artifacts['classes'])}.",
    )

    if uploaded_file is None:
        st.caption("Upload a flower image to classify it in real time across Logistic Regression, KNN, and KMeans.")
        return

    raw_bytes = uploaded_file.getvalue()
    try:
        with Image.open(io.BytesIO(raw_bytes)) as preview_img:
            original_preview = preview_img.convert("RGB")
        padded_preview = load_and_pad(io.BytesIO(raw_bytes))
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG image.")
        return

    prev_col1, prev_col2 = st.columns(2)
    with prev_col1:
        st.image(
            original_preview,
            caption=f"Uploaded image ({uploaded_file.name})",
            width=240,
            alt=f"Uploaded flower image {uploaded_file.name}",
        )
    with prev_col2:
        st.image(
            padded_preview,
            caption="Preprocessed 128×128 letterboxed input",
            width=180,
            alt="128 by 128 letterboxed input fed to MobileNetV2",
        )

    try:
        with st.spinner("Extracting MobileNetV2 features and running all 3 models..."):
            raw_feats = _extract_cached_features(raw_bytes)
            result = run_image_models(raw_feats, artifacts)
    except ArtifactError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Flower classification failed: {exc}")
        return

    lr_res = result["logreg"]
    knn_res = result["knn"]
    km_res = result["kmeans"]
    scaled = result["scaled"]

    lr_label = _format_flower(lr_res["label"])
    knn_label = _format_flower(knn_res["label"])
    km_label = _format_flower(km_res["label"])

    knn_model = artifacts["knn"]
    kmeans_model = artifacts["kmeans"]["model"]
    kmeans_mapping = artifacts["kmeans"]["mapping"]

    st.divider()
    col_lr, col_knn, col_km = st.columns(3)

    with col_lr:
        st.metric("Logistic Regression", lr_label, border=True)
        lr_fig = build_sigmoid_figure(
            classes=classes_display,
            logits=lr_res["logits"],
            pred_label=lr_label,
            title="Logistic Regression — Sigmoid Curve",
        )
        st.plotly_chart(
            lr_fig,
            width="stretch",
            alt=f"Logistic Regression sigmoid curve predicting {lr_label}",
        )

    with col_knn:
        st.metric("KNN Classifier", knn_label, border=True)
        neighbor_X = np.asarray(knn_model._fit_X[knn_res["indices"]], dtype=float)
        neighbor_labels = [_format_flower(artifacts["classes"][int(knn_model._y[i])]) for i in knn_res["indices"]]
        knn_fig = build_knn_figure(
            x_vec=scaled[0],
            neighbor_X=neighbor_X,
            distances=knn_res["distances"],
            neighbor_labels=neighbor_labels,
            query_label=knn_label,
            title=f"KNN — {knn_model.n_neighbors} Nearest Neighbors",
            group_by_label=True,
        )
        st.plotly_chart(
            knn_fig,
            width="stretch",
            alt=f"KNN neighborhood of {knn_model.n_neighbors} closest flower samples predicting {knn_label}",
        )

    with col_km:
        st.metric("KMeans", f"{km_label} (C{km_res['cluster_idx']})", border=True)
        km_fig = build_kmeans_figure(
            scaled_vec=scaled[0],
            centers=kmeans_model.cluster_centers_,
            mapping=kmeans_mapping,
            classes=classes_display,
            assigned_cluster=km_res["cluster_idx"],
            cluster_dists=km_res["distances"],
            title=f"KMeans — {kmeans_model.n_clusters} Cluster Centroids",
        )
        st.plotly_chart(
            km_fig,
            width="stretch",
            alt=f"KMeans centroids assigning the image to cluster {km_res['cluster_idx']} ({km_label})",
        )
