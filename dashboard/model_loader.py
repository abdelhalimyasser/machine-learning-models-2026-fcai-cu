"""Artifact path management and cached loaders for all exported ML models."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

from dashboard.custom_estimators import register_main_aliases

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

# Car price regression artifacts
REG_LR_MODEL_PATH = MODELS_DIR / "a_numerical_regression" / "linear_regression_pipeline.pkl"
REG_KNN_MODEL_PATH = MODELS_DIR / "a_numerical_regression" / "knn_regressor_pipeline.pkl"
CAR_DATA_PATH = REPO_ROOT / "datasets" / "a_regression_car_price" / "cleaned_car_prices.csv"

# Flower image classification artifacts
IMG_LOGREG_MODEL_PATH = MODELS_DIR / "b_image_classification" / "best_logreg.pkl"
IMG_KNN_MODEL_PATH = MODELS_DIR / "b_image_classification" / "best_knn.pkl"
IMG_KMEANS_MODEL_PATH = MODELS_DIR / "b_image_classification" / "best_kmeans.pkl"
IMG_CNN_SCALER_PATH = REPO_ROOT / "datasets" / "b_classification_flowers" / "processed" / "cnn_scaler.pkl"
IMG_CLASSES_PATH = REPO_ROOT / "datasets" / "b_classification_flowers" / "processed" / "classes.pkl"

# Arabic text classification artifacts
TEXT_LR_MODEL_PATH = MODELS_DIR / "c_text_classification" / "text_classifier_lr_no_stem_model.pkl"
TEXT_SVM_MODEL_PATH = MODELS_DIR / "c_text_classification" / "text_classifier_linear_svm_no_stem_model.pkl"


class ArtifactError(Exception):
    """Raised when a required model, dataset, or preprocessing artifact cannot be loaded."""


def _relative_label(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _require(path: Path) -> Path:
    if not path.is_file():
        raise ArtifactError(f"Missing artifact: {_relative_label(path)}")
    return path


def _load_artifact(path: Path, loader: str) -> Any:
    _require(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            if loader == "joblib":
                return joblib.load(path)
            with open(path, "rb") as file_obj:
                return pickle.load(file_obj)
    except Exception as exc:
        raise ArtifactError(f"Failed to load artifact '{_relative_label(path)}': {exc}") from exc


@st.cache_resource(show_spinner=False)
def load_regression_models() -> dict[str, Any]:
    """Load both car price regression pipelines from models/a_numerical_regression/."""
    return {
        "Linear Regression": _load_artifact(REG_LR_MODEL_PATH, "joblib"),
        "KNN Regressor": _load_artifact(REG_KNN_MODEL_PATH, "joblib"),
    }


@st.cache_data(show_spinner=False)
def load_car_dataset() -> pd.DataFrame:
    """Load the cleaned car price dataset used to populate dropdowns and bounds."""
    _require(CAR_DATA_PATH)
    try:
        return pd.read_csv(CAR_DATA_PATH)
    except Exception as exc:
        raise ArtifactError(f"Failed to read car dataset '{_relative_label(CAR_DATA_PATH)}': {exc}") from exc


@st.cache_resource(show_spinner=False)
def load_image_artifacts() -> dict[str, Any]:
    """Load all three exported flower classifiers from models/b_image_classification/ plus scaler and classes."""
    logreg_model = _load_artifact(IMG_LOGREG_MODEL_PATH, "pickle")
    knn_model = _load_artifact(IMG_KNN_MODEL_PATH, "pickle")
    kmeans_bundle = _load_artifact(IMG_KMEANS_MODEL_PATH, "pickle")
    cnn_scaler = _load_artifact(IMG_CNN_SCALER_PATH, "pickle")
    classes = _load_artifact(IMG_CLASSES_PATH, "pickle")

    if not isinstance(kmeans_bundle, dict) or "model" not in kmeans_bundle or "mapping" not in kmeans_bundle:
        raise ArtifactError("Expected best_kmeans.pkl to contain a dict with 'model' and 'mapping' keys.")

    expected_dim = getattr(cnn_scaler, "n_features_in_", None)
    if expected_dim is None:
        raise ArtifactError("Loaded cnn_scaler.pkl does not expose n_features_in_.")

    for label, estimator in (
        ("best_logreg.pkl", logreg_model),
        ("best_knn.pkl", knn_model),
        ("best_kmeans.pkl['model']", kmeans_bundle["model"]),
    ):
        actual_dim = getattr(estimator, "n_features_in_", None)
        if actual_dim != expected_dim:
            raise ArtifactError(
                f"Feature dimension mismatch for {label}: expected {expected_dim}, got {actual_dim}."
            )

    return {
        "logreg": logreg_model,
        "knn": knn_model,
        "kmeans": kmeans_bundle,
        "cnn_scaler": cnn_scaler,
        "classes": list(classes),
    }


@st.cache_resource(show_spinner=False)
def load_feature_extractor() -> tuple[Any, Any]:
    """Load the pretrained MobileNetV2 feature extractor on GPU if available, else CPU."""
    try:
        import torch
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    except ImportError as exc:
        raise ArtifactError(f"PyTorch / torchvision is required for Flower Image Classification: {exc}") from exc

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT).to(device)
        model.eval()
        return model, device
    except Exception as exc:
        raise ArtifactError(
            "Failed to load pretrained MobileNetV2 weights "
            f"(internet access is required on first run to download weights): {exc}"
        ) from exc


@st.cache_resource(show_spinner=False)
def load_text_models() -> dict[str, Any]:
    """Load both Arabic news text classification pipelines from models/c_text_classification/."""
    register_main_aliases()
    return {
        "Logistic Regression (scratch)": _load_artifact(TEXT_LR_MODEL_PATH, "joblib"),
        "Linear SVM": _load_artifact(TEXT_SVM_MODEL_PATH, "joblib"),
    }
