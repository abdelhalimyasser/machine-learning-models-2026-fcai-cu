"""Artifact path management and cached loaders for all deployed ML models."""

from __future__ import annotations

import pickle
import warnings
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from dashboard.custom_estimators import register_main_aliases

REPO_ROOT = Path(__file__).resolve().parent.parent

# Text classification artifacts
TEXT_LR_MODEL_PATH = (
    REPO_ROOT / "models" / "c_text_classification" / "text_classifier_lr_no_stem_model.pkl"
)
TEXT_SVM_MODEL_PATH = (
    REPO_ROOT / "models" / "c_text_classification" / "text_classifier_linear_svm_no_stem_model.pkl"
)

# Car price regression artifacts
REG_LR_MODEL_PATH = (
    REPO_ROOT / "models" / "a_numerical_regression" / "linear_regression_pipeline.pkl"
)
REG_KNN_MODEL_PATH = (
    REPO_ROOT / "models" / "a_numerical_regression" / "knn_regressor_pipeline.pkl"
)
CAR_DATA_PATH = (
    REPO_ROOT / "datasets" / "a_regression_car_price" / "cleaned_car_prices.csv"
)

# Flower image classification artifacts
IMG_KNN_MODEL_PATH = (
    REPO_ROOT / "models" / "b_image_classification" / "knn_pca128.pkl"
)
IMG_LOGREG_MODEL_PATH = (
    REPO_ROOT / "models" / "b_image_classification" / "logreg_cnn.pkl"
)
IMG_CNN_SCALER_PATH = (
    REPO_ROOT / "datasets" / "b_classification_flowers" / "processed" / "cnn_scaler.pkl"
)
IMG_PCA_128_PATH = (
    REPO_ROOT / "datasets" / "b_classification_flowers" / "processed" / "pca_128.pkl"
)
IMG_CLASSES_PATH = (
    REPO_ROOT / "datasets" / "b_classification_flowers" / "processed" / "classes.pkl"
)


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


def _joblib_load(path: Path) -> Any:
    _require(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            return joblib.load(path)
    except Exception as exc:
        raise ArtifactError(
            f"Failed to load artifact '{_relative_label(path)}': {exc}"
        ) from exc


def _pickle_load(path: Path) -> Any:
    _require(path)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", InconsistentVersionWarning)
            with open(path, "rb") as file_obj:
                return pickle.load(file_obj)
    except Exception as exc:
        raise ArtifactError(
            f"Failed to load artifact '{_relative_label(path)}': {exc}"
        ) from exc


@st.cache_resource(show_spinner=False)
def load_text_models() -> dict[str, Any]:
    """Load both Arabic news text classification pipelines."""
    register_main_aliases()
    lr_model = _joblib_load(TEXT_LR_MODEL_PATH)
    svm_model = _joblib_load(TEXT_SVM_MODEL_PATH)
    return {
        "Logistic Regression (scratch)": lr_model,
        "Linear SVM": svm_model,
    }


def _patch_sklearn_compat(estimator: Any) -> Any:
    """In-memory compatibility shim for regression pipelines pickled with scikit-learn 1.7.2.

    In scikit-learn 1.9.1, ``SimpleImputer.transform`` reads ``_fill_dtype`` where 1.7.2
    stored ``_fit_dtype``. This adjusts the loaded object in memory only — no retraining
    and no modifications to any saved artifact on disk.
    """
    if isinstance(estimator, Pipeline):
        for _, step in estimator.steps:
            _patch_sklearn_compat(step)
    elif isinstance(estimator, ColumnTransformer):
        for _, transformer, _ in getattr(estimator, "transformers_", ()):
            if isinstance(transformer, str):
                continue
            _patch_sklearn_compat(transformer)
    elif isinstance(estimator, SimpleImputer):
        if not hasattr(estimator, "_fill_dtype") and hasattr(estimator, "_fit_dtype"):
            estimator._fill_dtype = estimator._fit_dtype
    return estimator


@st.cache_resource(show_spinner=False)
def load_regression_models() -> dict[str, Any]:
    """Load both car price regression pipelines."""
    lr_pipeline = _patch_sklearn_compat(_joblib_load(REG_LR_MODEL_PATH))
    knn_pipeline = _patch_sklearn_compat(_joblib_load(REG_KNN_MODEL_PATH))
    return {
        "Linear Regression": lr_pipeline,
        "KNN Regressor": knn_pipeline,
    }


@st.cache_data(show_spinner=False)
def load_car_dataset() -> pd.DataFrame:
    """Load the cleaned car price dataset used to populate dropdowns and bounds."""
    _require(CAR_DATA_PATH)
    try:
        return pd.read_csv(CAR_DATA_PATH)
    except Exception as exc:
        raise ArtifactError(
            f"Failed to read car dataset '{_relative_label(CAR_DATA_PATH)}': {exc}"
        ) from exc


@st.cache_resource(show_spinner=False)
def load_image_artifacts() -> dict[str, Any]:
    """Load flower classification models, scaler, PCA transformer, and class labels."""
    knn_model = _pickle_load(IMG_KNN_MODEL_PATH)
    logreg_model = _pickle_load(IMG_LOGREG_MODEL_PATH)
    cnn_scaler = _pickle_load(IMG_CNN_SCALER_PATH)
    pca_128 = _pickle_load(IMG_PCA_128_PATH)
    classes = _pickle_load(IMG_CLASSES_PATH)

    if getattr(cnn_scaler, "n_features_in_", None) != 1280:
        raise ArtifactError(
            f"Expected cnn_scaler.n_features_in_ == 1280, got {getattr(cnn_scaler, 'n_features_in_', None)}."
        )
    if getattr(pca_128, "n_components_", None) != 128:
        raise ArtifactError(
            f"Expected pca_128.n_components_ == 128, got {getattr(pca_128, 'n_components_', None)}."
        )
    if getattr(knn_model, "n_features_in_", None) != 128:
        raise ArtifactError(
            f"Expected knn_pca128.n_features_in_ == 128, got {getattr(knn_model, 'n_features_in_', None)}."
        )
    if getattr(logreg_model, "n_features_in_", None) != 1280:
        raise ArtifactError(
            f"Expected logreg_cnn.n_features_in_ == 1280, got {getattr(logreg_model, 'n_features_in_', None)}."
        )

    return {
        "knn": knn_model,
        "logreg": logreg_model,
        "cnn_scaler": cnn_scaler,
        "pca_128": pca_128,
        "classes": list(classes),
    }


@st.cache_resource(show_spinner=False)
def load_feature_extractor() -> tuple[Any, Any]:
    """Load the pretrained MobileNetV2 feature extractor on GPU if available, else CPU."""
    try:
        import torch
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
    except ImportError as exc:
        raise ArtifactError(
            f"PyTorch / torchvision is required for Flower Image Classification: {exc}"
        ) from exc

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = MobileNet_V2_Weights.DEFAULT
        model = mobilenet_v2(weights=weights).to(device)
        model.eval()
        return model, device
    except Exception as exc:
        raise ArtifactError(
            "Failed to load pretrained MobileNetV2 weights "
            f"(note: internet access is required on the first run to download weights): {exc}"
        ) from exc
