"""Arabic News Classification tab: real-time inference with per-algorithm bar charts."""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from dashboard.model_loader import ArtifactError, load_text_models
from dashboard.plots import build_class_scores_bar
from dashboard.text_preprocessing import preprocess_text


def _format_label(label: str) -> str:
    return label.replace("_", " ")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def predict_text_models(processed_text: str, models: dict[str, Any]) -> dict[str, Any]:
    """Run both saved text pipelines on preprocessed Arabic text and return decision scores."""
    outputs: dict[str, Any] = {}
    for name, pipeline in models.items():
        pred = str(pipeline.predict([processed_text])[0])
        scores = np.asarray(pipeline.decision_function([processed_text])[0], dtype=float)
        classes = [str(c) for c in pipeline.classes_]
        outputs[name] = {
            "prediction": pred,
            "classes": classes,
            "scores": scores,
        }
    return outputs


def render_text_tab() -> None:
    """Render the real-time Arabic News Classification tab."""
    st.subheader("Arabic news classification")

    try:
        models = load_text_models()
    except ArtifactError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Unexpected error loading text classification models: {exc}")
        return

    raw_text = st.text_area(
        label="Arabic news summary (RTL)",
        placeholder="أدخل ملخص الخبر باللغة العربية هنا...",
        height=140,
        key="text_summary_input",
        help="Press Ctrl+Enter or click outside after typing to update predictions in real time.",
    )

    if not raw_text or not raw_text.strip():
        st.caption("Enter an Arabic news summary above to view real-time predictions and algorithm bar charts.")
        return

    try:
        processed_text = preprocess_text(raw_text)
        if not processed_text:
            st.warning("No usable tokens remained after Arabic normalization and stopword removal.")
            return
        outputs = predict_text_models(processed_text, models)
    except Exception as exc:
        st.error(f"Classification failed: {exc}")
        return

    lr_out = outputs["Logistic Regression (scratch)"]
    svm_out = outputs["Linear SVM"]

    lr_pred_display = _format_label(lr_out["prediction"])
    svm_pred_display = _format_label(svm_out["prediction"])

    st.divider()
    col_lr, col_svm = st.columns(2)

    with col_lr:
        st.metric("Logistic Regression (scratch)", lr_pred_display, border=True)
        lr_fig = build_class_scores_bar(
            classes=[_format_label(c) for c in lr_out["classes"]],
            scores=_sigmoid(lr_out["scores"]),
            pred_label=lr_pred_display,
            title="Logistic Regression — OVR Sigmoid Scores",
            x_title="OVR Sigmoid σ(z) (%)",
            as_percent=True,
        )
        st.plotly_chart(
            lr_fig,
            width="stretch",
            alt=f"Bar chart of Logistic Regression OVR sigmoid scores predicting {lr_pred_display}",
        )

    with col_svm:
        st.metric("Linear SVM", svm_pred_display, border=True)
        svm_fig = build_class_scores_bar(
            classes=[_format_label(c) for c in svm_out["classes"]],
            scores=svm_out["scores"],
            pred_label=svm_pred_display,
            title="Linear SVM — OVR Decision Scores",
            x_title="Signed Margin (wᵀx + b)",
            as_percent=False,
        )
        st.plotly_chart(
            svm_fig,
            width="stretch",
            alt=f"Bar chart of Linear SVM OVR decision scores predicting {svm_pred_display}",
        )
