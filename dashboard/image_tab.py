"""Flower Image Classification tab rendering and inference."""

from __future__ import annotations

import io

import pandas as pd
import plotly.graph_objects as go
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


def _format_flower(label: str) -> str:
    return label.replace("_", " ").title()


def render_image_tab() -> None:
    """Render the Flower Image Classification tab."""
    st.subheader("Flower Image Classification")
    st.caption(
        "Extracts shared 1280-dim MobileNetV2 features once per image, scales them with the saved "
        "CNN StandardScaler, and compares **Logistic Regression (CNN 1280)** against **KNN (PCA 128)**."
    )

    try:
        artifacts = load_image_artifacts()
    except ArtifactError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Unexpected error loading flower classification artifacts: {exc}")
        return

    uploaded_file = st.file_uploader(
        "Upload a flower image",
        type=["jpg", "jpeg", "png"],
        key="img_uploader",
        help="Supported classes: daisy, dandelion, rose, sunflower, tulip.",
    )

    raw_bytes: bytes | None = None
    padded_preview: Image.Image | None = None

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        try:
            with Image.open(io.BytesIO(raw_bytes)) as preview_img:
                original_preview = preview_img.convert("RGB")
            padded_preview = load_and_pad(io.BytesIO(raw_bytes))
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG image.")
            st.session_state["img_result"] = None
            return

        prev_col1, prev_col2 = st.columns(2)
        with prev_col1:
            st.image(original_preview, caption=f"Uploaded Image ({uploaded_file.name})", width=300)
        with prev_col2:
            st.image(
                padded_preview,
                caption="Preprocessed 128×128 Letterboxed Input",
                width=200,
            )

    classify_clicked = st.button(
        "Classify flower",
        type="primary",
        key="img_classify_btn",
    )

    if classify_clicked:
        if uploaded_file is None or raw_bytes is None or padded_preview is None:
            st.session_state["img_result"] = None
            st.warning("Please upload a flower image before classifying.")
            return

        with st.spinner("Extracting MobileNetV2 features and running both classifiers..."):
            try:
                model, device = load_feature_extractor()
                arr = to_array(padded_preview)
                raw_feats = extract_cnn_features(arr, model, device)
                prediction_result = run_image_models(raw_feats, artifacts)
                prediction_result["filename"] = uploaded_file.name
                st.session_state["img_result"] = prediction_result
            except ArtifactError as exc:
                st.session_state["img_result"] = None
                st.error(str(exc))
                return
            except Exception as exc:
                st.session_state["img_result"] = None
                st.error(f"Flower classification failed: {exc}")
                return

    result = st.session_state.get("img_result")
    if not result:
        return

    lr_res = result["logreg"]
    knn_res = result["knn"]
    classes: list[str] = result["classes"]
    shapes = result["shapes"]

    st.divider()
    st.caption(f"Classification results for: **{result.get('filename', 'uploaded image')}**")

    col_lr, col_knn = st.columns(2)
    with col_lr:
        st.markdown("#### Logistic Regression (CNN 1280)")
        st.metric(
            label="Predicted Flower Class",
            value=_format_flower(lr_res["label"]),
        )
        if lr_res["probabilities"] is not None:
            top_lr_prob = float(lr_res["probabilities"][lr_res["class_idx"]])
            st.caption(f"Predicted class probability: {top_lr_prob:.1%}")

    with col_knn:
        st.markdown("#### KNN (PCA 128)")
        st.metric(
            label="Predicted Flower Class",
            value=_format_flower(knn_res["label"]),
        )
        if knn_res["probabilities"] is not None:
            top_knn_share = float(knn_res["probabilities"][knn_res["class_idx"]])
            st.caption(f"Neighbour vote share (k=7): {top_knn_share:.1%}")

    if lr_res["probabilities"] is not None and knn_res["probabilities"] is not None:
        display_classes = [_format_flower(c) for c in classes]
        fig = go.Figure(
            data=[
                go.Bar(
                    name="Logistic Regression (Probability)",
                    x=display_classes,
                    y=lr_res["probabilities"].tolist(),
                    marker_color="#2563EB",
                ),
                go.Bar(
                    name="KNN — neighbour vote share (k=7)",
                    x=display_classes,
                    y=knn_res["probabilities"].tolist(),
                    marker_color="#0D9488",
                ),
            ]
        )
        fig.update_layout(
            title="Class Probabilities & Neighbour Vote Share",
            barmode="group",
            xaxis_title="Flower Class",
            yaxis_title="Score (0–1)",
            yaxis=dict(range=[0, 1.05]),
            height=360,
            margin=dict(l=20, r=20, t=50, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, width="stretch")

        prob_df = pd.DataFrame(
            {
                "Flower Class": display_classes,
                "Logistic Regression Probability": lr_res["probabilities"],
                "KNN Neighbour Vote Share (k=7)": knn_res["probabilities"],
            }
        )
        st.dataframe(
            prob_df.style.format(
                {
                    "Logistic Regression Probability": "{:.2%}",
                    "KNN Neighbour Vote Share (k=7)": "{:.2%}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    st.markdown("#### Model Comparison")
    if lr_res["label"] == knn_res["label"]:
        st.success(
            f"Both models agree on the flower class: **{_format_flower(lr_res['label'])}**."
        )
    else:
        st.warning(
            f"Models disagree — **Logistic Regression (CNN)** predicts **{_format_flower(lr_res['label'])}**, "
            f"while **KNN (PCA 128)** predicts **{_format_flower(knn_res['label'])}**."
        )

    with st.expander("Feature Pipeline Dimensions"):
        st.write(
            f"- MobileNetV2 raw pooled features: `{shapes['raw']}`\n"
            f"- Scaled CNN features (→ Logistic Regression): `{shapes['scaled']}`\n"
            f"- PCA-reduced features (→ KNN): `{shapes['pca_128']}`"
        )
