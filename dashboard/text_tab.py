"""Arabic News Classification tab rendering and inference."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.model_loader import ArtifactError, load_text_models
from dashboard.text_preprocessing import preprocess_text


def _format_label(label: str) -> str:
    return label.replace("_", " ")


def _rank_of_class(classes: list[str], scores: np.ndarray, target_class: str) -> int:
    order = np.argsort(scores)[::-1]
    ranked_classes = [classes[i] for i in order]
    return ranked_classes.index(target_class) + 1


def predict_text_models(processed_text: str, models: dict[str, Any]) -> dict[str, Any]:
    """Run both saved text pipelines on preprocessed Arabic text and return raw decision scores."""
    outputs: dict[str, Any] = {}
    for name, pipeline in models.items():
        pred = str(pipeline.predict([processed_text])[0])
        raw_scores = np.asarray(pipeline.decision_function([processed_text])[0], dtype=float)
        classes = [str(c) for c in pipeline.classes_]
        outputs[name] = {
            "prediction": pred,
            "classes": classes,
            "scores": raw_scores,
        }
    return outputs


def render_text_tab() -> None:
    """Render the Arabic News Classification tab."""
    st.subheader("Arabic News Classification")
    st.caption(
        "Compares custom **Logistic Regression (scratch)** and **Linear SVM** pipelines "
        "trained on non-stemmed Youm7 Arabic news summaries."
    )

    try:
        models = load_text_models()
    except ArtifactError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Unexpected error loading text classification models: {exc}")
        return

    raw_text = st.text_area(
        label="Arabic News Summary (RTL)",
        placeholder="أدخل ملخص الخبر باللغة العربية هنا...",
        height=160,
        key="text_summary_input",
        help="Paste an Arabic news summary. Text is normalized, tokenized with spaCy (ar), and stopwords are removed without stemming.",
    )

    classify_clicked = st.button(
        "Classify Arabic News",
        type="primary",
        key="text_classify_btn",
    )

    if classify_clicked:
        if not raw_text or not raw_text.strip():
            st.session_state["text_result"] = None
            st.warning("Please enter an Arabic news summary before classifying.")
            return

        with st.spinner("Preprocessing text and running both classifiers..."):
            try:
                processed_text = preprocess_text(raw_text)
                if not processed_text:
                    st.session_state["text_result"] = None
                    st.warning(
                        "No usable tokens remained after Arabic normalization and stopword removal. "
                        "Please enter a more descriptive Arabic news summary."
                    )
                    return

                model_outputs = predict_text_models(processed_text, models)
                st.session_state["text_result"] = {
                    "processed_text": processed_text,
                    "outputs": model_outputs,
                }
            except Exception as exc:
                st.session_state["text_result"] = None
                st.error(f"Classification failed: {exc}")
                return

    result = st.session_state.get("text_result")
    if not result:
        return

    outputs = result["outputs"]
    lr_name = "Logistic Regression (scratch)"
    svm_name = "Linear SVM"
    lr_out = outputs[lr_name]
    svm_out = outputs[svm_name]

    st.divider()
    col_lr, col_svm = st.columns(2)

    for col, model_name, out in (
        (col_lr, lr_name, lr_out),
        (col_svm, svm_name, svm_out),
    ):
        with col:
            st.markdown(f"#### {model_name}")
            st.metric(
                label="Predicted Category",
                value=_format_label(out["prediction"]),
            )
            st.caption(f"Raw label: `{out['prediction']}`")

            score_df = pd.DataFrame(
                {
                    "Category": [_format_label(c) for c in out["classes"]],
                    "Raw Decision Score": out["scores"],
                }
            ).sort_values("Raw Decision Score", ascending=False, ignore_index=True)

            st.dataframe(
                score_df.style.format({"Raw Decision Score": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )

    st.caption("Raw decision scores (not probabilities).")

    # Grouped Plotly bar chart comparing raw decision scores across classes
    common_classes = lr_out["classes"]
    svm_score_map = dict(zip(svm_out["classes"], svm_out["scores"]))
    svm_aligned_scores = [svm_score_map[c] for c in common_classes]
    display_labels = [_format_label(c) for c in common_classes]

    fig = go.Figure(
        data=[
            go.Bar(
                name=lr_name,
                x=display_labels,
                y=lr_out["scores"].tolist(),
                marker_color="#2563EB",
            ),
            go.Bar(
                name=svm_name,
                x=display_labels,
                y=svm_aligned_scores,
                marker_color="#0D9488",
            ),
        ]
    )
    fig.update_layout(
        title="Raw Decision Scores by Category",
        barmode="group",
        xaxis_title="Category",
        yaxis_title="Raw Decision Score",
        height=380,
        margin=dict(l=20, r=20, t=50, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, width="stretch")

    # Model comparison section
    st.markdown("#### Model Comparison")
    lr_pred = lr_out["prediction"]
    svm_pred = svm_out["prediction"]
    if lr_pred == svm_pred:
        st.success(
            f"Both models agree on the predicted category: **{_format_label(lr_pred)}** (`{lr_pred}`)."
        )
    else:
        st.warning(
            f"Models disagree — **{lr_name}** predicts **{_format_label(lr_pred)}**, "
            f"while **{svm_name}** predicts **{_format_label(svm_pred)}**."
        )

    lr_rank_in_svm = _rank_of_class(svm_out["classes"], svm_out["scores"], lr_pred)
    svm_rank_in_lr = _rank_of_class(lr_out["classes"], lr_out["scores"], svm_pred)

    cmp_col1, cmp_col2 = st.columns(2)
    cmp_col1.metric(
        label=f"Rank of LR's top class in {svm_name}",
        value=f"#{lr_rank_in_svm} of {len(svm_out['classes'])}",
    )
    cmp_col2.metric(
        label=f"Rank of SVM's top class in {lr_name}",
        value=f"#{svm_rank_in_lr} of {len(lr_out['classes'])}",
    )

    with st.expander("View Preprocessed Text (No Stemming)"):
        st.code(result["processed_text"], language=None)
