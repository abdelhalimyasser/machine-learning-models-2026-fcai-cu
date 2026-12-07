"""Main Streamlit application for Machine Learning Prediction Studio."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st

from dashboard.image_tab import render_image_tab
from dashboard.regression_tab import render_regression_tab
from dashboard.text_tab import render_text_tab

st.set_page_config(
    page_title="Machine Learning Prediction Studio",
    layout="wide",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Machine Learning Prediction Studio")
st.markdown(
    "Compare seven pre-trained machine learning models across three tasks — "
    "**Arabic News Classification** (2 models), **Car Price Prediction** (2 models), "
    "and **Flower Image Classification** (3 models). "
    "Each tab evaluates all exported models in `models/` side by side on the exact same input without retraining."
)

tab_text, tab_car, tab_image = st.tabs(
    [
        "Arabic News Classification",
        "Car Price Prediction",
        "Flower Image Classification",
    ]
)

with tab_text:
    render_text_tab()

with tab_car:
    render_regression_tab()

with tab_image:
    render_image_tab()
