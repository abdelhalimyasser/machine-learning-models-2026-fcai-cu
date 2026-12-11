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

st.title("Machine Learning Prediction Studio")
st.caption(
    "Real-time inference across all seven exported models in `models/` — "
    "**Car Price Prediction** (2 models), **Flower Image Classification** (3 models), "
    "and **Arabic News Classification** (2 models)."
)

tab_reg, tab_img, tab_txt = st.tabs(
    [
        "Car Price Prediction",
        "Flower Image Classification",
        "Arabic News Classification",
    ]
)

with tab_reg:
    render_regression_tab()

with tab_img:
    render_image_tab()

with tab_txt:
    render_text_tab()
