"""Car Price Regression tab rendering and inference."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.model_loader import ArtifactError, load_car_dataset, load_regression_models

FEATURE_COLUMNS = [
    "Location",
    "Kilometers_Driven",
    "Fuel_Type",
    "Transmission",
    "Owner_Type",
    "Mileage",
    "Engine",
    "Power",
    "Seats",
    "Brand",
    "Model",
    "Car_Age",
]


def predict_car_prices(input_df: pd.DataFrame, models: dict[str, Any]) -> dict[str, float]:
    """Predict car prices in Lakhs by applying np.expm1 inverse transform to both pipelines."""
    ordered_df = input_df[FEATURE_COLUMNS].copy()
    predictions: dict[str, float] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories.*")
        for name, pipeline in models.items():
            log_pred = float(pipeline.predict(ordered_df)[0])
            predictions[name] = float(np.expm1(log_pred))
    return predictions


def render_regression_tab() -> None:
    """Render the Car Price Prediction tab."""
    st.subheader("Car Price Prediction")
    st.caption(
        "Compares **Linear Regression** and **KNN Regressor** pipelines trained on cleaned used-car "
        "listings. Predictions are automatically transformed back to original prices in Lakhs."
    )

    try:
        car_df = load_car_dataset()
        models = load_regression_models()
    except ArtifactError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Unexpected error loading car price regression assets: {exc}")
        return

    brands = sorted(car_df["Brand"].dropna().astype(str).unique().tolist())
    locations = sorted(car_df["Location"].dropna().astype(str).unique().tolist())
    fuel_types = sorted(car_df["Fuel_Type"].dropna().astype(str).unique().tolist())
    transmissions = sorted(car_df["Transmission"].dropna().astype(str).unique().tolist())
    owner_types = sorted(car_df["Owner_Type"].dropna().astype(str).unique().tolist())

    default_km = int(round(float(car_df["Kilometers_Driven"].median())))
    default_mileage = round(float(car_df["Mileage"].median()), 2)
    default_engine = round(float(car_df["Engine"].median()), 1)
    default_power = round(float(car_df["Power"].median()), 2)
    default_seats = int(round(float(car_df["Seats"].median())))
    default_age = int(round(float(car_df["Car_Age"].median())))

    # Brand selector sits above the form so selecting a Brand immediately filters Model options
    # without triggering model inference.
    selected_brand = st.selectbox(
        "Brand",
        options=brands,
        key="car_brand",
        help="Select a manufacturer first to filter available models from the dataset.",
    )
    brand_models = sorted(
        car_df.loc[car_df["Brand"].astype(str) == selected_brand, "Model"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    with st.form("car_form"):
        st.markdown("##### Vehicle Specifications")
        col1, col2, col3 = st.columns(3)

        with col1:
            selected_model = st.selectbox(
                "Model",
                options=brand_models,
                key="car_model",
            )
            selected_location = st.selectbox(
                "Location",
                options=locations,
                key="car_location",
            )
            selected_fuel = st.selectbox(
                "Fuel Type",
                options=fuel_types,
                key="car_fuel_type",
            )
            selected_transmission = st.selectbox(
                "Transmission",
                options=transmissions,
                key="car_transmission",
            )

        with col2:
            selected_owner = st.selectbox(
                "Owner Type",
                options=owner_types,
                key="car_owner_type",
            )
            kilometers_driven = st.number_input(
                "Kilometers driven (km)",
                min_value=0,
                max_value=2_000_000,
                value=default_km,
                step=1000,
                key="car_kilometers_driven",
            )
            mileage = st.number_input(
                "Mileage (kmpl-equivalent)",
                min_value=0.1,
                max_value=100.0,
                value=default_mileage,
                step=0.5,
                format="%.2f",
                key="car_mileage",
            )
            seats = st.number_input(
                "Seats",
                min_value=2,
                max_value=10,
                value=default_seats,
                step=1,
                key="car_seats",
            )

        with col3:
            engine = st.number_input(
                "Engine (CC)",
                min_value=100.0,
                max_value=10_000.0,
                value=default_engine,
                step=50.0,
                format="%.1f",
                key="car_engine",
            )
            power = st.number_input(
                "Power (BHP)",
                min_value=10.0,
                max_value=1_500.0,
                value=default_power,
                step=5.0,
                format="%.2f",
                key="car_power",
            )
            car_age = st.number_input(
                "Car age (years)",
                min_value=0,
                max_value=30,
                value=default_age,
                step=1,
                key="car_age",
            )
            st.caption(
                f"Training used Car_Age = 2019 − Year (equivalent model year: {2019 - int(car_age)})."
            )

        submitted = st.form_submit_button(
            "Predict price",
            type="primary",
            width="stretch",
        )

    if submitted:
        input_row = pd.DataFrame(
            [
                {
                    "Location": selected_location,
                    "Kilometers_Driven": int(kilometers_driven),
                    "Fuel_Type": selected_fuel,
                    "Transmission": selected_transmission,
                    "Owner_Type": selected_owner,
                    "Mileage": float(mileage),
                    "Engine": float(engine),
                    "Power": float(power),
                    "Seats": float(seats),
                    "Brand": selected_brand,
                    "Model": selected_model,
                    "Car_Age": int(car_age),
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        with st.spinner("Running Linear Regression and KNN Regressor..."):
            try:
                preds = predict_car_prices(input_row, models)
                st.session_state["car_result"] = {
                    "predictions": preds,
                    "summary": f"{selected_brand} {selected_model} ({selected_fuel}, {selected_transmission}, {int(car_age)} yrs)",
                }
            except Exception as exc:
                st.session_state["car_result"] = None
                st.error(f"Price prediction failed: {exc}")
                return

    result = st.session_state.get("car_result")
    if not result:
        return

    preds = result["predictions"]
    lr_price = preds["Linear Regression"]
    knn_price = preds["KNN Regressor"]
    abs_diff = abs(lr_price - knn_price)
    avg_price = (lr_price + knn_price) / 2.0
    pct_diff = (abs_diff / avg_price * 100.0) if avg_price > 0 else 0.0

    st.divider()
    st.caption(f"Predicted resale price for: **{result['summary']}**")

    col_lr, col_knn = st.columns(2)
    with col_lr:
        st.markdown("#### Linear Regression")
        st.metric(
            label="Predicted Price (Lakhs)",
            value=f"₹ {lr_price:.2f} Lakhs",
        )
    with col_knn:
        st.markdown("#### KNN Regressor")
        st.metric(
            label="Predicted Price (Lakhs)",
            value=f"₹ {knn_price:.2f} Lakhs",
        )

    st.markdown("#### Model Comparison")
    cmp1, cmp2, cmp3 = st.columns(3)
    cmp1.metric(
        label="Absolute Difference",
        value=f"₹ {abs_diff:.2f} Lakhs",
    )
    cmp2.metric(
        label="Relative Difference",
        value=f"{pct_diff:.1f}%",
    )
    higher_model = (
        "Linear Regression"
        if lr_price > knn_price
        else ("KNN Regressor" if knn_price > lr_price else "Equal")
    )
    cmp3.metric(
        label="Higher Estimate",
        value=higher_model,
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Linear Regression", "KNN Regressor"],
                y=[lr_price, knn_price],
                text=[f"₹ {lr_price:.2f} L", f"₹ {knn_price:.2f} L"],
                textposition="outside",
                marker_color=["#2563EB", "#0D9488"],
            )
        ]
    )
    fig.update_layout(
        title="Predicted Car Price Comparison (Lakhs)",
        yaxis_title="Price (Lakhs)",
        height=320,
        margin=dict(l=20, r=20, t=50, b=30),
        yaxis=dict(rangemode="tozero"),
    )
    st.plotly_chart(fig, width="stretch")
