"""Car Price Regression tab: real-time inference and algorithm representation graphs."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.model_loader import ArtifactError, load_car_dataset, load_regression_models
from dashboard.plots import build_knn_figure, build_linear_regression_figure


def _convert_mileage(value: float, unit: str, fuel_type: str) -> float:
    """Apply EDA&Cleaning.ipynb mileage unit conversion and zero-to-NaN rule."""
    if value <= 0:
        return float("nan")
    if unit == "km/kg" and fuel_type == "CNG":
        return value / 1.40
    if unit == "km/kg" and fuel_type == "LPG":
        return value / 1.25
    return value


@st.cache_resource(show_spinner=False)
def _linear_projection_bounds(_lr_pipeline: Any, _car_df: pd.DataFrame, feature_cols: tuple[str, ...]) -> tuple[float, float]:
    """Compute the Linear Regression projection domain once from the dataset (no training)."""
    preprocessor = _lr_pipeline.named_steps["preprocessor"]
    lr_model = _lr_pipeline.named_steps["model"]
    w = np.asarray(lr_model.coef_, dtype=float).ravel()
    w_norm = float(np.linalg.norm(w)) or 1.0
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories.*")
        X_trans = np.asarray(preprocessor.transform(_car_df[list(feature_cols)]), dtype=float)
    t_vals = (X_trans @ w) / w_norm
    return float(np.min(t_vals)), float(np.max(t_vals))


def predict_car_prices(input_df: pd.DataFrame, models: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Linear Regression and KNN Regressor on the preprocessed feature row."""
    lr_pipe = models["Linear Regression"]
    knn_pipe = models["KNN Regressor"]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories.*")
        lr_x = np.asarray(lr_pipe.named_steps["preprocessor"].transform(input_df), dtype=float)
        lr_model = lr_pipe.named_steps["model"]
        lr_log = float(lr_model.predict(lr_x)[0])
        w = np.asarray(lr_model.coef_, dtype=float).ravel()
        w_norm = float(np.linalg.norm(w)) or 1.0
        b = float(np.asarray(lr_model.intercept_).ravel()[0])
        t_cur = float((lr_x @ w)[0] / w_norm)

        knn_x = np.asarray(knn_pipe.named_steps["preprocessor"].transform(input_df), dtype=float)
        knn_model = knn_pipe.named_steps["model"]
        knn_log = float(knn_model.predict(knn_x)[0])
        dists, idxs = knn_model.kneighbors(knn_x)
        neighbor_X = np.asarray(knn_model._fit_X[idxs[0]], dtype=float)
        neighbor_prices = np.expm1(np.asarray(knn_model._y[idxs[0]], dtype=float).ravel())

    return {
        "lr": {
            "price": float(np.expm1(lr_log)),
            "y_log": lr_log,
            "slope": w_norm,
            "intercept": b,
            "t_cur": t_cur,
        },
        "knn": {
            "price": float(np.expm1(knn_log)),
            "x_vec": knn_x[0],
            "neighbor_X": neighbor_X,
            "distances": np.asarray(dists[0], dtype=float),
            "neighbor_prices": neighbor_prices,
            "k": int(knn_model.n_neighbors),
        },
    }


def render_regression_tab() -> None:
    """Render the real-time Car Price Prediction tab."""
    st.subheader("Car price prediction")

    try:
        car_df = load_car_dataset()
        models = load_regression_models()
    except ArtifactError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Unexpected error loading regression assets: {exc}")
        return

    feature_cols = [c for c in car_df.columns if c != "Price"]

    brands = sorted(car_df["Brand"].dropna().astype(str).unique().tolist())
    locations = sorted(car_df["Location"].dropna().astype(str).unique().tolist())
    fuel_types = sorted(car_df["Fuel_Type"].dropna().astype(str).unique().tolist())
    transmissions = sorted(car_df["Transmission"].dropna().astype(str).unique().tolist())
    owner_types = sorted(car_df["Owner_Type"].dropna().astype(str).unique().tolist())

    km_max = int(car_df["Kilometers_Driven"].max() * 2)
    mil_max = round(float(car_df["Mileage"].max() * 2), 1)
    eng_min = round(float(car_df["Engine"].min() * 0.5), 1)
    eng_max = round(float(car_df["Engine"].max() * 1.5), 1)
    pow_min = round(float(car_df["Power"].min() * 0.5), 1)
    pow_max = round(float(car_df["Power"].max() * 1.5), 1)
    seats_max = int(car_df["Seats"].max())
    age_min = int(car_df["Car_Age"].min())
    age_max = int(car_df["Car_Age"].max() * 2)

    col1, col2, col3 = st.columns(3)
    with col1:
        selected_brand = st.selectbox("Brand", options=brands, key="car_brand")
        brand_models = sorted(
            car_df.loc[car_df["Brand"].astype(str) == selected_brand, "Model"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        selected_model = st.selectbox("Model", options=brand_models, key="car_model")
        selected_location = st.selectbox("Location", options=locations, key="car_location")
        selected_fuel = st.selectbox("Fuel type", options=fuel_types, key="car_fuel_type")

    with col2:
        selected_transmission = st.selectbox("Transmission", options=transmissions, key="car_transmission")
        selected_owner = st.selectbox("Owner type", options=owner_types, key="car_owner_type")
        kilometers_driven = st.number_input(
            "Kilometers driven (km)",
            min_value=0,
            max_value=km_max,
            value=int(round(float(car_df["Kilometers_Driven"].median()))),
            step=1000,
            key="car_kilometers_driven",
        )
        mileage_raw = st.number_input(
            "Mileage (0 = impute median)",
            min_value=0.0,
            max_value=mil_max,
            value=round(float(car_df["Mileage"].median()), 2),
            step=0.5,
            format="%.2f",
            key="car_mileage",
        )

    with col3:
        mileage_unit = st.segmented_control(
            "Mileage unit",
            options=["kmpl", "km/kg"],
            default="kmpl",
            key="car_mileage_unit",
        ) or "kmpl"
        engine = st.number_input(
            "Engine (CC)",
            min_value=eng_min,
            max_value=eng_max,
            value=round(float(car_df["Engine"].median()), 1),
            step=50.0,
            format="%.1f",
            key="car_engine",
        )
        power = st.number_input(
            "Power (BHP)",
            min_value=pow_min,
            max_value=pow_max,
            value=round(float(car_df["Power"].median()), 2),
            step=5.0,
            format="%.2f",
            key="car_power",
        )
        seats_raw = st.number_input(
            "Seats (0 = impute median)",
            min_value=0,
            max_value=seats_max,
            value=int(round(float(car_df["Seats"].median()))),
            step=1,
            key="car_seats",
        )
        car_age = st.number_input(
            "Car age (years)",
            min_value=age_min,
            max_value=age_max,
            value=int(round(float(car_df["Car_Age"].median()))),
            step=1,
            key="car_age",
        )

    row_values = {
        "Location": selected_location,
        "Kilometers_Driven": int(kilometers_driven),
        "Fuel_Type": selected_fuel,
        "Transmission": selected_transmission,
        "Owner_Type": selected_owner,
        "Mileage": _convert_mileage(float(mileage_raw), mileage_unit, selected_fuel),
        "Engine": float(engine),
        "Power": float(power),
        "Seats": float("nan") if int(seats_raw) == 0 else float(seats_raw),
        "Brand": selected_brand,
        "Model": selected_model,
        "Car_Age": int(car_age),
    }
    input_df = pd.DataFrame([row_values], columns=feature_cols)

    try:
        out = predict_car_prices(input_df, models)
        t_bounds = _linear_projection_bounds(models["Linear Regression"], car_df, tuple(feature_cols))
    except Exception as exc:
        st.error(f"Price prediction failed: {exc}")
        return

    lr_out = out["lr"]
    knn_out = out["knn"]

    st.divider()
    col_lr, col_knn = st.columns(2)
    with col_lr:
        st.metric("Linear Regression", f"₹ {lr_out['price']:.2f} Lakhs", border=True)
        lr_fig = build_linear_regression_figure(
            t_bounds=t_bounds,
            slope=lr_out["slope"],
            intercept=lr_out["intercept"],
            t_cur=lr_out["t_cur"],
            y_log_cur=lr_out["y_log"],
            price_cur=lr_out["price"],
        )
        st.plotly_chart(
            lr_fig,
            width="stretch",
            alt=f"Linear regression line predicting ₹ {lr_out['price']:.2f} Lakhs for the selected vehicle",
        )

    with col_knn:
        st.metric("KNN Regressor", f"₹ {knn_out['price']:.2f} Lakhs", border=True)
        knn_fig = build_knn_figure(
            x_vec=knn_out["x_vec"],
            neighbor_X=knn_out["neighbor_X"],
            distances=knn_out["distances"],
            neighbor_labels=[f"₹ {p:.1f} L" for p in knn_out["neighbor_prices"]],
            query_label=f"₹ {knn_out['price']:.2f} L",
            title=f"KNN Regressor — {knn_out['k']} Nearest Neighbors",
            group_by_label=False,
        )
        st.plotly_chart(
            knn_fig,
            width="stretch",
            alt=f"KNN neighborhood of {knn_out['k']} closest vehicles predicting ₹ {knn_out['price']:.2f} Lakhs",
        )
