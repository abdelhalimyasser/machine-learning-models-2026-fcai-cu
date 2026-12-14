"""Car Price Regression tab: real-time inference across all 3 saved models with per-algorithm bar charts."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.model_loader import ArtifactError, load_car_train_features, load_regression_models
from dashboard.plots import (
    build_knn_neighbors_bar,
    build_linear_contributions_bar,
    build_stacking_bar,
)


def _convert_mileage(value: float, unit: str, fuel_type: str) -> float:
    """Apply EDA&Cleaning.ipynb mileage unit conversion and zero-to-NaN rule."""
    if value <= 0:
        return float("nan")
    if unit == "km/kg" and fuel_type == "CNG":
        return value / 1.40
    if unit == "km/kg" and fuel_type == "LPG":
        return value / 1.25
    return value


def _clean_feature_name(raw_name: str) -> str:
    """Format ColumnTransformer output feature names into concise readable labels."""
    if "__" in raw_name:
        prefix, body = raw_name.split("__", 1)
    else:
        prefix, body = "", raw_name

    if prefix == "binary":
        return body.replace("0_", "Model bit ")
    if prefix == "onehot":
        for col in ("Location_", "Fuel_Type_", "Transmission_", "Brand_"):
            if body.startswith(col):
                label = col.rstrip("_").replace("_", " ")
                return f"{label}: {body[len(col):]}"
    return body.replace("_", " ")


def _distance_weights(distances: np.ndarray) -> np.ndarray:
    """Compute normalized inverse-distance weights matching sklearn KNeighborsRegressor(weights='distance')."""
    dists = np.asarray(distances, dtype=float)
    zero_mask = dists == 0.0
    if np.any(zero_mask):
        w = zero_mask.astype(float)
    else:
        w = 1.0 / dists
    total = float(np.sum(w))
    return w / total if total > 0 else np.full_like(dists, 1.0 / max(len(dists), 1))


def predict_car_prices(input_df: pd.DataFrame, models: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Linear Regression, KNN Regressor, and Stacking Ensemble on the live input row."""
    lr_pipe = models["Linear Regression"]
    knn_pipe = models["KNN Regressor"]
    stack_pipe = models["Stacking Ensemble"]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories.*")

        # 1. Linear Regression
        lr_prep = lr_pipe.named_steps["preprocessor"]
        lr_x = np.asarray(lr_prep.transform(input_df), dtype=float)
        lr_model = lr_pipe.named_steps["model"]
        lr_log = float(lr_model.predict(lr_x)[0])
        lr_weights = np.asarray(lr_model.coef_, dtype=float).ravel()
        lr_contribs = lr_x[0] * lr_weights
        raw_names = [str(n) for n in lr_prep.get_feature_names_out()]
        nonzero_idx = [i for i, v in enumerate(lr_contribs) if abs(v) > 1e-9]
        top_idx = sorted(nonzero_idx, key=lambda i: abs(lr_contribs[i]), reverse=True)[:8]

        # 2. KNN Regressor
        knn_x = np.asarray(knn_pipe.named_steps["preprocessor"].transform(input_df), dtype=float)
        knn_model = knn_pipe.named_steps["model"]
        knn_log = float(knn_model.predict(knn_x)[0])
        dists, idxs = knn_model.kneighbors(knn_x)
        neighbor_prices = np.expm1(np.asarray(knn_model._y[idxs[0]], dtype=float).ravel())
        neighbor_dists = np.asarray(dists[0], dtype=float)
        neighbor_weights = _distance_weights(neighbor_dists)

        # 3. Stacking Ensemble (LR + KNN -> Ridge)
        stack_x = np.asarray(stack_pipe.named_steps["preprocessor"].transform(input_df), dtype=float)
        stack_model = stack_pipe.named_steps["model"]
        stack_log = float(stack_model.predict(stack_x)[0])
        base_lr_price = float(np.expm1(stack_model.named_estimators_["lr"].predict(stack_x)[0]))
        base_knn_price = float(np.expm1(stack_model.named_estimators_["knn"].predict(stack_x)[0]))
        meta_coefs = np.asarray(stack_model.final_estimator_.coef_, dtype=float).ravel()

    return {
        "lr": {
            "price": float(np.expm1(lr_log)),
            "top_names": [_clean_feature_name(raw_names[i]) for i in top_idx],
            "top_contribs": np.asarray([lr_contribs[i] for i in top_idx], dtype=float),
        },
        "knn": {
            "price": float(np.expm1(knn_log)),
            "distances": neighbor_dists,
            "weights": neighbor_weights,
            "neighbor_prices": neighbor_prices,
            "k": int(knn_model.n_neighbors),
        },
        "stacking": {
            "price": float(np.expm1(stack_log)),
            "base_lr_price": base_lr_price,
            "base_knn_price": base_knn_price,
            "meta_coefs": meta_coefs,
        },
    }


def render_regression_tab() -> None:
    """Render the real-time Car Price Prediction tab."""
    st.subheader("Car price prediction")

    try:
        train_df = load_car_train_features()
        models = load_regression_models()
    except ArtifactError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Unexpected error loading regression assets: {exc}")
        return

    feature_cols = list(train_df.columns)

    brands = sorted(train_df["Brand"].dropna().astype(str).unique().tolist())
    locations = sorted(train_df["Location"].dropna().astype(str).unique().tolist())
    fuel_types = sorted(train_df["Fuel_Type"].dropna().astype(str).unique().tolist())
    transmissions = sorted(train_df["Transmission"].dropna().astype(str).unique().tolist())
    owner_types = sorted(train_df["Owner_Type"].dropna().astype(str).unique().tolist())

    km_max = int(train_df["Kilometers_Driven"].max() * 2)
    mil_max = round(float(train_df["Mileage"].max() * 2), 1)
    eng_min = round(float(train_df["Engine"].min() * 0.5), 1)
    eng_max = round(float(train_df["Engine"].max() * 1.5), 1)
    pow_min = round(float(train_df["Power"].min() * 0.5), 1)
    pow_max = round(float(train_df["Power"].max() * 1.5), 1)
    seats_max = int(train_df["Seats"].max())
    age_min = int(train_df["Car_Age"].min())
    age_max = int(train_df["Car_Age"].max() * 2)

    col1, col2, col3 = st.columns(3)
    with col1:
        selected_brand = st.selectbox("Brand", options=brands, key="car_brand")
        brand_models = sorted(
            train_df.loc[train_df["Brand"].astype(str) == selected_brand, "Model"]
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
            value=int(round(float(train_df["Kilometers_Driven"].median()))),
            step=1000,
            key="car_kilometers_driven",
        )
        mileage_raw = st.number_input(
            "Mileage (0 = impute median)",
            min_value=0.0,
            max_value=mil_max,
            value=round(float(train_df["Mileage"].median()), 2),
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
            value=round(float(train_df["Engine"].median()), 1),
            step=50.0,
            format="%.1f",
            key="car_engine",
        )
        power = st.number_input(
            "Power (BHP)",
            min_value=pow_min,
            max_value=pow_max,
            value=round(float(train_df["Power"].median()), 2),
            step=5.0,
            format="%.2f",
            key="car_power",
        )
        seats_raw = st.number_input(
            "Seats (0 = impute median)",
            min_value=0,
            max_value=seats_max,
            value=int(round(float(train_df["Seats"].median()))),
            step=1,
            key="car_seats",
        )
        car_age = st.number_input(
            "Car age (years)",
            min_value=age_min,
            max_value=age_max,
            value=int(round(float(train_df["Car_Age"].median()))),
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
    except Exception as exc:
        st.error(f"Price prediction failed: {exc}")
        return

    lr_out = out["lr"]
    knn_out = out["knn"]
    stack_out = out["stacking"]

    st.divider()
    col_lr, col_knn, col_stack = st.columns(3)

    with col_lr:
        st.metric("Linear Regression", f"₹ {lr_out['price']:.2f} Lakhs", border=True)
        lr_fig = build_linear_contributions_bar(
            feature_names=lr_out["top_names"],
            contributions=lr_out["top_contribs"],
            title="Linear Regression — Top Feature Contributions",
        )
        st.plotly_chart(
            lr_fig,
            width="stretch",
            alt=f"Bar chart of Linear Regression top feature contributions predicting ₹ {lr_out['price']:.2f} Lakhs",
        )

    with col_knn:
        st.metric("KNN Regressor", f"₹ {knn_out['price']:.2f} Lakhs", border=True)
        knn_fig = build_knn_neighbors_bar(
            neighbor_prices=knn_out["neighbor_prices"],
            distances=knn_out["distances"],
            weights=knn_out["weights"],
            predicted_price=knn_out["price"],
            title=f"KNN Regressor — {knn_out['k']} Nearest Neighbors",
        )
        st.plotly_chart(
            knn_fig,
            width="stretch",
            alt=f"Bar chart of {knn_out['k']} nearest neighbor prices predicting ₹ {knn_out['price']:.2f} Lakhs",
        )

    with col_stack:
        st.metric("Stacking (LR + KNN → Ridge)", f"₹ {stack_out['price']:.2f} Lakhs", border=True)
        w_lr, w_knn = float(stack_out["meta_coefs"][0]), float(stack_out["meta_coefs"][1])
        stack_fig = build_stacking_bar(
            labels=["Base LR", "Base KNN", "Stacking (Ridge)"],
            prices=[stack_out["base_lr_price"], stack_out["base_knn_price"], stack_out["price"]],
            meta_notes=[
                f"Ridge meta-weight = {w_lr:.3f}",
                f"Ridge meta-weight = {w_knn:.3f}",
                "Final Ridge meta-learner output",
            ],
            title="Stacking — Base vs. Meta Prediction",
        )
        st.plotly_chart(
            stack_fig,
            width="stretch",
            alt=f"Bar chart comparing base LR, base KNN, and Stacking prediction of ₹ {stack_out['price']:.2f} Lakhs",
        )
