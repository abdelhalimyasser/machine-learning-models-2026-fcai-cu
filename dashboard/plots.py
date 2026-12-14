"""Real-time Plotly bar charts visualizing each loaded ML algorithm's live prediction."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

PRIMARY_COLOR = "#2563EB"
HIGHLIGHT_COLOR = "#0D9488"
NEGATIVE_COLOR = "#DC2626"
MUTED_COLOR = "#94A3B8"
CHART_HEIGHT = 340
BASE_MARGIN = dict(l=20, r=20, t=44, b=36)


def build_linear_contributions_bar(
    feature_names: list[str],
    contributions: np.ndarray,
    title: str = "Linear Regression — Top Feature Contributions",
) -> go.Figure:
    """Horizontal bar chart of the largest live feature contributions (w_i * x_i) to log(1 + Price)."""
    vals = np.asarray(contributions, dtype=float)
    order = np.argsort(np.abs(vals))
    ordered_names = [feature_names[i] for i in order]
    ordered_vals = vals[order]

    colors = [PRIMARY_COLOR if v >= 0 else NEGATIVE_COLOR for v in ordered_vals]
    text_labels = [f"{v:+.3f}" for v in ordered_vals]

    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered_vals,
                y=ordered_names,
                orientation="h",
                marker_color=colors,
                text=text_labels,
                textposition="outside",
                hovertemplate="%{y}<br>Contribution (w·x) = %{x:+.4f}<extra></extra>",
            )
        ]
    )
    fig.add_vline(x=0.0, line_color="#64748B", line_width=1.2)
    fig.update_layout(
        title=title,
        xaxis_title="Contribution to log(1 + Price)",
        yaxis_title=None,
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        showlegend=False,
    )
    return fig


def build_knn_neighbors_bar(
    neighbor_prices: np.ndarray,
    distances: np.ndarray,
    weights: np.ndarray,
    predicted_price: float,
    title: str,
) -> go.Figure:
    """Bar chart of the k nearest training neighbors' prices (₹ Lakhs) with distance and weight details."""
    prices = np.asarray(neighbor_prices, dtype=float)
    dists = np.asarray(distances, dtype=float)
    wts = np.asarray(weights, dtype=float) * 100.0
    labels = [f"N{i + 1}" for i in range(len(prices))]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=prices,
                marker_color=HIGHLIGHT_COLOR,
                text=[f"₹ {p:.1f}L" for p in prices],
                textposition="outside",
                customdata=np.column_stack([dists, wts]),
                hovertemplate=(
                    "Neighbor %{x}<br>"
                    "Price = ₹ %{y:.2f} Lakhs<br>"
                    "Manhattan Distance = %{customdata[0]:.3f}<br>"
                    "Vote Weight = %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    fig.add_hline(
        y=predicted_price,
        line_dash="dash",
        line_color=NEGATIVE_COLOR,
        annotation_text=f"Pred: ₹ {predicted_price:.2f} L",
        annotation_position="top right",
    )
    fig.update_layout(
        title=title,
        xaxis_title="Nearest Neighbors (ordered by distance)",
        yaxis_title="Price (₹ Lakhs)",
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        showlegend=False,
    )
    return fig


def build_stacking_bar(
    labels: list[str],
    prices: list[float],
    meta_notes: list[str],
    title: str = "Stacking — Base vs. Meta Prediction",
) -> go.Figure:
    """Bar chart comparing base estimator predictions (LR, KNN) and final Ridge meta-prediction."""
    colors = [MUTED_COLOR] * (len(labels) - 1) + [PRIMARY_COLOR]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=prices,
                marker_color=colors,
                text=[f"₹ {p:.2f} L" for p in prices],
                textposition="outside",
                customdata=meta_notes,
                hovertemplate="%{x}<br>Predicted Price = ₹ %{y:.2f} Lakhs<br>%{customdata}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title=None,
        yaxis_title="Predicted Price (₹ Lakhs)",
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        showlegend=False,
    )
    return fig


def build_class_scores_bar(
    classes: list[str],
    scores: np.ndarray,
    pred_label: str,
    title: str,
    x_title: str,
    as_percent: bool = False,
) -> go.Figure:
    """Horizontal bar chart of per-class live probabilities or decision scores."""
    vals = np.asarray(scores, dtype=float)
    display_vals = vals * 100.0 if as_percent else vals
    order = np.argsort(display_vals)
    ordered_classes = [classes[i] for i in order]
    ordered_vals = display_vals[order]

    colors = [
        PRIMARY_COLOR if cls == pred_label else (NEGATIVE_COLOR if (not as_percent and v < 0) else MUTED_COLOR)
        for cls, v in zip(ordered_classes, ordered_vals)
    ]
    text_labels = [f"{v:.1f}%" for v in ordered_vals] if as_percent else [f"{v:+.2f}" for v in ordered_vals]
    hover_tpl = (
        "%{y}<br>Score = %{x:.2f}%<extra></extra>"
        if as_percent
        else "%{y}<br>Decision Score = %{x:+.3f}<extra></extra>"
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered_vals,
                y=ordered_classes,
                orientation="h",
                marker_color=colors,
                text=text_labels,
                textposition="outside",
                hovertemplate=hover_tpl,
            )
        ]
    )
    if not as_percent:
        fig.add_vline(x=0.0, line_color="#64748B", line_width=1.2)
        xaxis_cfg: dict[str, object] = {"title": x_title}
    else:
        xaxis_cfg = {"title": x_title, "range": [0, max(105.0, float(np.max(ordered_vals)) * 1.15)]}

    fig.update_layout(
        title=title,
        xaxis=xaxis_cfg,
        yaxis_title=None,
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        showlegend=False,
    )
    return fig


def build_kmeans_distance_bar(
    classes: list[str],
    min_distances: list[float],
    nearest_clusters: list[int],
    pred_label: str,
    title: str,
) -> go.Figure:
    """Horizontal bar chart of Euclidean distance to each class's closest KMeans cluster centroid (lower = closer)."""
    dists = np.asarray(min_distances, dtype=float)
    order = np.argsort(dists)[::-1]
    ordered_labels = [f"{classes[i]} (C{nearest_clusters[i]})" for i in order]
    ordered_classes = [classes[i] for i in order]
    ordered_dists = dists[order]

    colors = [HIGHLIGHT_COLOR if cls == pred_label else MUTED_COLOR for cls in ordered_classes]

    fig = go.Figure(
        data=[
            go.Bar(
                x=ordered_dists,
                y=ordered_labels,
                orientation="h",
                marker_color=colors,
                text=[f"{d:.2f}" for d in ordered_dists],
                textposition="outside",
                hovertemplate="%{y}<br>Centroid Distance = %{x:.3f} (lower is closer)<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="Euclidean Distance to Nearest Centroid (lower = closer)",
        yaxis_title=None,
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        showlegend=False,
    )
    return fig
