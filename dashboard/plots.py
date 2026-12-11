"""Real-time Plotly algorithm-representation figures derived from loaded model parameters."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

PALETTE = ["#2563EB", "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#059669"]
CHART_HEIGHT = 340
BASE_MARGIN = dict(l=20, r=20, t=44, b=32)


def build_linear_regression_figure(
    t_bounds: tuple[float, float],
    slope: float,
    intercept: float,
    t_cur: float,
    y_log_cur: float,
    price_cur: float,
) -> go.Figure:
    """Plot Linear Regression's exact straight line y_log = ||w||*t + b and live input point."""
    pad = max(0.25, (t_bounds[1] - t_bounds[0]) * 0.05)
    lo = min(t_bounds[0], t_cur) - pad
    hi = max(t_bounds[1], t_cur) + pad

    fig = go.Figure(
        data=[
            go.Scatter(
                x=[lo, hi],
                y=[slope * lo + intercept, slope * hi + intercept],
                mode="lines",
                name="ŷ_log = ‖w‖·t + b",
                line=dict(color="#2563EB", width=3),
                hovertemplate="t = %{x:.2f}<br>log(1+Price) = %{y:.3f}<extra></extra>",
            ),
            go.Scatter(
                x=[t_cur],
                y=[y_log_cur],
                mode="markers+text",
                name="Current input",
                text=[f"₹ {price_cur:.2f} L"],
                textposition="top center",
                marker=dict(color="#DC2626", size=12, symbol="diamond"),
                hovertemplate=(
                    f"t = {t_cur:.3f}<br>log(1+Price) = {y_log_cur:.3f}<br>"
                    f"Predicted Price = ₹ {price_cur:.2f} Lakhs<extra></extra>"
                ),
            ),
        ]
    )
    fig.add_vline(x=t_cur, line_dash="dot", line_color="#94A3B8", opacity=0.5)
    fig.add_hline(y=y_log_cur, line_dash="dot", line_color="#94A3B8", opacity=0.5)
    fig.update_layout(
        title="Linear Regression — Model Line",
        xaxis_title="Projected Feature Score (wᵀx / ‖w‖)",
        yaxis_title="log(1 + Price)",
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_knn_figure(
    x_vec: np.ndarray,
    neighbor_X: np.ndarray,
    distances: np.ndarray,
    neighbor_labels: list[str],
    query_label: str,
    title: str,
    group_by_label: bool = False,
) -> go.Figure:
    """Plot a 2D radial k-NN neighborhood preserving exact model distances from the query at (0, 0)."""
    k = len(distances)
    delta = np.asarray(neighbor_X, dtype=float) - np.asarray(x_vec, dtype=float).reshape(1, -1)

    fallback_angles = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    if k >= 2 and np.any(delta != 0):
        _, _, vt = np.linalg.svd(delta, full_matrices=False)
        basis = vt[:2].T if vt.shape[0] >= 2 else np.hstack([vt[:1].T, np.zeros((delta.shape[1], 1))])
        proj = delta @ basis
        norms = np.linalg.norm(proj, axis=1)
        angles = np.where(norms > 1e-12, np.arctan2(proj[:, 1], proj[:, 0]), fallback_angles)
    else:
        angles = fallback_angles

    dists = np.asarray(distances, dtype=float)
    nx = dists * np.cos(angles)
    ny = dists * np.sin(angles)
    radius = float(np.max(dists)) if np.max(dists) > 0 else 1.0

    theta = np.linspace(0.0, 2.0 * np.pi, 100)
    fig = go.Figure()

    # k-NN boundary circle
    fig.add_trace(
        go.Scatter(
            x=radius * np.cos(theta),
            y=radius * np.sin(theta),
            mode="lines",
            name=f"k={k} radius ({radius:.2f})",
            line=dict(color="#94A3B8", dash="dash", width=1.5),
            hoverinfo="skip",
        )
    )

    # Rays from query (0, 0) to each neighbor
    ray_x: list[float | None] = []
    ray_y: list[float | None] = []
    for x_i, y_i in zip(nx, ny):
        ray_x.extend([0.0, float(x_i), None])
        ray_y.extend([0.0, float(y_i), None])
    fig.add_trace(
        go.Scatter(
            x=ray_x,
            y=ray_y,
            mode="lines",
            line=dict(color="#CBD5E1", width=1.2),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    if group_by_label:
        unique_labels = sorted(set(neighbor_labels))
        for idx, lbl in enumerate(unique_labels):
            mask = [i for i, cur in enumerate(neighbor_labels) if cur == lbl]
            fig.add_trace(
                go.Scatter(
                    x=nx[mask],
                    y=ny[mask],
                    mode="markers",
                    name=lbl,
                    marker=dict(size=10, color=PALETTE[idx % len(PALETTE)]),
                    customdata=dists[mask],
                    hovertemplate=f"{lbl}<br>Distance = %{{customdata:.3f}}<extra></extra>",
                )
            )
    else:
        fig.add_trace(
            go.Scatter(
                x=nx,
                y=ny,
                mode="markers+text",
                name=f"{k} nearest neighbors",
                text=neighbor_labels,
                textposition="top center",
                marker=dict(size=10, color="#0D9488"),
                customdata=dists,
                hovertemplate="%{text}<br>Distance = %{customdata:.3f}<extra></extra>",
            )
        )

    # Query point at center
    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[0.0],
            mode="markers+text",
            name="Query input",
            text=[query_label],
            textposition="bottom center",
            marker=dict(color="#DC2626", size=14, symbol="star"),
            hovertemplate=f"Query input<br>Prediction: {query_label}<extra></extra>",
        )
    )

    lim = radius * 1.3
    fig.update_layout(
        title=title,
        xaxis=dict(title="Distance Space (Axis 1)", range=[-lim, lim], zeroline=False),
        yaxis=dict(title="Distance Space (Axis 2)", range=[-lim, lim], scaleanchor="x", scaleratio=1, zeroline=False),
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_sigmoid_figure(
    classes: list[str],
    logits: np.ndarray,
    pred_label: str,
    title: str,
) -> go.Figure:
    """Plot Logistic Regression's sigmoid curve σ(z) = 1 / (1 + e^-z) with live class logits."""
    z_vals = np.asarray(logits, dtype=float)
    sig_vals = 1.0 / (1.0 + np.exp(-np.clip(z_vals, -500.0, 500.0)))

    z_bound = max(5.0, float(np.max(np.abs(z_vals))) + 1.0)
    z_grid = np.linspace(-z_bound, z_bound, 200)
    sig_grid = 1.0 / (1.0 + np.exp(-z_grid))

    other_idx = [i for i, c in enumerate(classes) if c != pred_label]
    win_idx = [i for i, c in enumerate(classes) if c == pred_label]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=z_grid,
            y=sig_grid,
            mode="lines",
            name="σ(z) = 1 / (1 + e⁻ᶻ)",
            line=dict(color="#2563EB", width=2.8),
            hoverinfo="skip",
        )
    )

    if other_idx:
        fig.add_trace(
            go.Scatter(
                x=z_vals[other_idx],
                y=sig_vals[other_idx],
                mode="markers+text",
                name="Other classes",
                text=[classes[i] for i in other_idx],
                textposition="bottom right",
                marker=dict(color="#64748B", size=8, symbol="circle"),
                hovertemplate="%{text}<br>z = %{x:.3f}<br>σ(z) = %{y:.3f}<extra></extra>",
            )
        )

    if win_idx:
        fig.add_trace(
            go.Scatter(
                x=z_vals[win_idx],
                y=sig_vals[win_idx],
                mode="markers+text",
                name="Predicted",
                text=[classes[i] for i in win_idx],
                textposition="top left",
                marker=dict(color="#DC2626", size=13, symbol="diamond"),
                hovertemplate="%{text} (Predicted)<br>z = %{x:.3f}<br>σ(z) = %{y:.3f}<extra></extra>",
            )
        )

    fig.add_vline(x=0.0, line_dash="dash", line_color="#94A3B8", opacity=0.6)
    fig.add_hline(y=0.5, line_dash="dash", line_color="#94A3B8", opacity=0.6)
    fig.update_layout(
        title=title,
        xaxis_title="Linear Score z = wᵀx + b",
        yaxis=dict(title="Sigmoid σ(z)", range=[-0.05, 1.08]),
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_kmeans_figure(
    scaled_vec: np.ndarray,
    centers: np.ndarray,
    mapping: dict[int, int],
    classes: list[str],
    assigned_cluster: int,
    cluster_dists: np.ndarray,
    title: str,
) -> go.Figure:
    """Plot KMeans cluster centroids (2D SVD projection) and the live input's nearest-centroid link."""
    centers_arr = np.asarray(centers, dtype=float)
    mean_c = centers_arr.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centers_arr - mean_c, full_matrices=False)
    basis = vt[:2].T
    centers_2d = (centers_arr - mean_c) @ basis
    point_2d = ((np.asarray(scaled_vec, dtype=float).reshape(1, -1) - mean_c) @ basis)[0]

    mapped_labels = [classes[int(mapping[c])] for c in range(len(centers_arr))]
    fig = go.Figure()

    for idx, cls_name in enumerate(classes):
        c_indices = [c for c, lbl in enumerate(mapped_labels) if lbl == cls_name]
        if not c_indices:
            continue
        fig.add_trace(
            go.Scatter(
                x=centers_2d[c_indices, 0],
                y=centers_2d[c_indices, 1],
                mode="markers+text",
                name=cls_name,
                text=[f"C{c}" for c in c_indices],
                textposition="top center",
                marker=dict(size=11, symbol="x", color=PALETTE[idx % len(PALETTE)]),
                customdata=cluster_dists[c_indices],
                hovertemplate=f"Cluster %{{text}} → {cls_name}<br>Distance = %{{customdata:.2f}}<extra></extra>",
            )
        )

    # Nearest centroid assignment ray
    nearest_xy = centers_2d[assigned_cluster]
    fig.add_trace(
        go.Scatter(
            x=[float(point_2d[0]), float(nearest_xy[0])],
            y=[float(point_2d[1]), float(nearest_xy[1])],
            mode="lines",
            name=f"Nearest: C{assigned_cluster}",
            line=dict(color="#DC2626", dash="dash", width=2.5),
            hoverinfo="skip",
        )
    )

    # Uploaded image point
    fig.add_trace(
        go.Scatter(
            x=[float(point_2d[0])],
            y=[float(point_2d[1])],
            mode="markers",
            name="Input image",
            marker=dict(color="#DC2626", size=14, symbol="star"),
            hovertemplate=(
                f"Input image<br>Assigned: C{assigned_cluster} "
                f"({mapped_labels[assigned_cluster]})<br>"
                f"Distance = {cluster_dists[assigned_cluster]:.2f}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title="Centroid Space (Axis 1)",
        yaxis_title="Centroid Space (Axis 2)",
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def build_svm_figure(
    classes: list[str],
    scores: np.ndarray,
    pred_label: str,
    title: str,
) -> go.Figure:
    """Plot Linear SVM hyperplane (wᵀx + b = 0), ±1 margin boundaries, and signed margins."""
    vals = np.asarray(scores, dtype=float)
    order = np.argsort(vals)
    ordered_classes = [classes[i] for i in order]
    ordered_scores = vals[order]

    x_bound = max(2.0, float(np.max(np.abs(ordered_scores))) + 0.5)
    fig = go.Figure()

    # Shaded margin street [-1, +1]
    fig.add_vrect(x0=-1.0, x1=1.0, fillcolor="#94A3B8", opacity=0.12, line_width=0)
    fig.add_vline(x=-1.0, line_dash="dash", line_color="#64748B", opacity=0.7)
    fig.add_vline(x=0.0, line_color="#0F172A", line_width=2.5)
    fig.add_vline(x=1.0, line_dash="dash", line_color="#64748B", opacity=0.7)

    # Perpendicular margin segments from hyperplane x=0
    seg_x: list[float | None] = []
    seg_y: list[str | None] = []
    for cls_name, sc in zip(ordered_classes, ordered_scores):
        seg_x.extend([0.0, float(sc), None])
        seg_y.extend([cls_name, cls_name, None])
    fig.add_trace(
        go.Scatter(
            x=seg_x,
            y=seg_y,
            mode="lines",
            line=dict(color="#94A3B8", width=2),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    other_mask = [i for i, c in enumerate(ordered_classes) if c != pred_label]
    win_mask = [i for i, c in enumerate(ordered_classes) if c == pred_label]

    if other_mask:
        fig.add_trace(
            go.Scatter(
                x=[float(ordered_scores[i]) for i in other_mask],
                y=[ordered_classes[i] for i in other_mask],
                mode="markers",
                name="Other hyperplanes",
                marker=dict(color="#0D9488", size=9, symbol="circle"),
                hovertemplate="%{y}<br>wᵀx + b = %{x:.3f}<extra></extra>",
            )
        )

    if win_mask:
        fig.add_trace(
            go.Scatter(
                x=[float(ordered_scores[i]) for i in win_mask],
                y=[ordered_classes[i] for i in win_mask],
                mode="markers+text",
                name="Predicted (+ side)",
                text=[f"{ordered_scores[i]:+.2f}" for i in win_mask],
                textposition="middle right",
                marker=dict(color="#DC2626", size=13, symbol="diamond"),
                hovertemplate="%{y} (Predicted)<br>wᵀx + b = %{x:.3f}<extra></extra>",
            )
        )

    fig.update_layout(
        title=title,
        xaxis=dict(title="Signed Margin wᵀx + b  (Hyperplane = 0, Margin = ±1)", range=[-x_bound, x_bound]),
        yaxis_title="OVR Hyperplane",
        height=CHART_HEIGHT,
        margin=BASE_MARGIN,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
