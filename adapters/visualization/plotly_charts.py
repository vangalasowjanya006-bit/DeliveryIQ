"""Plotly visualization adapter for DeliveryIQ.

Pure Plotly functions — no Streamlit imports. Each function accepts data
and returns a go.Figure styled for the crisp light analytics SaaS theme.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from adapters.visualization.labels import (
    ACCENT_COLOR,
    BORDER_COLOR,
    GOLD_COLOR,
    GRID_COLOR,
    HIGH_COLOR,
    LOW_COLOR,
    MEDIUM_COLORS,
    NAVY_SURFACE,
    SLATE_COLOR,
    TEXT_COLOR,
    feature_label,
    risk_color,
)
from domain.models import ErrorAnalysisResult, ThresholdAnalysisResult


def _base_layout(**overrides: Any) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Inter, system-ui, sans-serif", "color": TEXT_COLOR, "size": 12},
        "xaxis": {"gridcolor": GRID_COLOR, "linecolor": BORDER_COLOR, "zeroline": False},
        "yaxis": {"gridcolor": GRID_COLOR, "linecolor": BORDER_COLOR, "zeroline": False},
        "hoverlabel": {
            "bgcolor": "#FFFFFF",
            "bordercolor": BORDER_COLOR,
            "font": {"color": TEXT_COLOR, "size": 12},
        },
    }
    layout.update(overrides)
    return layout


def risk_gauge(probability: float, threshold: float = 0.35) -> go.Figure:
    """Semicircle gauge indicator for late delivery risk probability."""
    pct = round(probability * 100, 1)

    if probability >= 0.70:
        bar_color = HIGH_COLOR
        risk_label = "HIGH RISK"
    elif probability >= 0.40:
        bar_color = MEDIUM_COLORS[0]
        risk_label = "MEDIUM RISK"
    else:
        bar_color = LOW_COLOR
        risk_label = "LOW RISK"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            title={"text": ""},
            number={"suffix": "%", "font": {"size": 32, "color": TEXT_COLOR}},
            domain={"x": [0.0, 1.0], "y": [0.14, 0.78]},
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": SLATE_COLOR,
                    "tickfont": {"color": SLATE_COLOR},
                },
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": NAVY_SURFACE,
                "borderwidth": 1,
                "bordercolor": BORDER_COLOR,
                "steps": [
                    {"range": [0, 40], "color": "rgba(21, 128, 61, 0.11)"},
                    {"range": [40, 70], "color": "rgba(180, 83, 9, 0.12)"},
                    {"range": [70, 100], "color": "rgba(185, 28, 28, 0.12)"},
                ],
                "threshold": {
                    "line": {"color": TEXT_COLOR, "width": 2.5},
                    "thickness": 0.85,
                    "value": round(threshold * 100, 1),
                },
            },
        )
    )
    fig.add_annotation(
        x=0.5,
        y=0.98,
        text=f"<b>Late delivery probability</b>",
        showarrow=False,
        font={"size": 14.5, "color": TEXT_COLOR},
        xref="paper",
        yref="paper",
    )
    fig.add_annotation(
        x=0.5,
        y=0.88,
        text=f"<b>{risk_label}</b>",
        showarrow=False,
        font={"size": 12, "color": bar_color},
        xref="paper",
        yref="paper",
    )
    fig.add_annotation(
        x=0.5,
        y=0.02,
        text=f"Reference line = decision threshold ({threshold:.0%})",
        showarrow=False,
        font={"size": 11, "color": SLATE_COLOR},
        xref="paper",
        yref="paper",
    )
    fig.update_layout(
        **_base_layout(margin={"t": 20, "b": 16, "l": 24, "r": 24}, height=300)
    )
    return fig


def confusion_matrix_heatmap(cm: tuple[tuple[int, ...], ...]) -> go.Figure:
    """Annotated heatmap for a 2x2 confusion matrix."""
    labels = ["On-Time", "Late"]
    z = [[cm[i][j] for j in range(len(cm[i]))] for i in range(len(cm))]
    total = max(1, sum(sum(r) for r in z))
    text = [
        [f"{cm[i][j]:,}<br>({cm[i][j] / total:.1%})" for j in range(len(cm[i]))]
        for i in range(len(cm))
    ]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont={"size": 13, "color": TEXT_COLOR},
            colorscale=[[0.0, "#F8FAFC"], [0.5, "#E0E7FF"], [1.0, "#A5B4FC"]],
            showscale=False,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Predicted class",
            yaxis_title="Actual class",
            margin={"t": 20, "b": 55, "l": 95, "r": 20},
            height=290,
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def shap_waterfall(
    shap_values: dict[str, float],
    expected_value: float,
    *,
    top_n: int = 10,
) -> go.Figure:
    """True additive SHAP waterfall chart: base value -> contributions -> output."""
    if not shap_values:
        fig = go.Figure()
        fig.update_layout(**_base_layout(title="No factors to show", height=240))
        return fig

    sorted_items = sorted(shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_items = sorted_items[:top_n]
    residual = sum(v for _, v in sorted_items[top_n:])
    total_output = expected_value + sum(shap_values.values())

    x_labels: list[str] = ["Base value"]
    y_vals: list[float] = [expected_value]
    measures: list[str] = ["absolute"]
    texts: list[str] = [f"{expected_value:+.3f}"]

    for feat, val in top_items:
        x_labels.append(feature_label(feat))
        y_vals.append(val)
        measures.append("relative")
        texts.append(f"{val:+.3f}")

    if abs(residual) > 1e-4:
        x_labels.append(f"Other ({len(sorted_items) - top_n} features)")
        y_vals.append(residual)
        measures.append("relative")
        texts.append(f"{residual:+.3f}")

    x_labels.append("Model output (log-odds)")
    y_vals.append(total_output)
    measures.append("total")
    texts.append(f"{total_output:+.3f}")

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=x_labels,
            x=y_vals,
            text=texts,
            textposition="outside",
            textfont={"size": 11, "color": TEXT_COLOR},
            connector={"line": {"color": BORDER_COLOR, "width": 1}},
            increasing={"marker": {"color": HIGH_COLOR}},
            decreasing={"marker": {"color": ACCENT_COLOR}},
            totals={"marker": {"color": GOLD_COLOR}},
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Model output (log-odds scale; right pushes toward late)",
            yaxis={"autorange": "reversed", "showgrid": False},
            margin={"t": 18, "b": 52, "l": 185, "r": 64},
            height=max(300, len(x_labels) * 29 + 70),
        )
    )
    return fig


def shap_importance_bar(importances: dict[str, float], top_n: int = 15) -> go.Figure:
    """Sorted horizontal bar of global SHAP feature importance."""
    filtered = {k: v for k, v in importances.items() if abs(v) >= 0.002}
    if not filtered:
        filtered = importances
    sorted_items = sorted(filtered.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    sorted_items = list(reversed(sorted_items))
    features = [feature_label(item[0]) for item in sorted_items]
    values = [item[1] for item in sorted_items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=ACCENT_COLOR,
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
            textfont={"size": 11, "color": SLATE_COLOR},
            hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.4f}<extra></extra>",
        )
    )
    max_v = max(values) if values else 1.0
    fig.update_layout(
        **_base_layout(
            xaxis_title="Mean |SHAP| value (impact on log-odds)",
            xaxis={"range": [0, max_v * 1.18], "gridcolor": GRID_COLOR},
            yaxis={"showgrid": False},
            margin={"t": 16, "b": 52, "l": 195, "r": 40},
            height=max(240, len(features) * 26 + 75),
        )
    )
    return fig


def shap_summary_beeswarm(
    shap_values: np.ndarray,
    X_encoded: np.ndarray,
    feature_names: Sequence[str],
    top_n: int = 12,
    seed: int = 42,
) -> go.Figure:
    """Strip/beeswarm-style SHAP summary plot colored by normalized feature value."""
    sv = np.asarray(shap_values, dtype=float)
    X = np.asarray(X_encoded, dtype=float)
    if sv.size == 0 or len(feature_names) == 0:
        fig = go.Figure()
        fig.update_layout(**_base_layout(title="No SHAP values available", height=260))
        return fig

    mean_abs = np.abs(sv).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_n]
    rng = np.random.default_rng(seed)

    # Subsample points if huge for snappy interactivity
    n_samples = sv.shape[0]
    if n_samples > 400:
        sample_idx = rng.choice(n_samples, size=400, replace=False)
        sv = sv[sample_idx]
        X = X[sample_idx]

    fig = go.Figure()
    for rank, col_idx in enumerate(reversed(top_idx)):
        vals = sv[:, col_idx]
        feat_vals = X[:, col_idx]
        f_min, f_max = float(np.nanmin(feat_vals)), float(np.nanmax(feat_vals))
        norm = (feat_vals - f_min) / (f_max - f_min) if f_max > f_min else np.zeros_like(feat_vals)
        jitter = rng.uniform(-0.24, 0.24, size=len(vals))
        label = feature_label(feature_names[col_idx])

        fig.add_trace(
            go.Scatter(
                x=vals,
                y=np.full_like(vals, rank, dtype=float) + jitter,
                mode="markers",
                showlegend=False,
                marker={
                    "color": norm,
                    "colorscale": [[0.0, ACCENT_COLOR], [0.5, GOLD_COLOR], [1.0, HIGH_COLOR]],
                    "cmin": 0.0,
                    "cmax": 1.0,
                    "size": 5,
                    "opacity": 0.72,
                    "showscale": rank == len(top_idx) - 1,
                    "colorbar": {
                        "title": {"text": "Feature<br>value", "font": {"color": SLATE_COLOR, "size": 11}},
                        "tickvals": [0.0, 1.0],
                        "ticktext": ["Low", "High"],
                        "tickfont": {"color": SLATE_COLOR, "size": 10},
                        "thickness": 10,
                        "len": 0.65,
                    }
                    if rank == len(top_idx) - 1
                    else None,
                },
                customdata=feat_vals,
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "SHAP: %{x:+.4f}<br>"
                    "Scaled value: %{customdata:.2f}<extra></extra>"
                ),
            )
        )

    tick_labels = [feature_label(feature_names[i]) for i in reversed(top_idx)]
    fig.add_vline(x=0, line_color=SLATE_COLOR, line_dash="dash", line_width=1)
    fig.update_layout(
        **_base_layout(
            xaxis_title="SHAP value (impact on late-delivery log-odds)",
            yaxis={
                "tickvals": list(range(len(tick_labels))),
                "ticktext": tick_labels,
                "gridcolor": GRID_COLOR,
            },
            margin={"t": 18, "b": 52, "l": 195, "r": 60},
            height=max(320, len(tick_labels) * 30 + 70),
        )
    )
    return fig


def shap_dependence_scatter(
    feature_name: str,
    feature_values: list[float],
    shap_values: list[float],
) -> go.Figure:
    """Scatter plot of feature value vs SHAP value with color scale."""
    label = feature_label(feature_name)
    fig = go.Figure(
        go.Scatter(
            x=feature_values,
            y=shap_values,
            mode="markers",
            marker={
                "color": shap_values,
                "colorscale": [[0.0, ACCENT_COLOR], [0.5, GOLD_COLOR], [1.0, HIGH_COLOR]],
                "showscale": True,
                "colorbar": {
                    "title": {"text": "SHAP", "font": {"color": SLATE_COLOR}},
                    "tickfont": {"color": SLATE_COLOR},
                    "thickness": 10,
                },
                "opacity": 0.72,
                "size": 6,
            },
            hovertemplate=f"<b>{label}</b>: %{{x:.3f}}<br>SHAP: %{{y:+.4f}}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color=SLATE_COLOR, line_dash="dot", line_width=1)
    fig.update_layout(
        **_base_layout(
            xaxis_title=f"{label} (scaled feature value)",
            yaxis_title="SHAP contribution (log-odds)",
            margin={"t": 20, "b": 48, "l": 60, "r": 30},
            height=340,
        )
    )
    return fig


def cluster_scatter_2d(
    X_pca: np.ndarray,
    labels: np.ndarray,
    cohort_labels: dict[int, str] | None = None,
    color_map: dict[int, str] | None = None,
) -> go.Figure:
    """PCA scatter plot with one trace per cluster."""
    fig = go.Figure()
    unique_clusters = sorted(set(labels.tolist()))

    colors = [
        ACCENT_COLOR,
        HIGH_COLOR,
        LOW_COLOR,
        MEDIUM_COLORS[0],
        GOLD_COLOR,
        "#0F766E",
        "#6D28D9",
        "#475569",
    ]

    for i, cluster_id in enumerate(unique_clusters):
        mask = labels == cluster_id
        x_vals = X_pca[mask, 0].tolist()
        y_vals = X_pca[mask, 1].tolist()
        name = (
            cohort_labels.get(int(cluster_id), f"Cluster {cluster_id}")
            if cohort_labels is not None
            else f"Cluster {cluster_id}"
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="markers",
                name=name,
                marker={
                    "color": (color_map or {}).get(
                        int(cluster_id), colors[i % len(colors)]
                    ),
                    "size": 6,
                    "opacity": 0.72,
                },
                hovertemplate=f"<b>{name}</b><br>PC1: %{{x:.2f}}, PC2: %{{y:.2f}}<extra></extra>",
            )
        )

    fig.update_layout(
        **_base_layout(
            xaxis_title="Principal component 1",
            yaxis_title="Principal component 2",
            legend={
                "orientation": "h",
                "yanchor": "top",
                "y": -0.2,
                "font": {"size": 11, "color": TEXT_COLOR},
            },
            margin={"t": 16, "b": 60, "l": 55, "r": 16},
            height=430,
        )
    )
    return fig


def shipping_mode_bar(data: dict[str, float]) -> go.Figure:
    """Horizontal bar of late delivery rate by shipping mode, color-coded."""
    sorted_items = sorted(data.items(), key=lambda kv: kv[1])
    modes = [item[0] for item in sorted_items]
    rates = [item[1] for item in sorted_items]
    colors = [
        HIGH_COLOR if r >= 0.70 else (MEDIUM_COLORS[0] if r >= 0.40 else LOW_COLOR)
        for r in rates
    ]

    fig = go.Figure(
        go.Bar(
            x=rates,
            y=modes,
            orientation="h",
            marker_color=colors,
            text=[f"{r:.1%}" for r in rates],
            textposition="outside",
            textfont={"color": TEXT_COLOR, "size": 12},
            hovertemplate="<b>%{y}</b><br>Late rate: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Late delivery rate",
            xaxis={"tickformat": ".0%", "range": [0, 1.15], "gridcolor": GRID_COLOR},
            yaxis={"showgrid": False},
            margin={"t": 16, "b": 48, "l": 130, "r": 45},
            height=max(220, len(modes) * 44 + 70),
        )
    )
    return fig


def late_rate_by_region_bar(
    data: dict[str, float], overall_rate: float | None = None
) -> go.Figure:
    """Horizontal bars of late rate by region, sorted, with average line."""
    sorted_items = sorted(data.items(), key=lambda kv: kv[1], reverse=True)
    regions = [" ".join(item[0].split()) for item in sorted_items]
    rates = [item[1] for item in sorted_items]

    fig = go.Figure(
        go.Bar(
            x=rates,
            y=regions,
            orientation="h",
            marker_color=ACCENT_COLOR,
            text=[f"{r:.1%}" for r in rates],
            textposition="outside",
            textfont={"color": SLATE_COLOR, "size": 10},
            hovertemplate="<b>%{y}</b><br>Late rate: %{x:.1%}<extra></extra>",
        )
    )
    if overall_rate is not None:
        fig.add_vline(
            x=overall_rate,
            line_dash="dash",
            line_color=GOLD_COLOR,
            annotation_text=f"Overall {overall_rate:.1%}",
            annotation_position="top",
            annotation_font={"color": GOLD_COLOR, "size": 11},
        )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Share of orders delivered late",
            xaxis={
                "range": [0, max(0.75, max(rates) * 1.18 if rates else 1.0)],
                "tickformat": ".0%",
                "gridcolor": GRID_COLOR,
            },
            yaxis={"autorange": "reversed", "showgrid": False},
            margin={"t": 44, "b": 52, "l": 145, "r": 40},
            height=max(280, len(regions) * 24 + 90),
        )
    )
    return fig


def delivery_outcome_donut(on_time: int, late: int) -> go.Figure:
    """Clean donut chart comparing late vs on-time deliveries."""
    fig = go.Figure(
        go.Pie(
            labels=["Late", "On-Time"],
            values=[late, on_time],
            hole=0.60,
            marker={"colors": [HIGH_COLOR, LOW_COLOR], "line": {"color": NAVY_SURFACE, "width": 2}},
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            textfont={"color": "#FFFFFF", "size": 12},
            hovertemplate="<b>%{label}</b><br>%{value:,} orders (%{percent})<extra></extra>",
        )
    )
    total = late + on_time
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:10px;color:{SLATE_COLOR}'>orders</span>",
        showarrow=False,
        font={"size": 16, "color": TEXT_COLOR},
    )
    fig.update_layout(
        **_base_layout(
            showlegend=True,
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -0.06,
                "font": {"size": 12, "color": TEXT_COLOR},
            },
            margin={"t": 8, "b": 34, "l": 12, "r": 12},
            height=280,
        )
    )
    return fig


def risk_distribution_bar(category_counts: Mapping[str, int]) -> go.Figure:
    """Bar chart showing order counts across risk categories."""
    order = ["Low Risk", "Medium Risk", "High Risk", "Critical Risk"]
    cats = [c for c in order if c in category_counts] + [
        c for c in category_counts if c not in order
    ]
    counts = [category_counts[c] for c in cats]
    colors = [risk_color(c) for c in cats]

    fig = go.Figure(
        go.Bar(
            x=cats,
            y=counts,
            marker_color=colors,
            text=[f"{v:,}" for v in counts],
            textposition="outside",
            textfont={"color": TEXT_COLOR, "size": 12},
            hovertemplate="<b>%{x}</b><br>%{y:,} orders<extra></extra>",
        )
    )
    max_y = max(counts) if counts else 1
    fig.update_layout(
        **_base_layout(
            yaxis_title="Orders",
            yaxis={"range": [0, max_y * 1.18], "gridcolor": GRID_COLOR},
            xaxis={"showgrid": False},
            margin={"t": 16, "b": 38, "l": 50, "r": 16},
            height=265,
        )
    )
    return fig


def roc_curve_chart(curves: Mapping[str, dict[str, Any]]) -> go.Figure:
    """Compare ROC curves for multiple models."""
    palette = [ACCENT_COLOR, GOLD_COLOR, "#0F766E"]
    fig = go.Figure()
    for i, (name, data) in enumerate(curves.items()):
        fig.add_trace(
            go.Scatter(
                x=data["fpr"],
                y=data["tpr"],
                mode="lines",
                name=f"{name} (AUC = {data['roc_auc']:.3f})",
                line={"color": palette[i % len(palette)], "width": 2.4},
                hovertemplate=f"{name}<br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (AUC = 0.500)",
            line={"color": SLATE_COLOR, "width": 1.2, "dash": "dash"},
        )
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate (Recall)",
            legend={"orientation": "h", "y": -0.22, "font": {"size": 11}},
            margin={"t": 16, "b": 64, "l": 56, "r": 16},
            height=330,
        )
    )
    return fig


def pr_curve_chart(
    curves: Mapping[str, dict[str, Any]], baseline_rate: float = 0.55
) -> go.Figure:
    """Compare Precision-Recall curves for multiple models."""
    palette = [ACCENT_COLOR, GOLD_COLOR, "#0F766E"]
    fig = go.Figure()
    for i, (name, data) in enumerate(curves.items()):
        fig.add_trace(
            go.Scatter(
                x=data["recall"],
                y=data["precision"],
                mode="lines",
                name=f"{name} (PR-AUC = {data['pr_auc']:.3f})",
                line={"color": palette[i % len(palette)], "width": 2.4},
                hovertemplate=f"{name}<br>Recall: %{{x:.3f}}<br>Precision: %{{y:.3f}}<extra></extra>",
            )
        )
    fig.add_hline(
        y=baseline_rate,
        line_dash="dash",
        line_color=SLATE_COLOR,
        annotation_text=f"Base rate ({baseline_rate:.1%})",
        annotation_position="bottom right",
        annotation_font={"color": SLATE_COLOR, "size": 10},
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Recall",
            yaxis_title="Precision",
            yaxis={"range": [0, 1.05], "gridcolor": GRID_COLOR},
            legend={"orientation": "h", "y": -0.22, "font": {"size": 11}},
            margin={"t": 16, "b": 64, "l": 56, "r": 16},
            height=330,
        )
    )
    return fig


def threshold_tradeoff_chart(
    analysis: ThresholdAnalysisResult,
    selected_threshold: float,
) -> go.Figure:
    """Precision, recall, F1, and flag rate across candidate thresholds."""
    ts = [p.threshold for p in analysis.points]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=[p.f1 for p in analysis.points],
            mode="lines+markers",
            name="F1-score",
            line={"color": ACCENT_COLOR, "width": 2.6},
            marker={"size": 5},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=[p.precision for p in analysis.points],
            mode="lines+markers",
            name="Precision",
            line={"color": GOLD_COLOR, "width": 2.1},
            marker={"size": 4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=[p.recall for p in analysis.points],
            mode="lines+markers",
            name="Recall",
            line={"color": HIGH_COLOR, "width": 2.1},
            marker={"size": 4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=[p.flag_rate for p in analysis.points],
            mode="lines",
            name="Flag rate",
            line={"color": SLATE_COLOR, "width": 1.6, "dash": "dot"},
        )
    )
    fig.add_vline(
        x=analysis.recommended_threshold,
        line_dash="dash",
        line_color=LOW_COLOR,
        annotation_text=f"Recommended ({analysis.recommended_threshold:.2f})",
        annotation_position="top",
        annotation_font={"color": LOW_COLOR, "size": 10},
    )
    fig.add_vline(
        x=selected_threshold,
        line_color=GOLD_COLOR,
        line_width=2,
        annotation_text=f"Selected ({selected_threshold:.2f})",
        annotation_position="bottom",
        annotation_font={"color": GOLD_COLOR, "size": 10},
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Classification threshold",
            yaxis_title="Score / rate",
            yaxis={"range": [0, 1.08], "gridcolor": GRID_COLOR},
            legend={"orientation": "h", "y": -0.22, "font": {"size": 11}},
            margin={"t": 34, "b": 64, "l": 56, "r": 20},
            height=340,
        )
    )
    return fig


def calibration_reliability_chart(
    cal_data: Mapping[str, dict[str, Any]],
) -> go.Figure:
    """Reliability diagram comparing predicted probabilities vs observed late rates."""
    palette = [ACCENT_COLOR, GOLD_COLOR]
    fig = go.Figure()
    for i, (name, data) in enumerate(cal_data.items()):
        fig.add_trace(
            go.Scatter(
                x=data["mean_predicted_value"],
                y=data["fraction_of_positives"],
                mode="lines+markers",
                name=f"{name} (Brier = {data['brier_score']:.3f})",
                line={"color": palette[i % len(palette)], "width": 2.2},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"color": SLATE_COLOR, "width": 1.2, "dash": "dash"},
        )
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Mean predicted probability",
            yaxis_title="Observed late fraction",
            legend={"orientation": "h", "y": -0.24, "font": {"size": 11}},
            margin={"t": 16, "b": 64, "l": 56, "r": 16},
            height=310,
        )
    )
    return fig


def error_breakdown_bar(error: ErrorAnalysisResult) -> go.Figure:
    """Stacked FP vs FN counts by shipping mode."""
    modes = sorted(
        error.total_by_shipping_mode.keys(),
        key=lambda m: error.fp_by_shipping_mode.get(m, 0)
        + error.fn_by_shipping_mode.get(m, 0),
        reverse=True,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="False Positives (alarm on on-time)",
            x=modes,
            y=[error.fp_by_shipping_mode.get(m, 0) for m in modes],
            marker_color=MEDIUM_COLORS[0],
        )
    )
    fig.add_trace(
        go.Bar(
            name="False Negatives (missed late)",
            x=modes,
            y=[error.fn_by_shipping_mode.get(m, 0) for m in modes],
            marker_color=HIGH_COLOR,
        )
    )
    fig.update_layout(
        **_base_layout(
            barmode="group",
            yaxis_title="Error count",
            legend={"orientation": "h", "y": -0.24, "font": {"size": 11}},
            xaxis={"showgrid": False},
            margin={"t": 16, "b": 64, "l": 56, "r": 16},
            height=300,
        )
    )
    return fig


def correlation_heatmap(corr_df: pd.DataFrame) -> go.Figure:
    """Correlation matrix heatmap for numeric features and target."""
    if corr_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(title="No numeric correlations", height=240))
        return fig
    labels = list(corr_df.columns)
    z = corr_df.values.tolist()
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, "#3730A3"], [0.5, "#F5F7FA"], [1.0, HIGH_COLOR]],
            texttemplate="%{z:.2f}",
            textfont={"size": 10, "color": TEXT_COLOR},
            hovertemplate="%{x} vs %{y}<br>r = %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            margin={"t": 16, "b": 90, "l": 150, "r": 20},
            height=420,
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont={"size": 10})
    fig.update_xaxes(tickangle=-35, showgrid=False, tickfont={"size": 10})
    return fig


def category_late_rate_bar(cat_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Horizontal bar of late delivery rate for top product categories by volume."""
    if cat_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(title="No category data", height=240))
        return fig
    top = cat_df.head(top_n).sort_values("late_rate")
    colors = [
        HIGH_COLOR if r >= 0.70 else (MEDIUM_COLORS[0] if r >= 0.50 else ACCENT_COLOR)
        for r in top["late_rate"]
    ]
    fig = go.Figure(
        go.Bar(
            x=top["late_rate"],
            y=top["Category Name"],
            orientation="h",
            marker_color=colors,
            text=[f"{r:.1%} (n={n:,})" for r, n in zip(top["late_rate"], top["records"])],
            textposition="outside",
            textfont={"size": 10, "color": SLATE_COLOR},
            hovertemplate="<b>%{y}</b><br>Late rate: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Late delivery rate",
            xaxis={"range": [0, 1.18], "tickformat": ".0%", "gridcolor": GRID_COLOR},
            yaxis={"showgrid": False},
            margin={"t": 14, "b": 46, "l": 160, "r": 45},
            height=max(290, len(top) * 28 + 70),
        )
    )
    return fig


def order_value_late_rate_bar(bucket_df: pd.DataFrame) -> go.Figure:
    """Bar chart of late rate by order value quantile bucket."""
    if bucket_df.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout(title="No order value data", height=240))
        return fig
    fig = go.Figure(
        go.Bar(
            x=bucket_df["value_bucket"],
            y=bucket_df["late_rate"],
            marker_color=ACCENT_COLOR,
            text=[f"{r:.1%}" for r in bucket_df["late_rate"]],
            textposition="outside",
            textfont={"color": TEXT_COLOR, "size": 11},
            customdata=bucket_df["records"],
            hovertemplate=(
                "Value range: %{x}<br>Late rate: %{y:.1%}<br>"
                "Records: %{customdata:,}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Order value bucket (Sales per customer)",
            yaxis_title="Late delivery rate",
            yaxis={"range": [0, 1.0], "tickformat": ".0%", "gridcolor": GRID_COLOR},
            xaxis={"tickangle": -20, "showgrid": False},
            margin={"t": 18, "b": 66, "l": 56, "r": 16},
            height=300,
        )
    )
    return fig


def elbow_silhouette_chart(
    elbow_data: dict[int, float],
    silhouette_scores: dict[int, float],
) -> go.Figure:
    """Dual-panel elbow inertia and silhouette score chart for K selection."""
    ks = sorted(elbow_data.keys())
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Elbow Method (Inertia)", "Silhouette Score"),
    )
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=[elbow_data[k] for k in ks],
            mode="lines+markers",
            name="Inertia",
            line={"color": ACCENT_COLOR, "width": 2.4},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=ks,
            y=[silhouette_scores[k] for k in ks],
            mode="lines+markers",
            name="Silhouette",
            line={"color": GOLD_COLOR, "width": 2.4},
        ),
        row=1,
        col=2,
    )
    fig.update_layout(
        **_base_layout(
            showlegend=False,
            margin={"t": 38, "b": 44, "l": 50, "r": 20},
            height=265,
        )
    )
    fig.update_xaxes(title_text="Number of clusters (K)", dtick=1, gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR)
    return fig


def missing_values_bar(missing_by_col: Mapping[str, int]) -> go.Figure:
    """Horizontal bar of missing value counts per column."""
    if not missing_by_col:
        fig = go.Figure()
        fig.add_annotation(
            text="No missing values detected in any column",
            showarrow=False,
            font={"size": 14, "color": LOW_COLOR},
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
        )
        fig.update_layout(**_base_layout(height=180, margin={"t": 12, "b": 12, "l": 12, "r": 12}))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig
    items = sorted(missing_by_col.items(), key=lambda kv: kv[1])
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in items],
            y=[k for k, _ in items],
            orientation="h",
            marker_color=MEDIUM_COLORS[0],
            text=[f"{v:,}" for _, v in items],
            textposition="outside",
            textfont={"color": TEXT_COLOR, "size": 11},
        )
    )
    fig.update_layout(
        **_base_layout(
            xaxis_title="Missing cell count",
            yaxis={"showgrid": False},
            margin={"t": 14, "b": 42, "l": 160, "r": 45},
            height=max(190, len(items) * 32 + 65),
        )
    )
    return fig


def baseline_comparison_bar(comparison_rows: Sequence[dict[str, Any]]) -> go.Figure:
    """Grouped bar comparing F1, Precision, Recall, ROC-AUC across models & baseline."""
    names = [str(r["Model"]) for r in comparison_rows]
    metrics = [
        ("F1", ACCENT_COLOR),
        ("Precision", GOLD_COLOR),
        ("Recall", HIGH_COLOR),
        ("ROC-AUC", "#0F766E"),
    ]
    fig = go.Figure()
    for metric_name, color in metrics:
        fig.add_trace(
            go.Bar(
                name=metric_name,
                x=names,
                y=[float(r[metric_name]) for r in comparison_rows],
                marker_color=color,
                text=[f"{float(r[metric_name]):.2f}" for r in comparison_rows],
                textposition="outside",
                textfont={"size": 10, "color": TEXT_COLOR},
            )
        )
    fig.update_layout(
        **_base_layout(
            barmode="group",
            yaxis={"range": [0, 1.12], "gridcolor": GRID_COLOR},
            xaxis={"showgrid": False},
            legend={"orientation": "h", "y": -0.22, "font": {"size": 11}},
            margin={"t": 18, "b": 60, "l": 46, "r": 16},
            height=320,
        )
    )
    return fig
