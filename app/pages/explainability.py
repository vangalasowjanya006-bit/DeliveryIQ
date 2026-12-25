"""Explainability page — Global, Single Order, and Feature Impact SHAP views."""

from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from adapters.visualization.labels import feature_label
from adapters.visualization.plotly_charts import (
    shap_dependence_scatter,
    shap_importance_bar,
    shap_summary_beeswarm,
    shap_waterfall,
)
from app.components import ui_theme


def _full_vector_mode_share(
    pipeline: dict[str, Any],
    importances: dict[str, float],
    showing_full: bool,
) -> tuple[float, float, str]:
    """Return (shipping_mode_share, top10_share, explanation_note)."""
    sorted_top10 = dict(
        sorted(importances.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    )
    t10_total = sum(abs(v) for v in sorted_top10.values()) or 1.0
    t10_mode = sum(
        abs(v) for k, v in sorted_top10.items() if k.startswith("shipping_mode_")
    )
    top10_share = t10_mode / t10_total

    if showing_full:
        report = pipeline.get("model_report") or {}
        xgb_rep = report.get("models", {}).get("xgboost_default_temporal", {})
        reported_full = xgb_rep.get("shipping_mode_share_of_mean_abs_shap")
        if isinstance(reported_full, (int, float)):
            note = (
                f"Across all 37 encoded features, shipping mode accounts for {reported_full:.1%} "
                "of mean |SHAP| (matching Model Performance and reports/model_comparison.json). "
                f"Among only the top 10 saved features in full_run_metrics.json, the share is {top10_share:.1%}."
            )
            return float(reported_full), top10_share, note
        note = "Computed from the top 10 saved features in full_run_metrics.json."
        return top10_share, top10_share, note

    all_total = sum(abs(v) for v in importances.values()) or 1.0
    all_mode = sum(
        abs(v) for k, v in importances.items() if k.startswith("shipping_mode_")
    )
    sample_share = all_mode / all_total
    note = (
        f"Computed across all {len(importances)} encoded features on the sample dataset (646 train orders). "
        "Smaller samples split slightly more often on numeric features than the full 52,601-order training set."
    )
    return sample_share, top10_share, note


def render_explainability_page(
    pipeline: dict[str, Any],
    full_metrics: dict[str, Any] | None = None,
    use_full: bool = True,
) -> None:
    """Render Page 6 — SHAP Explainability with open editorial grid."""
    ui_theme.render(
        ui_theme.header(
            eyebrow="Explainability · SHAP Attribution",
            headline="Which features drive the risk score?",
            summary=(
                "Explore global feature rankings, single-order additive explanations, and "
                "feature-value effects. Positive pushes toward Late; negative toward On-Time. "
                "Attributions describe model behavior, not causation."
            ),
        )
    )

    view_a, view_b, view_c = st.tabs(
        ["Global Importance", "Single Order Explanation", "Feature Impact"]
    )

    with view_a:
        showing_full = bool(
            use_full and full_metrics and "XGBoost" in full_metrics.get("models", {})
        )
        if showing_full and full_metrics:
            importances = full_metrics["models"]["XGBoost"]["feature_importances"]
            source_msg = (
                "Bar chart shows the top 10 precomputed full-dataset SHAP features (13,151 test orders). "
                "Beeswarm plot uses live SHAP values computed on the 994 unique sample orders."
            )
        else:
            importances = pipeline["xgb_result"].feature_importances
            source_msg = (
                "Showing live SHAP importances from the sample dataset (199 held-out test orders)."
            )

        mode_share, top10_share, share_note = _full_vector_mode_share(
            pipeline, importances, showing_full
        )
        top_name = max(importances.items(), key=lambda kv: abs(kv[1]))[0]

        ui_theme.render(
            ui_theme.kpi_strip(
                [
                    ("Top feature", feature_label(top_name), "Highest mean |SHAP|", "neutral"),
                    ("Shipping mode share", f"{mode_share:.1%}", f"Top-10 subset: {top10_share:.1%}" if showing_full else f"All {len(importances)} features", "neutral"),
                    ("All other features", f"{1 - mode_share:.1%}", "Schedule, value, region, timing", "neutral"),
                ]
            )
        )
        ui_theme.render(ui_theme.source_note(source_msg, warn=not showing_full))
        st.caption(share_note)

        left, right = st.columns([1.08, 1.0], gap="large")
        with left:
            ui_theme.render(
                ui_theme.section_title("Global feature ranking (mean |SHAP|)", "Average magnitude of impact on model output.")
            )
            st.plotly_chart(shap_importance_bar(importances, top_n=14), width="stretch", config={"displayModeBar": False})
        with right:
            ui_theme.render(
                ui_theme.section_title("Distribution across sample orders (beeswarm)", "Blue = low feature value; crimson = high.")
            )
            st.plotly_chart(
                shap_summary_beeswarm(
                    pipeline["xgb_shap_values"],
                    pipeline["X_full_encoded"].values,
                    pipeline["feature_names"],
                    top_n=12,
                ),
                width="stretch",
                config={"displayModeBar": False},
            )

    with view_b:
        orders = pipeline["orders"]
        X_full = pipeline["X_full_encoded"]
        explainer = pipeline["xgb_explainer"]
        model = pipeline["xgb_model"]

        probs = np.asarray(model.predict_proba(X_full.values), dtype=float)
        sel_idx = st.selectbox(
            "Select a sample order to explain",
            options=list(range(len(orders))),
            index=0,
            format_func=lambda idx: (
                f"Order #{orders[idx].order_id} | {orders[idx].shipping_mode} | "
                f"{orders[idx].order_region} | score {probs[idx]:.1%}"
            ),
        )

        local = explainer.explain_local(X_full.values, index=sel_idx)
        pred_prob = float(probs[sel_idx])
        log_odds_sum = local.expected_value + sum(local.shap_values.values())
        order_obj = orders[sel_idx]
        pos_contrib = sum(v for v in local.shap_values.values() if v > 0)
        neg_contrib = sum(v for v in local.shap_values.values() if v < 0)

        ui_theme.render(
            ui_theme.kpi_strip(
                [
                    ("Predicted score", f"{pred_prob:.1%}", f"Actual: {'Late' if order_obj.late_delivery_risk == 1 else 'On-Time'}", ui_theme.tone_for_probability(pred_prob)),
                    ("Base value", f"{local.expected_value:+.3f}", "Average log-odds", "neutral"),
                    ("Toward Late", f"{pos_contrib:+.3f}", "Positive sum", "problem"),
                    ("Toward On-Time", f"{neg_contrib:+.3f}", "Negative sum", "good"),
                    ("Final log-odds", f"{log_odds_sum:+.3f}", f"Order #{order_obj.order_id}", "neutral"),
                ]
            )
        )

        w_col, s_col = st.columns([1.45, 0.9], gap="large")
        with w_col:
            ui_theme.render(
                ui_theme.section_title(f"Waterfall — Order #{order_obj.order_id} ({order_obj.shipping_mode})")
            )
            st.plotly_chart(
                shap_waterfall(local.shap_values, local.expected_value, top_n=10),
                width="stretch",
                config={"displayModeBar": False},
            )
        with s_col:
            sorted_items = sorted(local.shap_values.items(), key=lambda kv: abs(kv[1]), reverse=True)
            ui_theme.render(ui_theme.section_title("Pushes toward Late"))
            pos = [(k, v) for k, v in sorted_items if v > 0][:5]
            if pos:
                for k, v in pos:
                    st.markdown(f"- **{feature_label(k)}**: `{v:+.4f}`")
            else:
                st.caption("No features pushed toward Late.")

            ui_theme.render(ui_theme.section_title("Pushes toward On-Time"))
            neg = [(k, v) for k, v in sorted_items if v < 0][:5]
            if neg:
                for k, v in neg:
                    st.markdown(f"- **{feature_label(k)}**: `{v:+.4f}`")
            else:
                st.caption("No features pushed toward On-Time.")

    with view_c:
        feature_names: list[str] = pipeline["feature_names"]
        shap_matrix: np.ndarray = pipeline["xgb_shap_values"]
        X_encoded = pipeline["X_full_encoded"]

        mean_abs = np.abs(shap_matrix).mean(axis=0)
        ordered_feats = [feature_names[i] for i in np.argsort(mean_abs)[::-1]]

        chosen_feat = st.selectbox(
            "Select a feature to inspect against model output",
            options=ordered_feats,
            index=0,
            format_func=feature_label,
        )
        feat_idx = feature_names.index(chosen_feat)
        feat_vals = X_encoded.iloc[:, feat_idx].astype(float).tolist()
        feat_shaps = shap_matrix[:, feat_idx].astype(float).tolist()

        ui_theme.render(
            ui_theme.section_title(
                f"Feature impact: {feature_label(chosen_feat)}",
                "Points above zero push toward Late; points below zero push toward On-Time.",
            )
        )
        st.plotly_chart(
            shap_dependence_scatter(chosen_feat, feat_vals, feat_shaps),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption(
            "Numeric features are standardized (mean 0, std 1) via the training-set scaler; "
            "one-hot indicators take values 0 or 1. Attribution reflects model behavior, not causation."
        )
