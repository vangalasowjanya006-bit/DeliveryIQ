"""Project Guide page (default landing page) — editorial product introduction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from app.components import ui_theme


def render_project_guide(
    *,
    navigate_to: Callable[[str], None] | None = None,
    full_stats: dict[str, Any] | None = None,
) -> None:
    """Render Page 1 — Project Guide with editorial split-hero and workflow grid."""
    ds = (full_stats or {}).get("dataset", {})
    total_rows = int(ds.get("total_rows", 180519))
    total_orders = int(ds.get("total_orders", 65752))
    late_rate = float(ds.get("late_rate", 0.5482))

    # Asymmetric editorial hero
    ui_theme.render(
        f"""
        <div class="diq-hero">
          <div>
            <div class="ld-eyebrow">Project Guide · Pre-Shipment Decision Support</div>
            <h1 class="diq-hero-title">Identify late-delivery risk before orders leave the warehouse.</h1>
            <p class="diq-hero-lead">
              DeliveryIQ combines historical supply-chain analytics, leakage-safe machine learning,
              and SHAP explanations so operations teams can prioritize high-risk shipments and
              understand what drives each estimate.
            </p>
          </div>
          <div class="diq-fact-rail">
            <div><div class="diq-fact-label">Full dataset</div><div class="diq-fact-val">{total_orders:,} orders ({total_rows:,} lines)</div></div>
            <div><div class="diq-fact-label">Historical late rate</div><div class="diq-fact-val">{late_rate:.1%} overall</div></div>
            <div><div class="diq-fact-label">Modeling inputs</div><div class="diq-fact-val">12 pre-shipment features</div></div>
            <div><div class="diq-fact-label">Models compared</div><div class="diq-fact-val">Baseline · LogReg · XGBoost</div></div>
          </div>
        </div>
        """
    )

    # Problem & Purpose — clean 2-column editorial layout
    c_prob, c_sol = st.columns(2, gap="large")
    with c_prob:
        ui_theme.render(ui_theme.section_title("The business problem"))
        st.markdown(
            """
An e-commerce fulfillment team handles hundreds of orders each day and cannot
manually review every pending shipment before carrier pickup. Without a way to
rank risk, every order looks identical until a customer reports a delay.
            """
        )
    with c_sol:
        ui_theme.render(ui_theme.section_title("How DeliveryIQ helps"))
        st.markdown(
            """
DeliveryIQ scores pending orders using only details available **before dispatch**,
compares every score against the historical shipping-mode average, and surfaces
which factors pushed the prediction toward **Late** or **On-Time**.
            """
        )

    # Horizontal numbered workflow grid
    ui_theme.render(
        ui_theme.section_title(
            "End-to-end prediction workflow",
            "Eight steps from raw historical order lines to operational review.",
        )
    )
    ui_theme.render(
        ui_theme.workflow_grid(
            [
                ("01", "Order history", "Historical e-commerce orders are loaded from CSV with recorded delivery outcomes."),
                ("02", "Leakage shield", "Post-shipment columns are stripped and line items sharing an Order Id are aggregated."),
                ("03", "Feature extraction", "12 pre-shipment attributes capture shipping mode, schedule, region, value, and size."),
                ("04", "Temporal split", "Orders are split chronologically so models train on past orders and test on future ones."),
                ("05", "Risk scoring", "Each order receives a late probability (0%–100%) compared to the decision threshold."),
                ("06", "SHAP attribution", "Additive contributions explain why a score sits above or below the average order."),
                ("07", "Batch & triage", "Teams inspect single orders or upload a CSV batch to prioritize follow-up."),
                ("08", "Honest benchmarks", "Every ML model is checked against a non-ML shipping-mode historical baseline."),
            ]
        )
    )

    # Dataset band & ML overview side by side
    d_col, m_col = st.columns([1.2, 1.0], gap="large")
    with d_col:
        ui_theme.render(
            ui_theme.section_title(
                "Dataset overview",
                "Public DataCo SMART Supply Chain dataset (2015–2018).",
            )
        )
        st.markdown(
            f"""
Each row in the raw file is one **order-line item**. DeliveryIQ aggregates rows
sharing the same `Order Id` into unique orders so items from one checkout never
split between train and test sets.

| Scope | Rows | Unique orders | Late rate | Usage |
|---|---:|---:|---:|---|
| Full (precomputed) | {total_rows:,} | {total_orders:,} | {late_rate:.1%} | Overview charts & headline metrics |
| Sample CSV (local) | 1,000 | 994 | 54.6% | Live predictions, batch demo, SHAP & QA |
            """
        )
        st.caption(
            "The ~95 MB raw CSV is excluded from Git and Docker. Full precomputed results "
            "and locally reproduced sample metrics are labeled separately throughout the app."
        )
    with m_col:
        ui_theme.render(
            ui_theme.section_title(
                "Three approaches compared",
                "Probability scores and decision thresholds are kept separate.",
            )
        )
        st.markdown(
            """
- **Shipping-mode baseline:** Non-ML lookup assigning each mode its historical late rate (e.g., First Class ~95% late).
- **Logistic Regression:** Transparent linear model serving as the statistical baseline.
- **XGBoost:** Tree-based model capturing interactions between shipping mode, schedule, value, and region.

**How thresholds work:** A `30%` probability is marked **On-Time** at threshold `0.35`, but **Late** if lowered to `0.25`. Changing the cutoff adjusts the decision, not the probability.
            """
        )

    # Capabilities & Limitations
    cap_col, lim_col = st.columns([1.3, 0.9], gap="large")
    page_rows = [
        ("Overview", "Historical late rates, shipping-mode comparisons, regional heatmap, monthly trends, and order flow."),
        ("Risk Predictor", "Single-order pre-shipment scoring workbench with gauge and SHAP explanation."),
        ("Batch Risk Analysis", "Upload CSV orders, validate schema, score all rows, and download prioritized output."),
        ("Model Performance", "Compare baseline, LogReg, and XGBoost; inspect validation thresholds, ROC/PR, and errors."),
        ("Explainability", "Global SHAP importance, sample beeswarm, single-order waterfall, and feature impact."),
        ("Data Explorer", "EDA breakdowns, quality checks, correlations, and separate K-Means customer segmentation."),
        ("About & Model Info", "Architecture, dataset provenance, model configuration, attribution, and limitations."),
    ]
    with cap_col:
        ui_theme.render(
            ui_theme.section_title(
                "Explore the platform",
                "Open any workspace directly from the top navigation bar or below.",
            )
        )
        st.markdown(
            "| Workspace | Purpose |\n|---|---|\n"
            + "\n".join(f"| **{name}** | {desc} |" for name, desc in page_rows)
        )
        if navigate_to is not None:
            r1 = st.columns(4, gap="small")
            r2 = st.columns(3, gap="small")
            for idx, (name, _) in enumerate(page_rows):
                col = r1[idx] if idx < 4 else r2[idx - 4]
                with col:
                    st.button(
                        name,
                        key=f"pg_jump_{idx}",
                        on_click=navigate_to,
                        args=(name,),
                        width="stretch",
                    )
    with lim_col:
        ui_theme.render(
            ui_theme.section_title(
                "Important limitations",
                "Decision support based on historical data only.",
            )
        )
        st.markdown(
            """
- **No live tracking:** No GPS, vehicle telemetry, or courier API feeds.
- **No guaranteed ETAs:** Estimates risk probability, not exact arrival dates.
- **Historical scope:** Reflects 2015–2018 DataCo records, not live operations.
- **Separate segmentation:** K-Means in Data Explorer groups orders without using the late-delivery label.
- **Uncalibrated scores:** Live model probabilities are labeled as uncalibrated estimates.
            """
        )

    with st.expander("Glossary of key terms", expanded=False):
        st.markdown(
            """
| Term | Meaning |
|---|---|
| Pre-shipment feature | Order detail known before the package leaves the warehouse. |
| Data leakage | Including post-shipment clues (e.g., actual shipping days) that inflate accuracy artificially. |
| Probability | Score from `0%` to `100%` estimating likelihood of late delivery. |
| Decision threshold | Cutoff converting a probability into a Late or On-Time flag. |
| Risk band | Non-overlapping category: Low (`<40%`), Medium (`40–69%`), High (`≥70%`), optional Critical (`≥85%`). |
| Temporal split | Train on earlier orders, test on later orders to reflect deployment. |
| Precision / Recall / F1 | Flag accuracy, late-order catch rate, and their harmonic balance. |
| ROC-AUC | How reliably late orders rank above on-time orders (`0.5` = random). |
            """
        )
