"""Batch Risk Analysis page — step-guided CSV scoring & prioritization workflow."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from adapters.visualization.plotly_charts import risk_distribution_bar
from app.components import ui_theme
from application.batch_prediction import (
    BATCH_TEMPLATE_COLUMNS,
    build_batch_template,
    score_batch,
)
from domain.models import RiskThresholds
from domain.services import DEFAULT_RISK_THRESHOLD


def render_batch_analysis_page(
    pipeline: dict[str, Any],
    *,
    threshold: float = DEFAULT_RISK_THRESHOLD,
    risk_thresholds: RiskThresholds | None = None,
) -> None:
    """Render Page 4 — Batch Risk Analysis with step tracker and clean export flow."""
    ui_theme.render(
        ui_theme.header(
            eyebrow="Batch Risk Analysis · CSV Scoring",
            headline="Prioritize multiple orders in one pass",
            summary=(
                "Upload a CSV file, verify its schema automatically, score every order "
                "with the persisted model, and export the sorted queue."
            ),
        )
    )

    sample_df = pipeline.get("sample_raw_df")
    template_df = build_batch_template()

    # Step 1 upload panel
    uploaded = None
    c_up, c_meta = st.columns([1.35, 1.0], gap="large")
    with c_up:
        ui_theme.render(
            ui_theme.section_title("Upload order CSV", "Supports simplified template or raw DataCo exports.")
        )
        uploaded = st.file_uploader("Choose a CSV file", type=["csv"], label_visibility="collapsed")
        use_demo = st.checkbox(
            "Preview using bundled sample dataset (994 unique orders)",
            value=uploaded is None,
        )
    with c_meta:
        ui_theme.render(
            ui_theme.section_title("Template & schema", "Post-shipment leakage columns are dropped automatically.")
        )
        st.download_button(
            "Download CSV template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="deliveryiq_batch_template.csv",
            mime="text/csv",
        )
        with st.expander("View accepted column names", expanded=False):
            st.caption(
                "**Template schema:** `" + "`, `".join(BATCH_TEMPLATE_COLUMNS) + "`\n\n"
                "**Raw DataCo schema:** `Shipping Mode`, `Days for shipment (scheduled)`, "
                "`Order Region`, `Benefit per order`, `Sales per customer`, "
                "`Order Profit Per Order` (optional `Order Id`)."
            )

    has_input = uploaded is not None or (use_demo and sample_df is not None and not sample_df.empty)
    ui_theme.render(
        ui_theme.step_tracker(
            [
                ("Step 01", "Upload or load sample CSV", True),
                ("Step 02", "Validate schema & drop leakage", has_input),
                ("Step 03", "Review queue & export CSV", has_input),
            ]
        )
    )

    input_df: pd.DataFrame | None = None
    source_label = ""
    if uploaded is not None:
        try:
            input_df = pd.read_csv(uploaded)
            source_label = f"Uploaded file: {uploaded.name}"
        except UnicodeDecodeError:
            uploaded.seek(0)
            try:
                input_df = pd.read_csv(uploaded, encoding="latin-1")
                source_label = f"Uploaded file (latin-1): {uploaded.name}"
            except Exception as exc:
                st.error(f"Could not decode CSV file: {exc}")
                return
        except Exception as exc:
            st.error(f"Failed to read CSV: {exc}. Confirm the file is valid UTF-8 comma-separated CSV.")
            return
    elif use_demo and sample_df is not None and not sample_df.empty:
        input_df = sample_df.copy()
        source_label = "Sample preview (data/sample/sample.csv)"

    if input_df is None:
        ui_theme.render(
            ui_theme.empty_state(
                "No batch loaded",
                "Upload a CSV file above or enable the bundled sample preview to generate a scored priority queue.",
            )
        )
        return

    with st.expander(f"Input preview — {source_label} ({len(input_df):,} rows)", expanded=False):
        st.dataframe(input_df.head(15), width="stretch", hide_index=True)

    output = score_batch(
        input_df,
        encoder=pipeline["encoder"],
        model=pipeline["xgb_model"],
        threshold=threshold,
        risk_thresholds=risk_thresholds,
        historical_mode_rates=pipeline.get("mode_rates_train")
        or pipeline.get("full_mode_rates"),
    )
    val = output.validation

    if not val.is_valid:
        st.error("Batch validation failed. Resolve the items below and re-upload:")
        for err in val.errors:
            st.markdown(f"- {err}")
        return

    ui_theme.render(
        ui_theme.source_note(
            f"Validated {val.row_count:,} order(s) using '{val.schema_detected}' schema · "
            f"Model: {pipeline.get('model_name', 'XGBoostPredictor')} · "
            f"Active threshold: {threshold:.2f} (underlying probabilities unchanged)."
        )
    )
    if val.warnings:
        with st.expander(f"Validation notes ({len(val.warnings)})", expanded=False):
            for w in val.warnings:
                st.markdown(f"- {w}")

    results_df = output.results_df
    if results_df.empty:
        st.warning("No records were scored.")
        return

    total_scored = len(results_df)
    flagged = int((results_df["predicted_late"] == "Late").sum())
    cat_counts = results_df["risk_category"].value_counts().to_dict()
    high_plus_crit = int(
        cat_counts.get("High Risk", 0) + cat_counts.get("Critical Risk", 0)
    )
    investigate_n = int((results_df["needs_investigation"] == "Yes").sum())

    ui_theme.render(
        ui_theme.kpi_strip(
            [
                ("Orders scored", f"{total_scored:,}", "Unique records", "neutral"),
                (f"Flagged Late (≥{threshold:.2f})", f"{flagged:,}", f"{flagged / total_scored:.1%} of batch", "caution" if flagged else "good"),
                ("High / Critical Risk", f"{high_plus_crit:,}", f"{high_plus_crit / total_scored:.1%} of batch", "problem" if high_plus_crit else "good"),
                ("Needs investigation", f"{investigate_n:,}", "Flagged or ≥15pp vs mode", "neutral"),
            ]
        )
    )

    chart_col, filter_col = st.columns([1.05, 1.15], gap="large")
    with chart_col:
        ui_theme.render(
            ui_theme.section_title("Risk band distribution", "Non-overlapping order counts by risk category.")
        )
        st.plotly_chart(
            risk_distribution_bar(cat_counts),
            width="stretch",
            config={"displayModeBar": False},
        )
    with filter_col:
        ui_theme.render(
            ui_theme.section_title("Filter & sort queue", "Focus on specific tiers, modes, or regions.")
        )
        f1, f2 = st.columns(2)
        all_cats = sorted(results_df["risk_category"].unique().tolist())
        sel_cats = f1.multiselect("Risk category", options=all_cats, default=all_cats)
        all_modes = sorted(results_df["shipping_mode"].unique().tolist())
        sel_modes = f2.multiselect("Shipping mode", options=all_modes, default=all_modes)
        f3, f4 = st.columns(2)
        all_regions = sorted(results_df["order_region"].unique().tolist())
        sel_regions = f3.multiselect("Region (optional)", options=all_regions, default=[])
        sort_col = f4.selectbox(
            "Sort by",
            options=["late_probability", "delta_vs_mode", "sales_per_customer", "scheduled_days"],
            index=0,
        )
        c_chk1, c_chk2 = st.columns(2)
        only_flagged = c_chk1.checkbox("Only flagged Late", value=False)
        sort_asc = c_chk2.checkbox("Sort ascending", value=False)

    filtered = results_df[
        results_df["risk_category"].isin(sel_cats)
        & results_df["shipping_mode"].isin(sel_modes)
    ].copy()
    if sel_regions:
        filtered = filtered[filtered["order_region"].isin(sel_regions)]
    if only_flagged:
        filtered = filtered[filtered["predicted_late"] == "Late"]
    filtered = filtered.sort_values(by=sort_col, ascending=sort_asc, na_position="last")

    ui_theme.render(
        ui_theme.section_title(
            f"Priority order queue ({len(filtered):,} of {total_scored:,})",
            "Combines model probability, historical mode rate, and divergence flag.",
        )
    )
    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        column_config={
            "late_probability": st.column_config.ProgressColumn(
                "Late probability", min_value=0.0, max_value=1.0, format="%.2f"
            ),
            "historical_mode_late_rate": st.column_config.NumberColumn(
                "Hist. mode rate", format="%.2f"
            ),
            "delta_vs_mode": st.column_config.NumberColumn(
                "Model − mode", format="%+.2f"
            ),
            "sales_per_customer": st.column_config.NumberColumn(
                "Sales ($)", format="$%.2f"
            ),
        },
    )
    dl1, dl2 = st.columns([1.0, 2.5], gap="medium")
    with dl1:
        st.download_button(
            "Download scored CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="deliveryiq_batch_predictions.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with dl2:
        st.caption(
            "Export contains the currently filtered rows. Scores are uncalibrated estimates for triage, not guarantees."
        )
