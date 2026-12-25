"""Data Explorer page — EDA, Data Quality Audit & Unsupervised K-Means Segmentation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from adapters.visualization.plotly_charts import (
    category_late_rate_bar,
    correlation_heatmap,
    late_rate_by_region_bar,
    missing_values_bar,
    order_value_late_rate_bar,
    shipping_mode_bar,
)
from app.components import ui_theme
from app.components.cohort_viz import render_cohorts_tab
from application.data_profiling import (
    check_duplicate_order_ids,
    compute_order_value_buckets,
    profile_dataframe,
)
from domain.models import Order


def _compute_late_rates_by_mode(orders: list[Order]) -> dict[str, float]:
    counts: dict[str, int] = defaultdict(int)
    late_counts: dict[str, int] = defaultdict(int)
    for order in orders:
        counts[order.shipping_mode] += 1
        if order.late_delivery_risk == 1:
            late_counts[order.shipping_mode] += 1
    return {m: late_counts[m] / counts[m] for m in counts if counts[m] > 0}


def _compute_late_rates_by_region(orders: list[Order]) -> dict[str, float]:
    counts: dict[str, int] = defaultdict(int)
    late_counts: dict[str, int] = defaultdict(int)
    for order in orders:
        counts[order.order_region] += 1
        if order.late_delivery_risk == 1:
            late_counts[order.order_region] += 1
    return {r: late_counts[r] / counts[r] for r in counts if counts[r] > 0}


def dataset_bottom_line(
    region_rates: dict[str, float], mode_rates: dict[str, float], full: bool
) -> str:
    """Decision box: does region matter, or does shipping mode?"""
    low, high = min(region_rates.values()), max(region_rates.values())
    barely = high - low <= 0.10
    sparse = not full
    if sparse:
        answer = "Too few orders per region to tell"
    elif barely:
        answer = f"Barely: every region is {low:.1%} to {high:.1%} late"
    else:
        answer = f"Yes: regions range from {low:.1%} to {high:.1%} late"
    ordered = sorted(mode_rates.items(), key=lambda kv: kv[1], reverse=True)
    picks = [o for o in ordered if o[0] in ("First Class", "Second Class")]
    if ordered[-1] not in picks:
        picks.append(ordered[-1])
    mode_text = ", ".join(f"{m.replace(' Class', '')} {r:.1%}" for m, r in picks)
    if sparse:
        sentences = [
            "The 1,000-order sample leaves only a handful of orders in each "
            "region, so regional rates are mostly noise.",
            f"Shipping mode still stands out ({mode_text}).",
        ]
        act = "Switch to the full dataset to compare regions."
    elif barely:
        sentences = [
            f"Across {len(region_rates)} regions the late rate barely moves.",
            f"Shipping mode does matter ({mode_text}).",
        ]
        act = "Focus on shipping mode, not geography."
    else:
        sentences = [
            f"Late rates differ by region, from {low:.1%} to {high:.1%}.",
            f"Shipping mode still separates orders sharply ({mode_text}).",
        ]
        act = "Check both shipping mode and region when prioritising orders."
    return ui_theme.bottom_line(
        question="Does region matter?",
        answer=answer,
        tone="neutral" if sparse else ("good" if barely else "caution"),
        sentences=sentences,
        act=act,
        confidence="High" if full else "Low",
        confidence_why=(
            "Late rates are counted directly across all orders."
            if full
            else "Only 1,000 orders, so small regions have few orders each. "
            "Switch to the full dataset for complete statistics."
        ),
        would_change="New carriers, shipping options or sales regions",
    )


def render_dataset_tab(
    pipeline: dict[str, Any],
    full_stats: dict[str, Any] | None = None,
    use_full: bool = True,
) -> None:
    """Render Page 7 — Data Explorer with clean editorial sections."""
    full = bool(use_full and full_stats)
    ui_theme.render(
        ui_theme.header(
            eyebrow="Data Explorer · EDA, Quality & Segmentation",
            headline="Inspect delivery patterns, data quality & order groups",
            summary=(
                "Slice shipping-mode and regional rates, audit missing values and correlations "
                "on the sample CSV, and explore unsupervised K-Means segments separately from prediction."
            ),
        )
    )

    tab_eda, tab_qual, tab_seg = st.tabs(
        ["Delivery Patterns", "Data Quality & Correlations", "Customer Segmentation"]
    )
    raw_df: pd.DataFrame | None = pipeline.get("sample_raw_df")

    with tab_eda:
        if full and full_stats:
            ds = full_stats["dataset"]
            total = ds["total_orders"]
            late_rate = ds["late_rate"]
            n_modes = len(ds["shipping_modes"])
            n_regions = len(ds["regions"])
            mode_rates = ds["late_rate_by_mode"]
            region_rates = ds["late_rate_by_region"]
            total_rows = ds.get("total_rows", total)
            note = ui_theme.source_note(
                f"Shipping mode & region stats reflect the full dataset ({total_rows:,} order-line rows → "
                f"{total:,} unique orders). Category & order-value charts use the local sample CSV."
            )
        else:
            orders = pipeline["orders"]
            total = len(orders)
            late = sum(1 for o in orders if o.late_delivery_risk == 1)
            late_rate = late / total if total > 0 else 0.0
            n_modes = len({o.shipping_mode for o in orders})
            n_regions = len({o.order_region for o in orders})
            mode_rates = _compute_late_rates_by_mode(orders)
            region_rates = _compute_late_rates_by_region(orders)
            note = ui_theme.source_note(
                "Showing sample dataset (1,000 rows). Switch to Full dataset above for complete mode/region stats.",
                warn=True,
            )

        ui_theme.render(dataset_bottom_line(region_rates, mode_rates, full))
        ui_theme.render(
            ui_theme.kpi_strip(
                [
                    ("Unique orders", f"{total:,}", "Dataset scope", "neutral"),
                    ("Late rate", f"{late_rate:.1%}", "Historical share", "problem"),
                    ("Shipping modes", str(n_modes), "Service tiers", "neutral"),
                    ("Regions", str(n_regions), "Order destinations", "neutral"),
                ]
            )
        )
        ui_theme.render(note)

        m_col, r_col = st.columns([0.95, 1.3], gap="large")
        with m_col:
            ui_theme.render(ui_theme.section_title("Late rate by shipping mode"))
            st.plotly_chart(shipping_mode_bar(mode_rates), width="stretch", config={"displayModeBar": False})
        with r_col:
            ui_theme.render(ui_theme.section_title("Late rate by region", "Dashed line marks overall dataset average."))
            st.plotly_chart(late_rate_by_region_bar(region_rates, overall_rate=late_rate), width="stretch", config={"displayModeBar": False})

        if raw_df is not None and not raw_df.empty:
            ui_theme.render(
                ui_theme.section_title("Interactive sample breakdowns", "Filter product categories, value buckets, and feature distributions.")
            )
            f1, f2 = st.columns(2, gap="medium")
            modes_avail = sorted(raw_df["Shipping Mode"].dropna().unique().tolist())
            sel_modes = f1.multiselect("Filter shipping mode (sample)", modes_avail, default=modes_avail)
            regions_avail = sorted(raw_df["Order Region"].dropna().unique().tolist())
            sel_regions = f2.multiselect("Filter region (optional)", regions_avail, default=[])

            sub_df = raw_df[raw_df["Shipping Mode"].isin(sel_modes)].copy()
            if sel_regions:
                sub_df = sub_df[sub_df["Order Region"].isin(sel_regions)]

            if sub_df.empty:
                st.info("No sample records match those filters.")
            else:
                prof_sub = profile_dataframe(sub_df)
                c1, c2 = st.columns(2, gap="large")
                with c1:
                    st.markdown("**Top product categories (sample)**")
                    st.plotly_chart(category_late_rate_bar(prof_sub.category_late_rates, top_n=12), width="stretch", config={"displayModeBar": False})
                with c2:
                    st.markdown("**Late rate by order value bucket (sample)**")
                    buckets = compute_order_value_buckets(sub_df)
                    st.plotly_chart(order_value_late_rate_bar(buckets), width="stretch", config={"displayModeBar": False})

                ui_theme.render(ui_theme.section_title("Feature distribution explorer (sample)"))
                num_choice = st.selectbox(
                    "Select numeric feature",
                    options=[
                        "Sales per customer",
                        "Benefit per order",
                        "Days for shipment (scheduled)",
                        "Order Item Discount",
                        "Order Item Product Price",
                        "Order Item Quantity",
                    ],
                )
                if num_choice in sub_df.columns:
                    late_vals = pd.to_numeric(sub_df.loc[sub_df["Late_delivery_risk"] == 1, num_choice], errors="coerce").dropna()
                    ontime_vals = pd.to_numeric(sub_df.loc[sub_df["Late_delivery_risk"] == 0, num_choice], errors="coerce").dropna()
                    fig_hist = go.Figure()
                    fig_hist.add_trace(go.Histogram(x=ontime_vals, name="On-Time", marker_color=ui_theme.GREEN, opacity=0.62))
                    fig_hist.add_trace(go.Histogram(x=late_vals, name="Late", marker_color=ui_theme.RED, opacity=0.62))
                    fig_hist.update_layout(
                        **ui_theme.plotly_layout(
                            barmode="overlay",
                            height=285,
                            xaxis_title=num_choice,
                            yaxis_title="Record count",
                            legend={"orientation": "h", "y": -0.22},
                            margin={"t": 12, "b": 60, "l": 52, "r": 16},
                        )
                    )
                    st.plotly_chart(fig_hist, width="stretch", config={"displayModeBar": False})

            with st.expander("Preview sample records (first 25 rows)", expanded=False):
                st.dataframe(raw_df.head(25), width="stretch", hide_index=True)

    with tab_qual:
        if raw_df is None or raw_df.empty:
            st.info("Sample CSV unavailable for quality profiling.")
        else:
            profile = profile_dataframe(raw_df)
            dup_info = check_duplicate_order_ids(raw_df)
            ui_theme.render(
                ui_theme.kpi_strip(
                    [
                        ("Sample rows", f"{profile.row_count:,}", "Order-line records", "neutral"),
                        ("Unique orders", f"{profile.unique_orders:,}", f"{dup_info['multi_item_orders']} multi-item orders", "neutral"),
                        ("Duplicate rows", f"{profile.duplicate_rows:,}", "Exact duplicates", "good" if profile.duplicate_rows == 0 else "caution"),
                        ("Missing cells", f"{profile.total_missing_cells:,}", f"{len(profile.missing_by_column)} column(s) affected", "caution" if profile.total_missing_cells else "good"),
                    ]
                )
            )
            q1, q2 = st.columns([1.0, 1.35], gap="large")
            with q1:
                ui_theme.render(ui_theme.section_title("Missing values by column", "Order Zipcode is excluded from all model features."))
                st.plotly_chart(missing_values_bar(profile.missing_by_column), width="stretch", config={"displayModeBar": False})
            with q2:
                ui_theme.render(ui_theme.section_title("Numeric correlation matrix (sample)"))
                st.plotly_chart(correlation_heatmap(profile.correlation_matrix), width="stretch", config={"displayModeBar": False})

            ui_theme.render(ui_theme.section_title("Numeric summary & IQR outlier counts"))
            summary_tbl = profile.numeric_summary.copy()
            summary_tbl["iqr_outliers"] = [profile.outlier_counts_iqr.get(idx, 0) for idx in summary_tbl.index]
            st.dataframe(summary_tbl, width="stretch")

            with st.expander("Column data types & missing counts", expanded=False):
                dtype_df = pd.DataFrame(
                    [{"Column": col, "Dtype": dt, "Missing": profile.missing_by_column.get(col, 0)} for col, dt in profile.dtypes_summary.items()]
                )
                st.dataframe(dtype_df, width="stretch", hide_index=True)

    with tab_seg:
        ui_theme.render(
            ui_theme.source_note(
                "Separate from late-delivery classification: K-Means groups similar orders using 10 numeric "
                "pre-shipment features plus shipping mode — without seeing Late_delivery_risk. Historical late "
                "rates are attached afterwards strictly to describe each cluster."
            )
        )
        render_cohorts_tab(pipeline, full_stats, use_full)
