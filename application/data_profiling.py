"""Dataset profiling and EDA service for DataCo supply chain CSV files.

Computes data quality diagnostics (missing values, duplicates, types,
outliers, leakage column audit) and analytical aggregations without
importing Streamlit or Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adapters.data.csv_repository import LEAKAGE_COLUMNS


@dataclass
class DatasetProfile:
    """Summary of data quality and structure for a DataCo CSV."""

    row_count: int
    column_count: int
    unique_orders: int
    duplicate_rows: int
    total_missing_cells: int
    missing_by_column: dict[str, int]
    dtypes_summary: dict[str, str]
    leakage_columns_present: list[str]
    late_rate_row_level: float | None
    late_rate_order_level: float | None
    date_min: str | None
    date_max: str | None
    outlier_counts_iqr: dict[str, int]
    numeric_summary: pd.DataFrame
    correlation_matrix: pd.DataFrame
    category_late_rates: pd.DataFrame
    shipping_mode_summary: pd.DataFrame
    region_summary: pd.DataFrame


def profile_dataframe(df: pd.DataFrame) -> DatasetProfile:
    """Compute a complete EDA and data quality profile from a raw DataFrame."""
    row_count = len(df)
    column_count = len(df.columns)
    duplicate_rows = int(df.duplicated().sum())
    unique_orders = (
        int(df["Order Id"].nunique()) if "Order Id" in df.columns else row_count
    )

    missing_series = df.isna().sum()
    missing_by_column = {
        str(col): int(cnt) for col, cnt in missing_series.items() if cnt > 0
    }
    total_missing_cells = int(missing_series.sum())
    dtypes_summary = {str(col): str(dt) for col, dt in df.dtypes.items()}
    leakage_present = [c for c in LEAKAGE_COLUMNS if c in df.columns]

    has_target = "Late_delivery_risk" in df.columns
    late_rate_row: float | None = (
        float(pd.to_numeric(df["Late_delivery_risk"], errors="coerce").mean())
        if has_target
        else None
    )
    late_rate_order: float | None = None
    if has_target and "Order Id" in df.columns:
        order_target = df.groupby("Order Id")["Late_delivery_risk"].max()
        late_rate_order = float(order_target.mean())

    date_min: str | None = None
    date_max: str | None = None
    if "order date (DateOrders)" in df.columns:
        dt = pd.to_datetime(df["order date (DateOrders)"], errors="coerce").dropna()
        if not dt.empty:
            date_min = dt.min().strftime("%Y-%m-%d")
            date_max = dt.max().strftime("%Y-%m-%d")

    numeric_cols_candidates = [
        "Days for shipment (scheduled)",
        "Benefit per order",
        "Sales per customer",
        "Order Profit Per Order",
        "Order Item Quantity",
        "Order Item Product Price",
        "Order Item Discount",
        "Sales",
    ]
    num_cols = [c for c in numeric_cols_candidates if c in df.columns]
    numeric_df = df[num_cols].apply(pd.to_numeric, errors="coerce") if num_cols else pd.DataFrame()

    outlier_counts: dict[str, int] = {}
    if not numeric_df.empty:
        for col in num_cols:
            s = numeric_df[col].dropna()
            if len(s) < 4:
                outlier_counts[col] = 0
                continue
            q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q3 - q1
            if iqr == 0:
                outlier_counts[col] = 0
            else:
                low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                outlier_counts[col] = int(((s < low) | (s > high)).sum())
        numeric_summary = (
            numeric_df.describe()
            .T[["count", "mean", "std", "min", "50%", "max"]]
            .rename(columns={"50%": "median"})
            .round(2)
        )
    else:
        numeric_summary = pd.DataFrame()

    corr_df = numeric_df.copy()
    if has_target:
        corr_df["Late_delivery_risk"] = pd.to_numeric(
            df["Late_delivery_risk"], errors="coerce"
        )
    correlation_matrix = (
        corr_df.corr(numeric_only=True).round(3) if len(corr_df.columns) >= 2 else pd.DataFrame()
    )

    if has_target and "Category Name" in df.columns:
        category_late_rates = (
            df.groupby("Category Name", as_index=False)
            .agg(
                records=("Late_delivery_risk", "size"),
                late_count=("Late_delivery_risk", "sum"),
                late_rate=("Late_delivery_risk", "mean"),
                avg_sales=("Sales", "mean") if "Sales" in df.columns else ("Late_delivery_risk", "size"),
            )
            .sort_values("records", ascending=False)
            .reset_index(drop=True)
        )
    else:
        category_late_rates = pd.DataFrame()

    if has_target and "Shipping Mode" in df.columns:
        shipping_mode_summary = (
            df.groupby("Shipping Mode", as_index=False)
            .agg(
                records=("Late_delivery_risk", "size"),
                late_count=("Late_delivery_risk", "sum"),
                late_rate=("Late_delivery_risk", "mean"),
            )
            .sort_values("late_rate", ascending=False)
            .reset_index(drop=True)
        )
    else:
        shipping_mode_summary = pd.DataFrame()

    if has_target and "Order Region" in df.columns:
        region_summary = (
            df.groupby("Order Region", as_index=False)
            .agg(
                records=("Late_delivery_risk", "size"),
                late_count=("Late_delivery_risk", "sum"),
                late_rate=("Late_delivery_risk", "mean"),
            )
            .sort_values("late_rate", ascending=False)
            .reset_index(drop=True)
        )
    else:
        region_summary = pd.DataFrame()

    return DatasetProfile(
        row_count=row_count,
        column_count=column_count,
        unique_orders=unique_orders,
        duplicate_rows=duplicate_rows,
        total_missing_cells=total_missing_cells,
        missing_by_column=missing_by_column,
        dtypes_summary=dtypes_summary,
        leakage_columns_present=leakage_present,
        late_rate_row_level=late_rate_row,
        late_rate_order_level=late_rate_order,
        date_min=date_min,
        date_max=date_max,
        outlier_counts_iqr=outlier_counts,
        numeric_summary=numeric_summary,
        correlation_matrix=correlation_matrix,
        category_late_rates=category_late_rates,
        shipping_mode_summary=shipping_mode_summary,
        region_summary=region_summary,
    )


def load_raw_csv(path: Path | str, encoding: str = "latin-1") -> pd.DataFrame:
    """Load a DataCo CSV file safely for exploratory profiling."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    return pd.read_csv(csv_path, encoding=encoding)


def compute_order_value_buckets(
    df: pd.DataFrame,
    value_col: str = "Sales per customer",
    n_bins: int = 6,
) -> pd.DataFrame:
    """Bucket order value into quantile ranges and calculate late rate per bucket."""
    if value_col not in df.columns or "Late_delivery_risk" not in df.columns:
        return pd.DataFrame()
    work = df[[value_col, "Late_delivery_risk"]].copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    work["Late_delivery_risk"] = pd.to_numeric(
        work["Late_delivery_risk"], errors="coerce"
    )
    work = work.dropna()
    if len(work) < n_bins:
        return pd.DataFrame()
    work["value_bucket"] = pd.qcut(
        work[value_col], q=n_bins, duplicates="drop"
    ).astype(str)
    grouped = (
        work.groupby("value_bucket", observed=False, as_index=False)
        .agg(
            records=("Late_delivery_risk", "size"),
            late_rate=("Late_delivery_risk", "mean"),
            median_value=(value_col, "median"),
        )
        .sort_values("median_value")
        .reset_index(drop=True)
    )
    return grouped


def check_duplicate_order_ids(df: pd.DataFrame) -> dict[str, Any]:
    """Quantify whether rows represent unique orders or multi-line order records."""
    if "Order Id" not in df.columns:
        return {
            "has_order_id": False,
            "total_rows": len(df),
            "unique_orders": len(df),
            "multi_item_orders": 0,
            "avg_lines_per_order": 1.0,
        }
    counts = df["Order Id"].value_counts()
    return {
        "has_order_id": True,
        "total_rows": int(len(df)),
        "unique_orders": int(len(counts)),
        "multi_item_orders": int((counts > 1).sum()),
        "avg_lines_per_order": float(np.round(counts.mean(), 2)),
    }
