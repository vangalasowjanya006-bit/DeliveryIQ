"""Reusable batch risk prediction service for uploaded CSV files.

Uses the exact same FeatureEncoder, model, and domain risk-classification
rules as individual order prediction. Never retrains the model during
batch inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from adapters.data.csv_repository import LEAKAGE_COLUMNS
from adapters.ml.feature_encoder import FeatureEncoder
from domain.models import BatchPredictionItem, RiskThresholds
from domain.ports import ModelTrainerPort
from domain.services import (
    DEFAULT_RISK_THRESHOLD,
    DEFAULT_RISK_THRESHOLDS,
    classify_risk_category,
    compute_mode_delta,
    predict_class,
    should_investigate,
)

# Clean feature-schema column names expected directly by the model pipeline.
FEATURE_SCHEMA_COLUMNS: tuple[str, ...] = (
    "shipping_mode",
    "days_for_shipment_scheduled",
    "order_month",
    "order_day_of_week",
    "order_region",
    "benefit_per_order",
    "sales_per_customer",
    "order_profit_per_order",
    "item_count",
    "total_quantity",
    "total_discount",
    "avg_unit_price",
)

# Mapping from DataCo raw column names to internal feature names when users
# upload a raw DataCo-style CSV instead of the simplified template.
DATACO_REQUIRED_MINIMAL: tuple[str, ...] = (
    "Shipping Mode",
    "Days for shipment (scheduled)",
    "Order Region",
    "Benefit per order",
    "Sales per customer",
    "Order Profit Per Order",
)

REQUIRED_FEATURE_CORE: tuple[str, ...] = (
    "shipping_mode",
    "days_for_shipment_scheduled",
    "order_region",
    "sales_per_customer",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "days_for_shipment_scheduled",
    "order_month",
    "order_day_of_week",
    "benefit_per_order",
    "sales_per_customer",
    "order_profit_per_order",
    "item_count",
    "total_quantity",
    "total_discount",
    "avg_unit_price",
)

NUMERIC_DEFAULTS: dict[str, float] = {
    "days_for_shipment_scheduled": 4.0,
    "order_month": 6.0,
    "order_day_of_week": 2.0,
    "benefit_per_order": 0.0,
    "sales_per_customer": 0.0,
    "order_profit_per_order": 0.0,
    "item_count": 1.0,
    "total_quantity": 1.0,
    "total_discount": 0.0,
    "avg_unit_price": 0.0,
}

BATCH_TEMPLATE_COLUMNS: list[str] = [
    "order_id",
    *FEATURE_SCHEMA_COLUMNS,
]


@dataclass
class BatchValidationReport:
    """Validation findings for an uploaded batch CSV."""

    is_valid: bool
    schema_detected: str
    row_count: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_values_filled: dict[str, int] = field(default_factory=dict)
    ignored_columns: list[str] = field(default_factory=list)
    leakage_columns_dropped: list[str] = field(default_factory=list)
    invalid_numeric_cells: dict[str, int] = field(default_factory=dict)


@dataclass
class BatchPredictionOutput:
    """Combined validation report, scored items, and downloadable DataFrame."""

    validation: BatchValidationReport
    items: list[BatchPredictionItem]
    results_df: pd.DataFrame
    threshold_used: float
    risk_thresholds: RiskThresholds


def _detect_schema(columns: list[str]) -> str:
    """Identify whether a CSV matches the simplified feature or DataCo raw schema."""
    col_set = set(columns)
    if all(c in col_set for c in DATACO_REQUIRED_MINIMAL):
        return "dataco"
    if all(c in col_set for c in FEATURE_SCHEMA_COLUMNS):
        return "feature"
    if all(c in col_set for c in REQUIRED_FEATURE_CORE):
        return "partial_feature"
    return "invalid"


def _normalize_dataco_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate/map DataCo raw columns into the 12-feature schema.

    Returns normalized DataFrame (with optional order_id) and warnings.
    """
    warnings: list[str] = []
    work = df.copy()

    # Parse dates for month & weekday if available
    if "order date (DateOrders)" in work.columns:
        dt = pd.to_datetime(work["order date (DateOrders)"], errors="coerce")
        month = dt.dt.month.fillna(NUMERIC_DEFAULTS["order_month"])
        dow = dt.dt.day_of_week.fillna(NUMERIC_DEFAULTS["order_day_of_week"])
        if int(dt.isna().sum()) > 0:
            warnings.append(
                f"{int(dt.isna().sum())} unparseable date values filled with defaults."
            )
    else:
        month = pd.Series(NUMERIC_DEFAULTS["order_month"], index=work.index)
        dow = pd.Series(NUMERIC_DEFAULTS["order_day_of_week"], index=work.index)
        warnings.append(
            "Column 'order date (DateOrders)' missing; order_month and order_day_of_week defaulted."
        )

    work["_month"] = month
    work["_dow"] = dow

    def _col_or_default(col: str, default: float) -> pd.Series:
        if col in work.columns:
            return pd.to_numeric(work[col], errors="coerce")
        return pd.Series(default, index=work.index)

    if "Order Id" in work.columns:
        work["_qty"] = _col_or_default("Order Item Quantity", 1.0).fillna(1.0)
        work["_disc"] = _col_or_default("Order Item Discount", 0.0).fillna(0.0)
        work["_price"] = _col_or_default("Order Item Product Price", 0.0).fillna(0.0)
        grouped = (
            work.groupby("Order Id", sort=False, as_index=False)
            .agg(
                shipping_mode=("Shipping Mode", "first"),
                days_for_shipment_scheduled=("Days for shipment (scheduled)", "first"),
                order_month=("_month", "first"),
                order_day_of_week=("_dow", "first"),
                order_region=("Order Region", "first"),
                benefit_per_order=("Benefit per order", "first"),
                sales_per_customer=("Sales per customer", "first"),
                order_profit_per_order=("Order Profit Per Order", "first"),
                item_count=("Order Id", "size"),
                total_quantity=("_qty", "sum"),
                total_discount=("_disc", "sum"),
                avg_unit_price=("_price", "mean"),
            )
            .rename(columns={"Order Id": "order_id"})
        )
        if len(grouped) < len(work):
            warnings.append(
                f"Grouped {len(work):,} order-line rows into {len(grouped):,} unique orders."
            )
        return grouped, warnings

    normalized = pd.DataFrame(
        {
            "order_id": [None] * len(work),
            "shipping_mode": work["Shipping Mode"],
            "days_for_shipment_scheduled": work["Days for shipment (scheduled)"],
            "order_month": work["_month"],
            "order_day_of_week": work["_dow"],
            "order_region": work["Order Region"],
            "benefit_per_order": work["Benefit per order"],
            "sales_per_customer": work["Sales per customer"],
            "order_profit_per_order": work["Order Profit Per Order"],
            "item_count": 1.0,
            "total_quantity": _col_or_default("Order Item Quantity", 1.0),
            "total_discount": _col_or_default("Order Item Discount", 0.0),
            "avg_unit_price": _col_or_default("Order Item Product Price", 0.0),
        }
    )
    return normalized, warnings


def validate_and_prepare_batch(
    df: pd.DataFrame,
) -> tuple[BatchValidationReport, pd.DataFrame]:
    """Validate an uploaded DataFrame and prepare raw feature records."""
    if df is None or df.empty:
        return (
            BatchValidationReport(
                is_valid=False,
                schema_detected="empty",
                row_count=0,
                errors=["The uploaded CSV contains no data rows."],
            ),
            pd.DataFrame(),
        )

    original_cols = list(df.columns)
    leakage_found = [c for c in LEAKAGE_COLUMNS if c in original_cols]
    warnings: list[str] = []
    if leakage_found:
        df = df.drop(columns=leakage_found)
        warnings.append(
            f"Dropped post-shipment leakage columns automatically: {leakage_found}."
        )
    if "Late_delivery_risk" in df.columns:
        df = df.drop(columns=["Late_delivery_risk"])
        warnings.append(
            "Dropped target column 'Late_delivery_risk' before inference."
        )

    schema = _detect_schema(list(df.columns))
    if schema == "invalid":
        missing_feat = [c for c in FEATURE_SCHEMA_COLUMNS if c not in df.columns]
        missing_dc = [c for c in DATACO_REQUIRED_MINIMAL if c not in df.columns]
        return (
            BatchValidationReport(
                is_valid=False,
                schema_detected="invalid",
                row_count=len(df),
                errors=[
                    "CSV does not match a supported DeliveryIQ input schema.",
                    f"Feature schema missing: {missing_feat}",
                    f"Or DataCo raw schema missing: {missing_dc}",
                    "Download the CSV template on this page for the exact expected columns.",
                ],
                leakage_columns_dropped=leakage_found,
            ),
            pd.DataFrame(),
        )

    if schema == "dataco":
        prepared, norm_warnings = _normalize_dataco_frame(df)
        warnings.extend(norm_warnings)
        known_cols = set(DATACO_REQUIRED_MINIMAL) | {
            "Order Id",
            "order date (DateOrders)",
            "Order Item Quantity",
            "Order Item Discount",
            "Order Item Product Price",
        }
        ignored = [c for c in df.columns if c not in known_cols]
    else:
        prepared = df.copy()
        if schema == "partial_feature":
            missing_opt = [c for c in FEATURE_SCHEMA_COLUMNS if c not in prepared.columns]
            for col in missing_opt:
                prepared[col] = NUMERIC_DEFAULTS.get(col, "Unknown")
            warnings.append(
                f"Optional feature columns missing and filled with defaults: {missing_opt}."
            )
        ignored = [
            c
            for c in df.columns
            if c not in FEATURE_SCHEMA_COLUMNS and c != "order_id"
        ]

    if ignored:
        warnings.append(
            f"Ignored {len(ignored)} extra column(s) not used by the model: "
            f"{ignored[:6]}{'...' if len(ignored) > 6 else ''}."
        )

    missing_filled: dict[str, int] = {}
    invalid_numeric: dict[str, int] = {}
    errors: list[str] = []

    # Validate categorical strings
    for cat_col in ("shipping_mode", "order_region"):
        if cat_col not in prepared.columns:
            errors.append(f"Missing required column: {cat_col}")
            continue
        series = prepared[cat_col]
        null_mask = series.isna() | (series.astype(str).str.strip() == "")
        n_null = int(null_mask.sum())
        if n_null > 0:
            missing_filled[cat_col] = n_null
            warnings.append(
                f"Column '{cat_col}' had {n_null} blank/missing value(s), replaced with 'Unknown'."
            )
        prepared[cat_col] = series.where(~null_mask, "Unknown").astype(str).str.strip()

    # Validate & coerce numeric columns
    for num_col in NUMERIC_FEATURES:
        raw_series = prepared[num_col]
        was_missing = raw_series.isna()
        coerced = pd.to_numeric(raw_series, errors="coerce")
        became_nan = coerced.isna() & (~was_missing)
        n_invalid = int(became_nan.sum())
        n_missing = int(was_missing.sum())
        if n_invalid > 0:
            invalid_numeric[num_col] = n_invalid
        if n_missing > 0:
            missing_filled[num_col] = n_missing
        if n_invalid > len(prepared) * 0.5:
            errors.append(
                f"Column '{num_col}' contains mostly non-numeric values ({n_invalid}/{len(prepared)} invalid)."
            )
        elif n_invalid > 0:
            warnings.append(
                f"Column '{num_col}' had {n_invalid} non-numeric cell(s), replaced with default ({NUMERIC_DEFAULTS[num_col]})."
            )
        prepared[num_col] = coerced.fillna(NUMERIC_DEFAULTS[num_col]).astype(float)

    if errors:
        return (
            BatchValidationReport(
                is_valid=False,
                schema_detected=schema,
                row_count=len(df),
                errors=errors,
                warnings=warnings,
                missing_values_filled=missing_filled,
                ignored_columns=ignored,
                leakage_columns_dropped=leakage_found,
                invalid_numeric_cells=invalid_numeric,
            ),
            pd.DataFrame(),
        )

    return (
        BatchValidationReport(
            is_valid=True,
            schema_detected=schema,
            row_count=len(prepared),
            warnings=warnings,
            missing_values_filled=missing_filled,
            ignored_columns=ignored,
            leakage_columns_dropped=leakage_found,
            invalid_numeric_cells=invalid_numeric,
        ),
        prepared,
    )


def score_batch(
    df: pd.DataFrame,
    encoder: FeatureEncoder,
    model: ModelTrainerPort,
    *,
    threshold: float = DEFAULT_RISK_THRESHOLD,
    risk_thresholds: RiskThresholds | None = None,
    historical_mode_rates: dict[str, float] | None = None,
) -> BatchPredictionOutput:
    """Validate and score a batch CSV using the existing fitted pipeline."""
    bounds = risk_thresholds or DEFAULT_RISK_THRESHOLDS
    validation, prepared = validate_and_prepare_batch(df)

    if not validation.is_valid:
        return BatchPredictionOutput(
            validation=validation,
            items=[],
            results_df=pd.DataFrame(),
            threshold_used=threshold,
            risk_thresholds=bounds,
        )

    raw_features: list[dict[str, Any]] = [
        {col: row[col] for col in FEATURE_SCHEMA_COLUMNS}
        for row in prepared.to_dict(orient="records")
    ]
    X_encoded = encoder.transform(raw_features)
    probabilities = np.asarray(model.predict_proba(X_encoded.values), dtype=float)

    items: list[BatchPredictionItem] = []
    rows_out: list[dict[str, Any]] = []
    has_order_id = "order_id" in prepared.columns

    for idx, (row, prob) in enumerate(
        zip(prepared.to_dict(orient="records"), probabilities, strict=True)
    ):
        p = float(prob)
        mode = str(row["shipping_mode"])
        region = str(row["order_region"])
        sched = int(round(float(row["days_for_shipment_scheduled"])))
        sales = float(row["sales_per_customer"])
        order_id = row["order_id"] if has_order_id and pd.notna(row["order_id"]) else None
        hist_rate = (
            historical_mode_rates.get(mode) if historical_mode_rates else None
        )
        delta = compute_mode_delta(p, hist_rate)
        pred_late = predict_class(p, threshold=threshold)
        category = classify_risk_category(p, thresholds=bounds)
        review = should_investigate(p, hist_rate, threshold=threshold)

        item = BatchPredictionItem(
            row_index=idx,
            order_id=order_id,
            shipping_mode=mode,
            order_region=region,
            scheduled_days=sched,
            sales_per_customer=round(sales, 2),
            probability=round(p, 4),
            predicted_late=pred_late,
            risk_category=category,
            historical_mode_rate=round(hist_rate, 4) if hist_rate is not None else None,
            delta_vs_mode=delta,
            needs_investigation=review,
        )
        items.append(item)

        record: dict[str, Any] = {
            "row_index": idx + 1,
            "shipping_mode": mode,
            "order_region": region,
            "scheduled_days": sched,
            "sales_per_customer": round(sales, 2),
            "late_probability": round(p, 4),
            "predicted_late": "Late" if pred_late else "On-Time",
            "risk_category": category,
            "historical_mode_late_rate": (
                round(hist_rate, 4) if hist_rate is not None else None
            ),
            "delta_vs_mode": delta,
            "needs_investigation": "Yes" if review else "No",
        }
        if order_id is not None:
            record = {"order_id": order_id, **record}
        rows_out.append(record)

    results_df = pd.DataFrame(rows_out).sort_values(
        by="late_probability", ascending=False
    ).reset_index(drop=True)

    return BatchPredictionOutput(
        validation=validation,
        items=items,
        results_df=results_df,
        threshold_used=threshold,
        risk_thresholds=bounds,
    )


def build_batch_template(sample_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a clean downloadable CSV template matching the feature schema."""
    if sample_df is not None and not sample_df.empty:
        return sample_df.copy()
    return pd.DataFrame(
        [
            {
                "order_id": "EXAMPLE-1001",
                "shipping_mode": "First Class",
                "days_for_shipment_scheduled": 1,
                "order_month": 10,
                "order_day_of_week": 2,
                "order_region": "Western Europe",
                "benefit_per_order": 42.5,
                "sales_per_customer": 240.0,
                "order_profit_per_order": 42.5,
                "item_count": 2,
                "total_quantity": 3,
                "total_discount": 12.0,
                "avg_unit_price": 84.0,
            },
            {
                "order_id": "EXAMPLE-1002",
                "shipping_mode": "Standard Class",
                "days_for_shipment_scheduled": 4,
                "order_month": 10,
                "order_day_of_week": 4,
                "order_region": "Central America",
                "benefit_per_order": 18.0,
                "sales_per_customer": 120.0,
                "order_profit_per_order": 18.0,
                "item_count": 1,
                "total_quantity": 1,
                "total_discount": 0.0,
                "avg_unit_price": 120.0,
            },
        ],
        columns=BATCH_TEMPLATE_COLUMNS,
    )
