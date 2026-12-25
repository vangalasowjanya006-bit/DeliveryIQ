"""Tests for application/batch_prediction.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adapters.ml.feature_encoder import FeatureEncoder
from adapters.ml.sklearn_predictor import XGBoostPredictor
from application.batch_prediction import (
    FEATURE_SCHEMA_COLUMNS,
    build_batch_template,
    score_batch,
    validate_and_prepare_batch,
)
from domain.models import RiskThresholds
from domain.services import extract_features


@pytest.fixture
def fitted_pipeline(synthetic_orders):
    raw = [extract_features(o) for o in synthetic_orders]
    y = np.array([o.late_delivery_risk for o in synthetic_orders], dtype=int)
    encoder = FeatureEncoder()
    X = encoder.fit_transform(raw)
    model = XGBoostPredictor(n_estimators=20, max_depth=3)
    model.train(X.values, y)
    return encoder, model


class TestBatchValidation:
    def test_valid_feature_schema_passes(self) -> None:
        df = build_batch_template()
        report, prepared = validate_and_prepare_batch(df)
        assert report.is_valid is True
        assert report.schema_detected == "feature"
        assert len(prepared) == 2

    def test_empty_csv_rejected(self) -> None:
        df = pd.DataFrame(columns=list(FEATURE_SCHEMA_COLUMNS))
        report, _ = validate_and_prepare_batch(df)
        assert report.is_valid is False
        assert report.schema_detected == "empty"
        assert any("no data rows" in e.lower() for e in report.errors)

    def test_missing_required_columns_rejected(self) -> None:
        df = pd.DataFrame({"foo": [1, 2], "bar": ["a", "b"]})
        report, _ = validate_and_prepare_batch(df)
        assert report.is_valid is False
        assert report.schema_detected == "invalid"
        assert len(report.errors) >= 1

    def test_extra_columns_ignored_with_warning(self) -> None:
        df = build_batch_template()
        df["extra_notes"] = ["urgent", "normal"]
        report, _ = validate_and_prepare_batch(df)
        assert report.is_valid is True
        assert "extra_notes" in report.ignored_columns
        assert any("extra" in w.lower() for w in report.warnings)

    def test_leakage_columns_dropped_automatically(self) -> None:
        df = build_batch_template()
        df["Delivery Status"] = ["Late delivery", "Advance shipping"]
        df["Days for shipping (real)"] = [5, 2]
        report, prepared = validate_and_prepare_batch(df)
        assert report.is_valid is True
        assert "Delivery Status" in report.leakage_columns_dropped
        assert "Days for shipping (real)" in report.leakage_columns_dropped
        assert "Delivery Status" not in prepared.columns

    def test_missing_and_invalid_numeric_values_handled(self) -> None:
        df = build_batch_template()
        df["benefit_per_order"] = [10.0, np.nan]
        df["total_discount"] = ["bad_num", 5.0]
        # 1/2 invalid = 50% (not strictly > 50%), should fill with warning
        report, prepared = validate_and_prepare_batch(df)
        assert report.is_valid is True
        assert "benefit_per_order" in report.missing_values_filled
        assert "total_discount" in report.invalid_numeric_cells
        assert prepared["benefit_per_order"].isna().sum() == 0

    def test_mostly_invalid_numeric_column_rejected(self) -> None:
        df = build_batch_template()
        df["sales_per_customer"] = ["abc", "def"]
        report, _ = validate_and_prepare_batch(df)
        assert report.is_valid is False
        assert any("sales_per_customer" in e for e in report.errors)

    def test_dataco_raw_schema_supported(self) -> None:
        df = pd.read_csv("data/sample/sample.csv").head(20)
        report, prepared = validate_and_prepare_batch(df)
        assert report.is_valid is True
        assert report.schema_detected == "dataco"
        assert len(prepared) <= 20


class TestBatchScoring:
    def test_scores_match_individual_predictions(self, fitted_pipeline) -> None:
        encoder, model = fitted_pipeline
        df = build_batch_template()
        out = score_batch(
            df,
            encoder,
            model,
            threshold=0.35,
            historical_mode_rates={"First Class": 0.95, "Standard Class": 0.38},
        )
        assert out.validation.is_valid is True
        assert len(out.results_df) == 2
        assert list(out.results_df["late_probability"]) == sorted(
            out.results_df["late_probability"], reverse=True
        )
        # Check consistency with direct model inference
        raw = [
            {c: row[c] for c in FEATURE_SCHEMA_COLUMNS}
            for row in df.to_dict(orient="records")
        ]
        direct_probs = model.predict_proba(encoder.transform(raw).values)
        scored_map = {
            r.order_id: r.probability for r in out.items
        }
        assert scored_map["EXAMPLE-1001"] == pytest.approx(
            round(float(direct_probs[0]), 4), abs=1e-4
        )
        assert scored_map["EXAMPLE-1002"] == pytest.approx(
            round(float(direct_probs[1]), 4), abs=1e-4
        )

    def test_critical_tier_supported(self, fitted_pipeline) -> None:
        encoder, model = fitted_pipeline
        df = build_batch_template()
        bounds = RiskThresholds(medium_min=0.40, high_min=0.70, critical_min=0.85)
        out = score_batch(df, encoder, model, threshold=0.35, risk_thresholds=bounds)
        assert out.validation.is_valid is True
        assert set(out.results_df["risk_category"]).issubset(
            {"Low Risk", "Medium Risk", "High Risk", "Critical Risk"}
        )

    def test_threshold_change_does_not_change_probabilities(self, fitted_pipeline) -> None:
        encoder, model = fitted_pipeline
        df = build_batch_template()
        out_low = score_batch(df, encoder, model, threshold=0.20)
        out_high = score_batch(df, encoder, model, threshold=0.80)
        p_low = {i.order_id: i.probability for i in out_low.items}
        p_high = {i.order_id: i.probability for i in out_high.items}
        assert p_low == p_high

    def test_invalid_csv_returns_empty_results(self, fitted_pipeline) -> None:
        encoder, model = fitted_pipeline
        out = score_batch(pd.DataFrame({"bad": [1]}), encoder, model)
        assert out.validation.is_valid is False
        assert out.results_df.empty
