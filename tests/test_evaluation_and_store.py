"""Tests for extended evaluation, model persistence, risk classification, and data profiling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adapters.ml.evaluation import (
    compute_calibration_curve_data,
    compute_error_analysis,
    compute_extended_metrics,
    compute_roc_pr_curves,
    compute_shipping_mode_baseline,
    compute_threshold_analysis,
)
from adapters.ml.feature_encoder import FeatureEncoder
from adapters.ml.model_store import (
    ArtifactLoadError,
    load_model_bundle,
    save_model_bundle,
)
from adapters.ml.sklearn_predictor import XGBoostPredictor
from application.data_profiling import (
    check_duplicate_order_ids,
    compute_order_value_buckets,
    profile_dataframe,
)
from domain.models import RiskThresholds
from domain.services import (
    classify_risk_category,
    compute_mode_delta,
    extract_features,
    predict_class,
    should_investigate,
)


class TestRiskClassification:
    def test_non_overlapping_default_categories(self) -> None:
        assert classify_risk_category(0.0) == "Low Risk"
        assert classify_risk_category(0.399) == "Low Risk"
        assert classify_risk_category(0.40) == "Medium Risk"
        assert classify_risk_category(0.699) == "Medium Risk"
        assert classify_risk_category(0.70) == "High Risk"
        assert classify_risk_category(0.99) == "High Risk"

    def test_critical_tier_boundaries(self) -> None:
        bounds = RiskThresholds(medium_min=0.40, high_min=0.70, critical_min=0.85)
        assert classify_risk_category(0.84, bounds) == "High Risk"
        assert classify_risk_category(0.85, bounds) == "Critical Risk"

    def test_invalid_thresholds_raise(self) -> None:
        with pytest.raises(ValueError, match="medium_min"):
            RiskThresholds(medium_min=0.70, high_min=0.40)
        with pytest.raises(ValueError, match="critical_min"):
            RiskThresholds(medium_min=0.40, high_min=0.70, critical_min=0.65)

    def test_predict_class_and_delta(self) -> None:
        assert predict_class(0.35, 0.35) is True
        assert predict_class(0.34, 0.35) is False
        assert compute_mode_delta(0.60, 0.38) == pytest.approx(0.22)
        assert compute_mode_delta(0.60, None) is None
        assert should_investigate(0.60, 0.38, threshold=0.70, delta_threshold=0.15) is True
        assert should_investigate(0.20, 0.25, threshold=0.50, delta_threshold=0.15) is False


class TestExtendedEvaluation:
    def test_extended_metrics_range(self) -> None:
        y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0])
        y_proba = np.array([0.1, 0.4, 0.8, 0.9, 0.3, 0.6, 0.2, 0.25])
        m = compute_extended_metrics(y_true, y_proba, threshold=0.5)
        assert 0.0 <= m.accuracy <= 1.0
        assert 0.0 <= m.f1 <= 1.0
        assert 0.0 <= m.pr_auc <= 1.0
        assert 0.0 <= m.brier_score <= 1.0
        assert 0.0 <= m.flag_rate <= 1.0

    def test_threshold_analysis_selects_valid_threshold(self) -> None:
        y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0])
        y_proba = np.array([0.1, 0.3, 0.8, 0.7, 0.25, 0.55, 0.45, 0.2, 0.9, 0.4])
        res = compute_threshold_analysis(
            y_true, y_proba, criterion="max_f1", split_used="validation"
        )
        assert res.split_used == "validation"
        assert 0.05 <= res.recommended_threshold <= 0.95
        assert len(res.points) >= 10

    def test_threshold_analysis_max_recall_criterion(self) -> None:
        y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 0])
        y_proba = np.array([0.1, 0.3, 0.8, 0.7, 0.25, 0.55, 0.45, 0.2, 0.9, 0.4])
        res = compute_threshold_analysis(
            y_true,
            y_proba,
            criterion="max_recall_at_min_precision",
            min_precision=0.70,
        )
        assert "precision >= 70%" in res.selection_criterion

    def test_error_analysis_sums_match(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.8, 0.2, 0.3, 0.9])
        modes = ["First Class", "Standard Class", "Standard Class", "First Class"]
        err = compute_error_analysis(y_true, y_proba, modes, threshold=0.5)
        assert err.true_positives == 1
        assert err.true_negatives == 1
        assert err.false_positives == 1
        assert err.false_negatives == 1
        assert err.fp_by_shipping_mode["First Class"] == 1
        assert err.fn_by_shipping_mode["Standard Class"] == 1

    def test_roc_pr_and_calibration_curves(self) -> None:
        y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0])
        y_proba = np.array([0.1, 0.4, 0.8, 0.9, 0.3, 0.6, 0.2, 0.25])
        curves = compute_roc_pr_curves(y_true, y_proba)
        assert 0.0 <= float(curves["roc_auc"]) <= 1.0
        assert 0.0 <= float(curves["pr_auc"]) <= 1.0
        cal = compute_calibration_curve_data(y_true, y_proba, n_bins=4)
        assert 0.0 <= float(cal["brier_score"]) <= 1.0

    def test_shipping_mode_baseline(self) -> None:
        y_train = np.array([1, 1, 1, 0, 0, 0])
        modes_train = ["First Class", "First Class", "First Class", "Standard Class", "Standard Class", "Standard Class"]
        y_test = np.array([1, 0])
        modes_test = ["First Class", "Standard Class"]
        rates, metrics = compute_shipping_mode_baseline(
            y_train, modes_train, y_test, modes_test, threshold=0.5
        )
        assert rates["First Class"] == pytest.approx(1.0)
        assert rates["Standard Class"] == pytest.approx(0.0)
        assert metrics.f1 == pytest.approx(1.0)


class TestModelStore:
    def test_save_and_load_roundtrip(self, tmp_path, synthetic_orders) -> None:
        raw = [extract_features(o) for o in synthetic_orders]
        y = np.array([o.late_delivery_risk for o in synthetic_orders], dtype=int)
        encoder = FeatureEncoder()
        X = encoder.fit_transform(raw)
        model = XGBoostPredictor(n_estimators=10, max_depth=3)
        model.train(X.values, y)

        save_model_bundle(
            model,
            encoder,
            {"model_name": "XGBoostPredictor", "test_key": "ok"},
            artifact_dir=tmp_path,
            prefix="test_xgb",
        )
        loaded = load_model_bundle(artifact_dir=tmp_path, prefix="test_xgb")
        assert loaded.metadata["test_key"] == "ok"
        assert loaded.feature_names == encoder.get_feature_names()
        np.testing.assert_allclose(
            loaded.model.predict_proba(X.values[:5]),
            model.predict_proba(X.values[:5]),
        )

    def test_missing_bundle_raises(self, tmp_path) -> None:
        with pytest.raises(ArtifactLoadError, match="missing"):
            load_model_bundle(artifact_dir=tmp_path, prefix="nonexistent")

    def test_incompatible_schema_raises(self, tmp_path, synthetic_orders) -> None:
        raw = [extract_features(o) for o in synthetic_orders]
        y = np.array([o.late_delivery_risk for o in synthetic_orders], dtype=int)
        encoder = FeatureEncoder()
        X = encoder.fit_transform(raw)
        model = XGBoostPredictor(n_estimators=10, max_depth=3)
        model.train(X.values, y)
        bundle = save_model_bundle(
            model, encoder, {}, artifact_dir=tmp_path, prefix="bad_schema"
        )
        import json

        meta = json.loads(bundle.metadata_path.read_text(encoding="utf-8"))
        meta["schema_version"] = "99.0"
        bundle.metadata_path.write_text(json.dumps(meta), encoding="utf-8")
        with pytest.raises(ArtifactLoadError, match="schema version"):
            load_model_bundle(artifact_dir=tmp_path, prefix="bad_schema")


class TestDataProfiling:
    def test_profile_sample_csv(self) -> None:
        df = pd.read_csv("data/sample/sample.csv")
        prof = profile_dataframe(df)
        assert prof.row_count == 1000
        assert prof.unique_orders == 994
        assert prof.duplicate_rows == 0
        assert "Order Zipcode" in prof.missing_by_column
        assert not prof.correlation_matrix.empty
        assert not prof.category_late_rates.empty
        assert not prof.shipping_mode_summary.empty

    def test_order_value_buckets_and_duplicates(self) -> None:
        df = pd.read_csv("data/sample/sample.csv")
        buckets = compute_order_value_buckets(df, n_bins=5)
        assert len(buckets) >= 3
        dup = check_duplicate_order_ids(df)
        assert dup["has_order_id"] is True
        assert dup["unique_orders"] == 994
        assert dup["multi_item_orders"] == 6
