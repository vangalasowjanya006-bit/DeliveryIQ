"""Tests for the Plotly charts adapter.

All functions must return go.Figure. Input data uses minimal synthetic fixtures.
"""

import numpy as np
import plotly.graph_objects as go

from adapters.visualization.plotly_charts import (
    cluster_scatter_2d,
    confusion_matrix_heatmap,
    late_rate_by_region_bar,
    risk_gauge,
    shap_dependence_scatter,
    shap_importance_bar,
    shap_waterfall,
    shipping_mode_bar,
)


# ---------------------------------------------------------------------------
# risk_gauge
# ---------------------------------------------------------------------------
class TestRiskGauge:
    def test_returns_figure(self) -> None:
        fig = risk_gauge(0.75)
        assert isinstance(fig, go.Figure)

    def test_high_risk_probability(self) -> None:
        fig = risk_gauge(0.85)
        assert isinstance(fig, go.Figure)

    def test_low_risk_probability(self) -> None:
        fig = risk_gauge(0.1)
        assert isinstance(fig, go.Figure)

    def test_boundary_probability(self) -> None:
        fig = risk_gauge(0.0)
        assert isinstance(fig, go.Figure)
        fig2 = risk_gauge(1.0)
        assert isinstance(fig2, go.Figure)


# ---------------------------------------------------------------------------
# confusion_matrix_heatmap
# ---------------------------------------------------------------------------
class TestConfusionMatrixHeatmap:
    def test_returns_figure(self) -> None:
        cm = ((50, 10), (5, 35))
        fig = confusion_matrix_heatmap(cm)
        assert isinstance(fig, go.Figure)

    def test_2x2_matrix(self) -> None:
        cm = ((100, 20), (15, 65))
        fig = confusion_matrix_heatmap(cm)
        assert isinstance(fig, go.Figure)

    def test_all_correct_matrix(self) -> None:
        cm = ((80, 0), (0, 120))
        fig = confusion_matrix_heatmap(cm)
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# shap_waterfall
# ---------------------------------------------------------------------------
class TestShapWaterfall:
    def test_returns_figure(self) -> None:
        shap_values = {
            "shipping_mode_First Class": 0.45,
            "days_for_shipment_scheduled": -0.12,
            "benefit_per_order": 0.08,
        }
        fig = shap_waterfall(shap_values, expected_value=0.3)
        assert isinstance(fig, go.Figure)

    def test_more_than_10_features(self) -> None:
        shap_values = {f"feature_{i}": float(i) * 0.05 - 0.25 for i in range(15)}
        fig = shap_waterfall(shap_values, expected_value=0.5)
        assert isinstance(fig, go.Figure)

    def test_empty_shap_values(self) -> None:
        fig = shap_waterfall({}, expected_value=0.0)
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# shap_importance_bar
# ---------------------------------------------------------------------------
class TestShapImportanceBar:
    def test_returns_figure(self) -> None:
        importances = {
            "shipping_mode_First Class": 0.45,
            "days_for_shipment_scheduled": 0.30,
            "benefit_per_order": 0.15,
        }
        fig = shap_importance_bar(importances)
        assert isinstance(fig, go.Figure)

    def test_single_feature(self) -> None:
        fig = shap_importance_bar({"feature_a": 0.9})
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# shap_dependence_scatter
# ---------------------------------------------------------------------------
class TestShapDependenceScatter:
    def test_returns_figure(self) -> None:
        rng = np.random.default_rng(42)
        feature_values = rng.uniform(1, 7, 50).tolist()
        shap_vals = rng.uniform(-0.5, 0.5, 50).tolist()
        fig = shap_dependence_scatter(
            "days_for_shipment_scheduled", feature_values, shap_vals
        )
        assert isinstance(fig, go.Figure)

    def test_small_input(self) -> None:
        fig = shap_dependence_scatter("benefit_per_order", [1.0, 2.0], [0.1, -0.1])
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# cluster_scatter_2d
# ---------------------------------------------------------------------------
class TestClusterScatter2D:
    def test_returns_figure(self) -> None:
        rng = np.random.default_rng(42)
        X_pca = rng.standard_normal((50, 2))
        labels = np.array([0, 1, 2, 3] * 12 + [0, 1])
        fig = cluster_scatter_2d(X_pca, labels)
        assert isinstance(fig, go.Figure)

    def test_with_cohort_labels(self) -> None:
        rng = np.random.default_rng(7)
        X_pca = rng.standard_normal((20, 2))
        labels = np.array([0, 1] * 10)
        cohort_labels = {0: "High-Risk First Class", 1: "Low-Risk Same Day"}
        fig = cluster_scatter_2d(X_pca, labels, cohort_labels=cohort_labels)
        assert isinstance(fig, go.Figure)

    def test_without_cohort_labels(self) -> None:
        rng = np.random.default_rng(0)
        X_pca = rng.standard_normal((30, 2))
        labels = np.array([0, 1, 2] * 10)
        fig = cluster_scatter_2d(X_pca, labels, cohort_labels=None)
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# shipping_mode_bar
# ---------------------------------------------------------------------------
class TestShippingModeBar:
    def test_returns_figure(self) -> None:
        data = {
            "First Class": 0.95,
            "Second Class": 0.76,
            "Standard Class": 0.38,
            "Same Day": 0.15,
        }
        fig = shipping_mode_bar(data)
        assert isinstance(fig, go.Figure)

    def test_single_mode(self) -> None:
        fig = shipping_mode_bar({"Same Day": 0.10})
        assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# late_rate_by_region_bar
# ---------------------------------------------------------------------------
class TestLateRateByRegionBar:
    def test_returns_figure(self) -> None:
        data = {
            "North America": 0.62,
            "Europe": 0.55,
            "Asia": 0.48,
            "South America": 0.70,
        }
        fig = late_rate_by_region_bar(data)
        assert isinstance(fig, go.Figure)

    def test_single_region(self) -> None:
        fig = late_rate_by_region_bar({"Asia": 0.50})
        assert isinstance(fig, go.Figure)


class TestNewDeliveryIQCharts:
    """Contract tests for the DeliveryIQ interactive Plotly charts."""

    def test_risk_color_variants(self) -> None:
        from adapters.visualization.labels import risk_color

        assert risk_color("Critical Risk") != risk_color("Low Risk")
        assert risk_color("High Risk") != risk_color("Medium Risk")
        assert risk_color("Unknown") is not None

    def test_delivery_outcome_donut(self) -> None:
        from adapters.visualization.plotly_charts import delivery_outcome_donut

        assert isinstance(delivery_outcome_donut(45, 55), go.Figure)

    def test_risk_distribution_bar(self) -> None:
        from adapters.visualization.plotly_charts import risk_distribution_bar

        fig = risk_distribution_bar({"Low Risk": 10, "Medium Risk": 20, "High Risk": 30})
        assert isinstance(fig, go.Figure)

    def test_roc_and_pr_curves(self) -> None:
        from adapters.visualization.plotly_charts import pr_curve_chart, roc_curve_chart

        curves = {
            "XGBoost": {
                "fpr": [0.0, 0.5, 1.0],
                "tpr": [0.0, 0.7, 1.0],
                "roc_auc": 0.72,
                "precision": [1.0, 0.7, 0.55],
                "recall": [0.0, 0.6, 1.0],
                "pr_auc": 0.75,
            }
        }
        assert isinstance(roc_curve_chart(curves), go.Figure)
        assert isinstance(pr_curve_chart(curves, baseline_rate=0.55), go.Figure)

    def test_threshold_and_calibration_charts(self) -> None:
        from adapters.visualization.plotly_charts import (
            calibration_reliability_chart,
            threshold_tradeoff_chart,
        )
        from domain.models import ThresholdAnalysisResult, ThresholdPoint

        analysis = ThresholdAnalysisResult(
            points=(
                ThresholdPoint(0.3, 0.60, 0.85, 0.70, 0.70, 85, 55, 15, 45),
                ThresholdPoint(0.5, 0.75, 0.60, 0.67, 0.45, 60, 20, 40, 80),
            ),
            recommended_threshold=0.3,
            selection_criterion="max F1",
        )
        assert isinstance(threshold_tradeoff_chart(analysis, 0.35), go.Figure)
        cal = {
            "XGBoost": {
                "mean_predicted_value": [0.2, 0.5, 0.8],
                "fraction_of_positives": [0.25, 0.48, 0.82],
                "brier_score": 0.20,
            }
        }
        assert isinstance(calibration_reliability_chart(cal), go.Figure)

    def test_error_breakdown_bar(self) -> None:
        from adapters.visualization.plotly_charts import error_breakdown_bar
        from domain.models import ErrorAnalysisResult

        err = ErrorAnalysisResult(
            true_positives=10,
            true_negatives=12,
            false_positives=3,
            false_negatives=4,
            fp_by_shipping_mode={"Standard Class": 2, "First Class": 1},
            fn_by_shipping_mode={"Standard Class": 4},
            total_by_shipping_mode={"Standard Class": 20, "First Class": 9},
            fp_rate=0.2,
            fn_rate=0.28,
        )
        assert isinstance(error_breakdown_bar(err), go.Figure)

    def test_shap_summary_beeswarm(self) -> None:
        from adapters.visualization.plotly_charts import shap_summary_beeswarm

        rng = np.random.default_rng(0)
        sv = rng.normal(size=(20, 4))
        X = rng.normal(size=(20, 4))
        assert isinstance(
            shap_summary_beeswarm(sv, X, ["f1", "f2", "f3", "f4"], top_n=3), go.Figure
        )
        assert isinstance(shap_summary_beeswarm(np.array([]), np.array([]), []), go.Figure)

    def test_eda_charts(self) -> None:
        import pandas as pd

        from adapters.visualization.plotly_charts import (
            baseline_comparison_bar,
            category_late_rate_bar,
            correlation_heatmap,
            elbow_silhouette_chart,
            missing_values_bar,
            order_value_late_rate_bar,
        )

        corr = pd.DataFrame([[1.0, 0.5], [0.5, 1.0]], columns=["a", "b"], index=["a", "b"])
        assert isinstance(correlation_heatmap(corr), go.Figure)
        assert isinstance(correlation_heatmap(pd.DataFrame()), go.Figure)

        cat = pd.DataFrame(
            {"Category Name": ["Cleats", "Fishing"], "late_rate": [0.55, 0.72], "records": [20, 10]}
        )
        assert isinstance(category_late_rate_bar(cat), go.Figure)
        assert isinstance(category_late_rate_bar(pd.DataFrame()), go.Figure)

        buckets = pd.DataFrame(
            {"value_bucket": ["(0, 100]", "(100, 200]"], "late_rate": [0.5, 0.6], "records": [10, 15]}
        )
        assert isinstance(order_value_late_rate_bar(buckets), go.Figure)
        assert isinstance(order_value_late_rate_bar(pd.DataFrame()), go.Figure)

        assert isinstance(
            elbow_silhouette_chart({2: 100.0, 3: 70.0}, {2: 0.4, 3: 0.5}), go.Figure
        )
        assert isinstance(missing_values_bar({"Order Zipcode": 85}), go.Figure)
        assert isinstance(missing_values_bar({}), go.Figure)
        assert isinstance(
            baseline_comparison_bar(
                [{"Model": "XGB", "F1": 0.66, "Precision": 0.77, "Recall": 0.58, "ROC-AUC": 0.72}]
            ),
            go.Figure,
        )
