"""Training script for DeliveryIQ late delivery risk prediction.

Runs the leakage-safe ML pipeline:
1. Load DataCo CSV (leakage columns dropped automatically).
2. Extract 12 pre-shipment features at order level.
3. Temporal 3-way split (train / validation / test) — or random stability check.
4. Fit FeatureEncoder on training data ONLY (split-before-encode).
5. Train Logistic Regression baseline, XGBoost models, and shipping-mode baseline.
6. Optimize classification threshold on VALIDATION data ONLY (never test).
7. Evaluate final metrics on held-out TEST set (Accuracy, Precision, Recall,
   F1, ROC-AUC, PR-AUC, Brier score, confusion matrix, error analysis).
8. Compute global SHAP importances and log params/metrics/artifacts to MLflow.
9. Persist fitted model bundle + encoder + metadata to artifacts/ for inference.

Usage:
    python scripts/train.py --sample                       # sample data, all models
    python scripts/train.py --sample --save-artifacts      # persist dashboard bundle
    python scripts/train.py                                # full dataset (if present)
    python scripts/train.py --model xgboost-default --sample
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from adapters.data.csv_repository import DataCoCSVRepository  # noqa: E402
from adapters.ml.evaluation import (  # noqa: E402
    compute_calibration_curve_data,
    compute_error_analysis,
    compute_extended_metrics,
    compute_roc_pr_curves,
    compute_shipping_mode_baseline,
    compute_threshold_analysis,
)
from adapters.ml.feature_encoder import FeatureEncoder  # noqa: E402
from adapters.ml.mlflow_tracker import MLflowTracker  # noqa: E402
from adapters.ml.model_store import DEFAULT_ARTIFACTS_DIR, save_model_bundle  # noqa: E402
from adapters.ml.shap_explainer import ShapExplainer  # noqa: E402
from adapters.ml.sklearn_predictor import (  # noqa: E402
    LogisticRegressionPredictor,
    XGBoostPredictor,
)
from application.use_cases import TrainAndEvaluateUseCase  # noqa: E402
from domain.models import TrainingResult  # noqa: E402
from domain.services import extract_features  # noqa: E402

MODEL_CONFIGS: dict[str, tuple[str, Any]] = {
    "logreg": (
        "logreg-baseline",
        LogisticRegressionPredictor(),
    ),
    "xgboost-default": (
        "xgboost-default",
        XGBoostPredictor(n_estimators=100, max_depth=6, learning_rate=0.1),
    ),
    "xgboost-shallow": (
        "xgboost-shallow",
        XGBoostPredictor(n_estimators=200, max_depth=3, learning_rate=0.1),
    ),
    "xgboost-deep": (
        "xgboost-deep",
        XGBoostPredictor(n_estimators=100, max_depth=8, learning_rate=0.05),
    ),
}

SAMPLE_PATH = PROJECT_ROOT / "data" / "sample" / "sample.csv"
FULL_PATH = PROJECT_ROOT / "data" / "raw" / "DataCoSupplyChainDataset.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DeliveryIQ late delivery risk prediction models"
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use 1,000-row sample data instead of full dataset",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_CONFIGS.keys()) + ["all"],
        default="all",
        help="Which model configuration to train (default: all)",
    )
    parser.add_argument(
        "--tracking-uri",
        default="sqlite:///mlflow.db",
        help="MLflow tracking URI (default: sqlite:///mlflow.db)",
    )
    parser.add_argument(
        "--experiment-name",
        default="late-delivery-risk",
        help="MLflow experiment name (default: late-delivery-risk)",
    )
    parser.add_argument(
        "--split",
        choices=["random", "temporal"],
        default="temporal",
        help="Split strategy: temporal (default) or random (stability check)",
    )
    parser.add_argument(
        "--save-artifacts",
        action="store_true",
        help="Save fitted model bundles + evaluation summary to artifacts/",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=str(DEFAULT_ARTIFACTS_DIR),
        help="Output directory for persisted model bundles",
    )
    return parser.parse_args()


def _temporal_three_way_split(
    orders: list[Any],
    raw_features: list[dict[str, Any]],
    labels: np.ndarray,
    *,
    val_size: float = 0.15,
    test_size: float = 0.20,
) -> tuple[list[int], list[int], list[int]]:
    """Chronological 3-way split by order_date (no order crosses splits)."""
    sorted_indices = sorted(range(len(orders)), key=lambda i: orders[i].order_date)
    n = len(sorted_indices)
    train_end = int(n * (1.0 - val_size - test_size))
    val_end = int(n * (1.0 - test_size))
    return (
        sorted_indices[:train_end],
        sorted_indices[train_end:val_end],
        sorted_indices[val_end:],
    )


def run_experiment(
    data_path: Path,
    run_name: str,
    model: Any,
    tracking_uri: str,
    experiment_name: str,
    split_strategy: str = "temporal",
) -> TrainingResult:
    """Run a single training experiment via TrainAndEvaluateUseCase."""
    repo = DataCoCSVRepository(data_path)
    encoder = FeatureEncoder()
    tracker = MLflowTracker(
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
    )
    use_case = TrainAndEvaluateUseCase(
        data_repo=repo,
        feature_encoder=encoder,
        model=model,
        explainer_factory=lambda m, names: ShapExplainer(m.model, names),
        tracker=tracker,
    )
    return use_case.execute(run_name=run_name, split_strategy=split_strategy)


def train_and_persist_dashboard_artifacts(
    data_path: Path,
    artifacts_dir: Path,
    *,
    dataset_label: str = "sample",
    tracking_uri: str | None = None,
    experiment_name: str = "late-delivery-risk",
) -> dict[str, Any]:
    """Train LogReg + XGBoost with strict temporal train/val/test split and save bundles.

    Threshold optimization is performed on the validation split ONLY and then
    evaluated untouched on the final temporal test split.
    """
    repo = DataCoCSVRepository(data_path)
    orders = repo.get_orders()
    labeled_orders = [o for o in orders if o.late_delivery_risk in (0, 1)]
    raw_features = [extract_features(o) for o in labeled_orders]
    labels = np.array([int(o.late_delivery_risk) for o in labeled_orders], dtype=int)

    train_idx, val_idx, test_idx = _temporal_three_way_split(
        labeled_orders, raw_features, labels
    )
    raw_train = [raw_features[i] for i in train_idx]
    raw_val = [raw_features[i] for i in val_idx]
    raw_test = [raw_features[i] for i in test_idx]
    y_train, y_val, y_test = labels[train_idx], labels[val_idx], labels[test_idx]
    modes_train = [str(r["shipping_mode"]) for r in raw_train]
    modes_test = [str(r["shipping_mode"]) for r in raw_test]

    # Fit encoder strictly on train split only
    encoder = FeatureEncoder()
    X_train = encoder.fit_transform(raw_train)
    X_val = encoder.transform(raw_val)
    X_test = encoder.transform(raw_test)
    feature_names = encoder.get_feature_names()

    # Shipping-mode baseline (fit on train only)
    mode_rates, baseline_test_05 = compute_shipping_mode_baseline(
        y_train, modes_train, y_test, modes_test, threshold=0.5
    )

    # Train models
    lr_model = LogisticRegressionPredictor()
    lr_model.train(X_train.values, y_train)
    lr_val_proba = lr_model.predict_proba(X_val.values)
    lr_test_proba = lr_model.predict_proba(X_test.values)

    xgb_model = XGBoostPredictor(n_estimators=100, max_depth=6, learning_rate=0.1)
    xgb_model.train(X_train.values, y_train)
    xgb_val_proba = xgb_model.predict_proba(X_val.values)
    xgb_test_proba = xgb_model.predict_proba(X_test.values)

    # Random split stability check for XGBoost
    r_train, r_test, ry_train, ry_test = train_test_split(
        raw_features, labels, test_size=0.20, random_state=42, stratify=labels
    )
    r_enc = FeatureEncoder()
    rX_train = r_enc.fit_transform(r_train)
    rX_test = r_enc.transform(r_test)
    r_xgb = XGBoostPredictor(n_estimators=100, max_depth=6, learning_rate=0.1)
    r_xgb.train(rX_train.values, ry_train)
    r_metrics = compute_extended_metrics(
        ry_test, r_xgb.predict_proba(rX_test.values), threshold=0.5
    )

    # Threshold optimization on VALIDATION data ONLY
    xgb_thresh_val = compute_threshold_analysis(
        y_val,
        xgb_val_proba,
        criterion="max_f1",
        split_used="validation",
    )
    lr_thresh_val = compute_threshold_analysis(
        y_val,
        lr_val_proba,
        criterion="max_f1",
        split_used="validation",
    )
    rec_th = xgb_thresh_val.recommended_threshold

    # Held-out test metrics at both 0.50 and validation-recommended threshold
    lr_test_05 = compute_extended_metrics(y_test, lr_test_proba, threshold=0.5)
    lr_test_rec = compute_extended_metrics(y_test, lr_test_proba, threshold=rec_th)
    xgb_test_05 = compute_extended_metrics(y_test, xgb_test_proba, threshold=0.5)
    xgb_test_rec = compute_extended_metrics(y_test, xgb_test_proba, threshold=rec_th)
    xgb_test_035 = compute_extended_metrics(y_test, xgb_test_proba, threshold=0.35)

    # Curves, calibration & error analysis
    curves = {
        "XGBoost": compute_roc_pr_curves(y_test, xgb_test_proba),
        "LogisticRegression": compute_roc_pr_curves(y_test, lr_test_proba),
    }
    calibration = {
        "XGBoost": compute_calibration_curve_data(y_test, xgb_test_proba),
        "LogisticRegression": compute_calibration_curve_data(y_test, lr_test_proba),
    }
    xgb_errors_05 = compute_error_analysis(y_test, xgb_test_proba, modes_test, threshold=0.5)
    xgb_errors_035 = compute_error_analysis(y_test, xgb_test_proba, modes_test, threshold=0.35)

    # Global SHAP on held-out test set
    xgb_explainer = ShapExplainer(xgb_model.model, feature_names)
    xgb_global = xgb_explainer.explain_global(X_test.values)

    def _ext_dict(m: Any) -> dict[str, Any]:
        return {
            "accuracy": round(m.accuracy, 4),
            "f1": round(m.f1, 4),
            "precision": round(m.precision, 4),
            "recall": round(m.recall, 4),
            "auc_roc": round(m.auc_roc, 4),
            "pr_auc": round(m.pr_auc, 4),
            "brier_score": round(m.brier_score, 4),
            "flag_rate": round(m.flag_rate, 4),
            "threshold": round(m.threshold, 2),
            "confusion_matrix": [list(r) for r in m.confusion_matrix],
        }

    eval_summary: dict[str, Any] = {
        "dataset_label": dataset_label,
        "n_orders": len(labeled_orders),
        "n_train": len(train_idx),
        "n_val": len(val_idx),
        "n_test": len(test_idx),
        "train_date_range": [
            labeled_orders[train_idx[0]].order_date.strftime("%Y-%m-%d"),
            labeled_orders[train_idx[-1]].order_date.strftime("%Y-%m-%d"),
        ],
        "val_date_range": [
            labeled_orders[val_idx[0]].order_date.strftime("%Y-%m-%d"),
            labeled_orders[val_idx[-1]].order_date.strftime("%Y-%m-%d"),
        ],
        "test_date_range": [
            labeled_orders[test_idx[0]].order_date.strftime("%Y-%m-%d"),
            labeled_orders[test_idx[-1]].order_date.strftime("%Y-%m-%d"),
        ],
        "base_late_rate_test": round(float(np.mean(y_test)), 4),
        "shipping_mode_rates_train": {k: round(v, 4) for k, v in mode_rates.items()},
        "shipping_mode_baseline_test_05": _ext_dict(baseline_test_05),
        "models": {
            "LogisticRegression": {
                "test_at_0_5": _ext_dict(lr_test_05),
                "test_at_recommended": _ext_dict(lr_test_rec),
                "val_recommended_threshold": lr_thresh_val.recommended_threshold,
            },
            "XGBoost": {
                "test_at_0_5": _ext_dict(xgb_test_05),
                "test_at_0_35": _ext_dict(xgb_test_035),
                "test_at_recommended": _ext_dict(xgb_test_rec),
                "val_recommended_threshold": rec_th,
                "random_stability_0_5": _ext_dict(r_metrics),
                "feature_importances": {
                    k: round(v, 4) for k, v in xgb_global.feature_importances.items()
                },
            },
        },
        "threshold_analysis_val": {
            "recommended_threshold": rec_th,
            "selection_criterion": xgb_thresh_val.selection_criterion,
            "split_used": "validation",
            "points": [
                {
                    "threshold": p.threshold,
                    "precision": round(p.precision, 4),
                    "recall": round(p.recall, 4),
                    "f1": round(p.f1, 4),
                    "flag_rate": round(p.flag_rate, 4),
                    "tp": p.tp,
                    "fp": p.fp,
                    "fn": p.fn,
                    "tn": p.tn,
                }
                for p in xgb_thresh_val.points
            ],
        },
        "curves_test": curves,
        "calibration_test": calibration,
        "error_analysis_test": {
            "at_0_5": {
                "tp": xgb_errors_05.true_positives,
                "tn": xgb_errors_05.true_negatives,
                "fp": xgb_errors_05.false_positives,
                "fn": xgb_errors_05.false_negatives,
                "fp_by_mode": xgb_errors_05.fp_by_shipping_mode,
                "fn_by_mode": xgb_errors_05.fn_by_shipping_mode,
                "total_by_mode": xgb_errors_05.total_by_shipping_mode,
                "fp_rate": round(xgb_errors_05.fp_rate, 4),
                "fn_rate": round(xgb_errors_05.fn_rate, 4),
            },
            "at_0_35": {
                "tp": xgb_errors_035.true_positives,
                "tn": xgb_errors_035.true_negatives,
                "fp": xgb_errors_035.false_positives,
                "fn": xgb_errors_035.false_negatives,
                "fp_by_mode": xgb_errors_035.fp_by_shipping_mode,
                "fn_by_mode": xgb_errors_035.fn_by_shipping_mode,
                "total_by_mode": xgb_errors_035.total_by_shipping_mode,
                "fp_rate": round(xgb_errors_035.fp_rate, 4),
                "fn_rate": round(xgb_errors_035.fn_rate, 4),
            },
        },
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    save_model_bundle(
        xgb_model,
        encoder,
        {
            "model_name": "XGBoostPredictor",
            "dataset_label": dataset_label,
            "recommended_threshold": rec_th,
            "default_ops_threshold": 0.35,
            "split_strategy": "temporal_3way",
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(test_idx),
            "metrics_test_0_5": _ext_dict(xgb_test_05),
            "shipping_mode_rates_train": {k: round(v, 4) for k, v in mode_rates.items()},
        },
        artifact_dir=artifacts_dir,
        prefix="routecast_xgb",
    )
    save_model_bundle(
        lr_model,
        encoder,
        {
            "model_name": "LogisticRegressionPredictor",
            "dataset_label": dataset_label,
            "recommended_threshold": lr_thresh_val.recommended_threshold,
            "split_strategy": "temporal_3way",
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "n_test": len(test_idx),
            "metrics_test_0_5": _ext_dict(lr_test_05),
        },
        artifact_dir=artifacts_dir,
        prefix="routecast_logreg",
    )
    (artifacts_dir / "evaluation_summary.json").write_text(
        json.dumps(eval_summary, indent=2), encoding="utf-8"
    )
    logger.success("Saved persisted model bundles and evaluation summary to {}", artifacts_dir)

    if tracking_uri:
        tracker = MLflowTracker(
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
        )
        tracker.start_run(run_name=f"deliveryiq-xgb-{dataset_label}-temporal3way")
        tracker.log_params(
            {
                "dataset_label": dataset_label,
                "split_strategy": "temporal_3way",
                "n_train": str(len(train_idx)),
                "n_val": str(len(val_idx)),
                "n_test": str(len(test_idx)),
                "val_recommended_threshold": str(rec_th),
            }
        )
        tracker.log_params({f"hp_{k}": str(v) for k, v in xgb_model.get_params().items()})
        tracker.log_metrics(
            {
                "accuracy": xgb_test_05.accuracy,
                "f1": xgb_test_05.f1,
                "precision": xgb_test_05.precision,
                "recall": xgb_test_05.recall,
                "auc_roc": xgb_test_05.auc_roc,
                "pr_auc": xgb_test_05.pr_auc,
                "brier_score": xgb_test_05.brier_score,
            }
        )
        tracker.log_model(xgb_model, "model")
        tracker.log_artifact(encoder, "encoder")
        with tempfile.TemporaryDirectory() as tmpdir:
            shap_path = Path(tmpdir) / "shap_importance.json"
            shap_path.write_text(
                json.dumps(xgb_global.feature_importances, indent=2), encoding="utf-8"
            )
            tracker.log_artifact(xgb_global.feature_importances, "shap_importance")
        tracker.end_run()

    return eval_summary


def log_result(result: TrainingResult) -> None:
    """Log training result summary."""
    m = result.metrics
    logger.info("  F1:        {:.4f}", m.f1)
    logger.info("  Precision: {:.4f}", m.precision)
    logger.info("  Recall:    {:.4f}", m.recall)
    logger.info("  AUC-ROC:   {:.4f}", m.auc_roc)
    logger.info("  Confusion Matrix: {}", m.confusion_matrix)

    top_features = sorted(
        result.feature_importances.items(), key=lambda x: abs(x[1]), reverse=True
    )[:5]
    logger.info("  Top 5 features (SHAP):")
    for name, importance in top_features:
        logger.info("    {}: {:.4f}", name, importance)


def main() -> None:
    args = parse_args()
    data_path = SAMPLE_PATH if args.sample else FULL_PATH
    dataset_label = "sample" if args.sample else "full"

    if not data_path.exists():
        logger.error("Dataset not found at {}", data_path)
        logger.error("Use --sample for the committed 1,000-row sample dataset.")
        raise SystemExit(1)

    if args.save_artifacts:
        summary = train_and_persist_dashboard_artifacts(
            data_path=data_path,
            artifacts_dir=Path(args.artifacts_dir),
            dataset_label=dataset_label,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
        )
        logger.info(
            "XGBoost temporal test (0.50): F1={:.4f}, ROC-AUC={:.4f}, PR-AUC={:.4f}, Brier={:.4f}",
            summary["models"]["XGBoost"]["test_at_0_5"]["f1"],
            summary["models"]["XGBoost"]["test_at_0_5"]["auc_roc"],
            summary["models"]["XGBoost"]["test_at_0_5"]["pr_auc"],
            summary["models"]["XGBoost"]["test_at_0_5"]["brier_score"],
        )
        logger.info(
            "Validation recommended threshold: {:.2f}",
            summary["threshold_analysis_val"]["recommended_threshold"],
        )
        return

    configs = (
        list(MODEL_CONFIGS.items())
        if args.model == "all"
        else [(args.model, MODEL_CONFIGS[args.model])]
    )

    results: list[tuple[str, TrainingResult]] = []
    for _, (run_name, model) in configs:
        logger.info("--- {} ---", run_name)
        result = run_experiment(
            data_path=data_path,
            run_name=run_name,
            model=model,
            tracking_uri=args.tracking_uri,
            experiment_name=args.experiment_name,
            split_strategy=args.split,
        )
        log_result(result)
        results.append((run_name, result))

    best = max(results, key=lambda x: x[1].metrics.f1)
    logger.success("Best model by F1: {} (F1={:.4f})", best[0], best[1].metrics.f1)


if __name__ == "__main__":
    main()
