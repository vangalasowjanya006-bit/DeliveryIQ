"""Model evaluation adapter.

Computes classification metrics, threshold analysis, ROC/PR curves,
calibration diagnostics, error analysis, and shipping-mode baseline
comparisons using sklearn. Returns pure domain value objects.
"""

from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from domain.models import (
    ErrorAnalysisResult,
    ExtendedMetricsResult,
    MetricsResult,
    ThresholdAnalysisResult,
    ThresholdPoint,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> MetricsResult:
    """Compute classification metrics.

    F1 is the primary metric — accuracy is misleading with 55/45 class split.
    """
    cm = confusion_matrix(y_true, y_pred)
    return MetricsResult(
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        auc_roc=float(roc_auc_score(y_true, y_proba))
        if len(np.unique(y_true)) > 1
        else 0.0,
        confusion_matrix=tuple(tuple(int(x) for x in row) for row in cm),
    )


def compute_extended_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> ExtendedMetricsResult:
    """Compute comprehensive metrics at a given probability threshold.

    Includes accuracy, precision, recall, F1, ROC-AUC, PR-AUC (average precision),
    Brier score, flag rate, and 2x2 confusion matrix.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred_arr = (y_proba_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    has_both = len(np.unique(y_true_arr)) > 1
    auc_roc = float(roc_auc_score(y_true_arr, y_proba_arr)) if has_both else 0.0
    pr_auc = (
        float(average_precision_score(y_true_arr, y_proba_arr)) if has_both else 0.0
    )

    return ExtendedMetricsResult(
        accuracy=float(accuracy_score(y_true_arr, y_pred_arr)),
        f1=float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        precision=float(precision_score(y_true_arr, y_pred_arr, zero_division=0)),
        recall=float(recall_score(y_true_arr, y_pred_arr, zero_division=0)),
        auc_roc=auc_roc,
        pr_auc=pr_auc,
        brier_score=float(brier_score_loss(y_true_arr, y_proba_arr)),
        flag_rate=float(np.mean(y_pred_arr)),
        confusion_matrix=tuple(tuple(int(x) for x in row) for row in cm),
        threshold=float(threshold),
    )


def compute_threshold_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Sequence[float] | None = None,
    *,
    criterion: str = "max_f1",
    min_precision: float = 0.55,
    split_used: str = "validation",
) -> ThresholdAnalysisResult:
    """Evaluate classification metrics across candidate thresholds.

    MUST be called on validation data (never the final held-out test set)
    when selecting a recommended operating threshold.

    Args:
        y_true: True binary labels (0/1).
        y_proba: Predicted probabilities for the positive class.
        thresholds: Candidate thresholds in (0, 1). Defaults to 0.05..0.95 step 0.05.
        criterion: Selection rule — 'max_f1' or 'max_recall_at_min_precision'.
        min_precision: Floor used when criterion='max_recall_at_min_precision'.
        split_used: Label documenting which split produced the sweep.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    grid = (
        list(thresholds)
        if thresholds is not None
        else [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]
    )

    points: list[ThresholdPoint] = []
    for th in grid:
        y_pred = (y_proba_arr >= th).astype(int)
        cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        points.append(
            ThresholdPoint(
                threshold=float(th),
                precision=float(precision_score(y_true_arr, y_pred, zero_division=0)),
                recall=float(recall_score(y_true_arr, y_pred, zero_division=0)),
                f1=float(f1_score(y_true_arr, y_pred, zero_division=0)),
                flag_rate=float(np.mean(y_pred)),
                tp=tp,
                fp=fp,
                fn=fn,
                tn=tn,
            )
        )

    if not points:
        raise ValueError("thresholds must be non-empty.")

    if criterion == "max_recall_at_min_precision":
        eligible = [p for p in points if p.precision >= min_precision]
        if eligible:
            best = max(eligible, key=lambda p: (p.recall, p.f1, -p.threshold))
            desc = (
                f"Maximum recall with precision >= {min_precision:.0%} "
                f"on {split_used} data"
            )
        else:
            best = max(points, key=lambda p: (p.f1, p.precision))
            desc = (
                f"Fallback to maximum F1 (no threshold met precision >= "
                f"{min_precision:.0%}) on {split_used} data"
            )
    else:
        best = max(points, key=lambda p: (p.f1, p.precision, -p.threshold))
        desc = f"Maximum F1-score on {split_used} data"

    return ThresholdAnalysisResult(
        points=tuple(points),
        recommended_threshold=best.threshold,
        selection_criterion=desc,
        split_used=split_used,
    )


def compute_error_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    shipping_modes: Sequence[str],
    threshold: float = 0.5,
) -> ErrorAnalysisResult:
    """Break down true/false positives and negatives overall and by shipping mode."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred_arr = (y_proba_arr >= threshold).astype(int)

    tp = int(np.sum((y_true_arr == 1) & (y_pred_arr == 1)))
    tn = int(np.sum((y_true_arr == 0) & (y_pred_arr == 0)))
    fp = int(np.sum((y_true_arr == 0) & (y_pred_arr == 1)))
    fn = int(np.sum((y_true_arr == 1) & (y_pred_arr == 0)))

    fp_by_mode: dict[str, int] = defaultdict(int)
    fn_by_mode: dict[str, int] = defaultdict(int)
    total_by_mode: dict[str, int] = defaultdict(int)

    for yt, yp, mode in zip(y_true_arr, y_pred_arr, shipping_modes, strict=True):
        total_by_mode[mode] += 1
        if yt == 0 and yp == 1:
            fp_by_mode[mode] += 1
        elif yt == 1 and yp == 0:
            fn_by_mode[mode] += 1

    actual_neg = tn + fp
    actual_pos = tp + fn
    return ErrorAnalysisResult(
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        fp_by_shipping_mode=dict(fp_by_mode),
        fn_by_shipping_mode=dict(fn_by_mode),
        total_by_shipping_mode=dict(total_by_mode),
        fp_rate=(fp / actual_neg) if actual_neg > 0 else 0.0,
        fn_rate=(fn / actual_pos) if actual_pos > 0 else 0.0,
    )


def compute_roc_pr_curves(
    y_true: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, list[float] | float]:
    """Compute ROC and Precision-Recall curve coordinates and areas."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    if len(np.unique(y_true_arr)) < 2:
        return {
            "fpr": [0.0, 1.0],
            "tpr": [0.0, 1.0],
            "roc_auc": 0.0,
            "precision": [1.0, 0.0],
            "recall": [0.0, 1.0],
            "pr_auc": 0.0,
        }

    fpr, tpr, _ = roc_curve(y_true_arr, y_proba_arr)
    prec, rec, _ = precision_recall_curve(y_true_arr, y_proba_arr)
    return {
        "fpr": [float(x) for x in fpr],
        "tpr": [float(x) for x in tpr],
        "roc_auc": float(roc_auc_score(y_true_arr, y_proba_arr)),
        "precision": [float(x) for x in prec],
        "recall": [float(x) for x in rec],
        "pr_auc": float(average_precision_score(y_true_arr, y_proba_arr)),
    }


def compute_calibration_curve_data(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 8,
) -> dict[str, list[float] | float]:
    """Compute reliability diagram bin values and Brier score."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    frac_pos, mean_pred = calibration_curve(
        y_true_arr, y_proba_arr, n_bins=n_bins, strategy="uniform"
    )
    return {
        "mean_predicted_value": [float(x) for x in mean_pred],
        "fraction_of_positives": [float(x) for x in frac_pos],
        "brier_score": float(brier_score_loss(y_true_arr, y_proba_arr)),
    }


def compute_shipping_mode_baseline(
    y_train: np.ndarray,
    modes_train: Sequence[str],
    y_test: np.ndarray,
    modes_test: Sequence[str],
    threshold: float = 0.5,
) -> tuple[dict[str, float], ExtendedMetricsResult]:
    """Fit a simple shipping-mode lookup baseline on training data ONLY.

    Predicts the training-set historical late rate for each shipping mode
    (falling back to overall training late rate for unseen modes).
    """
    y_train_arr = np.asarray(y_train, dtype=int)
    global_rate = float(np.mean(y_train_arr)) if len(y_train_arr) > 0 else 0.5

    counts: dict[str, int] = defaultdict(int)
    late_counts: dict[str, int] = defaultdict(int)
    for y_val, mode in zip(y_train_arr, modes_train, strict=True):
        counts[mode] += 1
        late_counts[mode] += int(y_val)

    mode_rates = {
        mode: late_counts[mode] / counts[mode] for mode in counts if counts[mode] > 0
    }
    test_proba = np.array(
        [mode_rates.get(m, global_rate) for m in modes_test], dtype=float
    )
    metrics = compute_extended_metrics(y_test, test_proba, threshold=threshold)
    return mode_rates, metrics
