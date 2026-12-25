"""Model Performance page — comparative evaluation & threshold optimization."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from adapters.visualization.plotly_charts import (
    baseline_comparison_bar,
    calibration_reliability_chart,
    confusion_matrix_heatmap,
    error_breakdown_bar,
    pr_curve_chart,
    roc_curve_chart,
    threshold_tradeoff_chart,
)
from app.components import ui_theme
from domain.models import (
    ErrorAnalysisResult,
    ThresholdAnalysisResult,
    ThresholdPoint,
)
from domain.services import DEFAULT_RISK_THRESHOLD

_DEFAULT_FULL_SHIPPING_SHAP_PCT = 72.7
_BARELY_F1_GAP = 0.02


def model_bottom_line(
    lr_f1: float,
    xgb_f1: float,
    use_full: bool,
    *,
    shipping_shap_pct: float | None = None,
) -> str:
    """Decision summary: does XGBoost meaningfully beat the simpler model?"""
    gap = xgb_f1 - lr_f1
    trails = gap <= 0
    barely = gap < _BARELY_F1_GAP
    if trails:
        answer = f"No: {gap:+.3f} F1"
    elif barely:
        answer = f"Barely: {gap:+.3f} F1"
    else:
        answer = f"Yes: {gap:+.3f} F1"
    test_name = "the time-based test" if use_full else "this 994-order sample"
    pct_val = (
        shipping_shap_pct
        if shipping_shap_pct is not None
        else _DEFAULT_FULL_SHIPPING_SHAP_PCT
    )
    sentences = [
        (
            f"XGBoost scores F1 {xgb_f1:.2f} against {lr_f1:.2f} for logistic "
            f"regression on {test_name}."
        ),
    ]
    if use_full:
        sentences.append(
            f"Shipping mode explains most of the signal ({pct_val:.0f}% "
            "of SHAP), so the model largely re-learns a shipping-mode lookup."
        )
    else:
        sentences.append(
            "The shipping-mode flags dominate the score, so the model largely "
            "re-learns a shipping-mode lookup."
        )
    return ui_theme.bottom_line(
        question="Does a complex model beat a simple rule?",
        answer=answer,
        tone="caution" if barely else "good",
        sentences=sentences,
        act=(
            "Use the shipping-mode rule; keep the model only for ranking."
            if barely
            else "Use the model, and keep the simple rule as a baseline check."
        ),
        confidence="High" if use_full else "Low",
        confidence_why=(
            "Evaluated on chronologically later orders the model never saw."
            if use_full
            else "Small sample split only. Switch to Full dataset for the precomputed 65,752-order metrics."
        ),
        would_change="New carriers, richer operational signals, or SLA changes",
    )


def _threshold_obj_from_dict(data: dict[str, Any]) -> ThresholdAnalysisResult:
    points = tuple(
        ThresholdPoint(
            threshold=float(p["threshold"]),
            precision=float(p["precision"]),
            recall=float(p["recall"]),
            f1=float(p["f1"]),
            flag_rate=float(p["flag_rate"]),
            tp=int(p["tp"]),
            fp=int(p["fp"]),
            fn=int(p["fn"]),
            tn=int(p["tn"]),
        )
        for p in data["points"]
    )
    return ThresholdAnalysisResult(
        points=points,
        recommended_threshold=float(data["recommended_threshold"]),
        selection_criterion=str(data["selection_criterion"]),
        split_used=str(data.get("split_used", "validation")),
    )


def _error_obj_from_dict(data: dict[str, Any]) -> ErrorAnalysisResult:
    return ErrorAnalysisResult(
        true_positives=int(data["tp"]),
        true_negatives=int(data["tn"]),
        false_positives=int(data["fp"]),
        false_negatives=int(data["fn"]),
        fp_by_shipping_mode=dict(data["fp_by_mode"]),
        fn_by_shipping_mode=dict(data["fn_by_mode"]),
        total_by_shipping_mode=dict(data["total_by_mode"]),
        fp_rate=float(data["fp_rate"]),
        fn_rate=float(data["fn_rate"]),
    )


def render_model_tab(
    pipeline: dict[str, Any],
    full_metrics: dict[str, Any] | None = None,
    use_full: bool = True,
    *,
    selected_threshold: float = DEFAULT_RISK_THRESHOLD,
) -> None:
    """Render Page 5 — Model Performance with editorial verdict and clean tabs."""
    eval_summary: dict[str, Any] | None = pipeline.get("eval_summary")
    showing_full = bool(use_full and full_metrics)
    model_report = pipeline.get("model_report") or {}
    reported_share = (
        model_report.get("models", {})
        .get("xgboost_default_temporal", {})
        .get("shipping_mode_share_of_mean_abs_shap")
    )
    shipping_shap_pct = (
        float(reported_share) * 100.0
        if isinstance(reported_share, (int, float))
        else _DEFAULT_FULL_SHIPPING_SHAP_PCT
    )

    ui_theme.render(
        ui_theme.header(
            eyebrow="Model Performance · Temporal Evaluation",
            headline="How accurately do the models rank late orders?",
            summary=(
                "Benchmarking a non-ML shipping-mode baseline, Logistic Regression, and XGBoost "
                "on chronologically held-out orders. Toggle Full vs Sample in the controls bar above."
            ),
        )
    )

    if showing_full and full_metrics:
        lr = full_metrics["models"]["LogisticRegression"]
        xgb = full_metrics["models"]["XGBoost"]
        lr_f1, xgb_f1 = lr["f1"], xgb["f1"]
        lr_cm = tuple(tuple(r) for r in lr["confusion_matrix"])
        xgb_cm = tuple(tuple(r) for r in xgb["confusion_matrix"])
        train_n = full_metrics.get("train_size", 52601)
        test_n = full_metrics.get("test_size", 13151)
        source_msg = (
            f"Precomputed full-dataset headline metrics: {train_n:,} train / {test_n:,} held-out future test orders "
            "(data/metrics/full_run_metrics.json). Interactive ROC/PR curves, threshold sweep, and error breakdown "
            "use the reproducible 3-way sample split (994 unique orders)."
        )
    elif eval_summary:
        lr = eval_summary["models"]["LogisticRegression"]["test_at_0_5"]
        xgb = eval_summary["models"]["XGBoost"]["test_at_0_5"]
        lr_f1, xgb_f1 = lr["f1"], xgb["f1"]
        lr_cm = tuple(tuple(r) for r in lr["confusion_matrix"])
        xgb_cm = tuple(tuple(r) for r in xgb["confusion_matrix"])
        source_msg = (
            f"Live sample 3-way temporal split: {eval_summary['n_train']} train / "
            f"{eval_summary['n_val']} validation / {eval_summary['n_test']} test orders "
            "(994 unique orders from 1,000 sample lines)."
        )
    else:
        lr_m = pipeline["logreg_result"].metrics
        xgb_m = pipeline["xgb_result"].metrics
        lr = {"f1": lr_m.f1, "precision": lr_m.precision, "recall": lr_m.recall, "auc_roc": lr_m.auc_roc}
        xgb = {"f1": xgb_m.f1, "precision": xgb_m.precision, "recall": xgb_m.recall, "auc_roc": xgb_m.auc_roc}
        lr_f1, xgb_f1 = lr_m.f1, xgb_m.f1
        lr_cm, xgb_cm = lr_m.confusion_matrix, xgb_m.confusion_matrix
        source_msg = "Showing sample evaluation metrics."

    ui_theme.render(
        model_bottom_line(
            lr_f1, xgb_f1, showing_full, shipping_shap_pct=shipping_shap_pct
        )
    )
    ui_theme.render(
        ui_theme.kpi_strip(
            [
                ("XGBoost F1 (0.50)", f"{xgb_f1:.4f}", "Held-out temporal test", "neutral"),
                ("LogReg F1 (0.50)", f"{lr_f1:.4f}", "Linear baseline", "neutral"),
                ("F1 lift (XGB − LR)", f"{xgb_f1 - lr_f1:+.4f}", "Modest difference", "caution" if abs(xgb_f1 - lr_f1) < 0.02 else "good"),
                ("XGBoost ROC-AUC", f"{xgb['auc_roc']:.4f}", f"vs LogReg {lr['auc_roc']:.4f}", "neutral"),
            ]
        )
    )
    ui_theme.render(ui_theme.source_note(source_msg, warn=not showing_full))

    tab_cmp, tab_thresh, tab_curves, tab_err = st.tabs(
        [
            "Model Comparison",
            "Threshold Optimization (Validation)",
            "ROC, PR & Calibration",
            "Error Analysis & Baselines",
        ]
    )

    with tab_cmp:
        rows: list[dict[str, Any]] = [
            {
                "Model": "Logistic Regression (Temporal, 0.50)",
                "Accuracy": lr.get("accuracy"),
                "F1": lr["f1"],
                "Precision": lr["precision"],
                "Recall": lr["recall"],
                "ROC-AUC": lr["auc_roc"],
                "PR-AUC": lr.get("pr_auc"),
                "Brier": lr.get("brier_score"),
            },
            {
                "Model": "XGBoost (Temporal, 0.50)",
                "Accuracy": xgb.get("accuracy"),
                "F1": xgb["f1"],
                "Precision": xgb["precision"],
                "Recall": xgb["recall"],
                "ROC-AUC": xgb["auc_roc"],
                "PR-AUC": xgb.get("pr_auc"),
                "Brier": xgb.get("brier_score"),
            },
        ]
        if eval_summary and not showing_full:
            base_m = eval_summary["shipping_mode_baseline_test_05"]
            rows.insert(
                0,
                {
                    "Model": "Shipping-Mode Baseline (0.50)",
                    "Accuracy": base_m["accuracy"],
                    "F1": base_m["f1"],
                    "Precision": base_m["precision"],
                    "Recall": base_m["recall"],
                    "ROC-AUC": base_m["auc_roc"],
                    "PR-AUC": base_m["pr_auc"],
                    "Brier": base_m["brier_score"],
                },
            )
            xgb_035 = eval_summary["models"]["XGBoost"]["test_at_0_35"]
            rows.append(
                {
                    "Model": "XGBoost (Ops Threshold, 0.35)",
                    "Accuracy": xgb_035["accuracy"],
                    "F1": xgb_035["f1"],
                    "Precision": xgb_035["precision"],
                    "Recall": xgb_035["recall"],
                    "ROC-AUC": xgb_035["auc_roc"],
                    "PR-AUC": xgb_035["pr_auc"],
                    "Brier": xgb_035["brier_score"],
                }
            )

        c_bar, c_tbl = st.columns([1.2, 1.0], gap="large")
        with c_bar:
            ui_theme.render(ui_theme.section_title("Metric comparison chart"))
            chart_rows = [
                {"Model": r["Model"], "F1": r["F1"], "Precision": r["Precision"], "Recall": r["Recall"], "ROC-AUC": r["ROC-AUC"]}
                for r in rows
            ]
            st.plotly_chart(baseline_comparison_bar(chart_rows), width="stretch", config={"displayModeBar": False})
        with c_tbl:
            ui_theme.render(ui_theme.section_title("Detailed metrics table"))
            display_df = pd.DataFrame(rows)
            fmt = {
                c: "{:.4f}"
                for c in ["Accuracy", "F1", "Precision", "Recall", "ROC-AUC", "PR-AUC", "Brier"]
                if c in display_df.columns
            }
            st.dataframe(display_df.style.format(fmt, na_rep="—"), width="stretch", hide_index=True)
            with st.expander("Metric definitions", expanded=False):
                st.markdown(
                    """
- **Precision:** Share of Late flags that actually arrived late.
- **Recall:** Share of actual late orders caught by the model.
- **F1-score:** Harmonic mean balancing precision and recall.
- **ROC-AUC:** Ranking separation across thresholds (`0.5` = random).
                    """
                )

        ui_theme.render(ui_theme.section_title("Confusion matrices (threshold 0.50)"))
        cm_l, cm_r = st.columns(2, gap="large")
        with cm_l:
            st.markdown("**Logistic Regression**")
            st.plotly_chart(confusion_matrix_heatmap(lr_cm), width="stretch", config={"displayModeBar": False})
        with cm_r:
            st.markdown("**XGBoost**")
            st.plotly_chart(confusion_matrix_heatmap(xgb_cm), width="stretch", config={"displayModeBar": False})

        if showing_full and full_metrics and "random_split_comparison" in full_metrics:
            r_xgb = full_metrics["random_split_comparison"]["XGBoost"]
            ui_theme.render(
                ui_theme.section_title(
                    "Temporal vs random split stability check",
                    "Confirms performance does not degrade sharply on future orders.",
                )
            )
            ui_theme.render(
                ui_theme.kpi_strip(
                    [
                        ("Temporal F1 (Headline)", f"{xgb_f1:.4f}", "Train past → test future", "neutral"),
                        ("Random F1 (Stability)", f"{r_xgb['f1']:.4f}", f"{r_xgb['f1'] - xgb_f1:+.4f} vs temporal", "neutral"),
                        ("Random Precision", f"{r_xgb['precision']:.4f}", "Stratified split", "neutral"),
                        ("Random ROC-AUC", f"{r_xgb['auc_roc']:.4f}", "Stratified split", "neutral"),
                    ]
                )
            )

    with tab_thresh:
        if eval_summary and "threshold_analysis_val" in eval_summary:
            th_analysis = _threshold_obj_from_dict(eval_summary["threshold_analysis_val"])
            ui_theme.render(
                ui_theme.source_note(
                    f"Validation split only ({eval_summary['n_val']} sample orders, "
                    f"{eval_summary['val_date_range'][0]} to {eval_summary['val_date_range'][1]}). "
                    f"Recommended threshold: {th_analysis.recommended_threshold:.2f} "
                    f"({th_analysis.selection_criterion}). Held-out test data is never used for threshold tuning."
                )
            )
            st.plotly_chart(
                threshold_tradeoff_chart(th_analysis, selected_threshold),
                width="stretch",
                config={"displayModeBar": False},
            )
            closest = min(th_analysis.points, key=lambda p: abs(p.threshold - selected_threshold))
            ui_theme.render(
                ui_theme.kpi_strip(
                    [
                        ("Nearest threshold", f"{closest.threshold:.2f}", "Validation point", "neutral"),
                        ("Val precision", f"{closest.precision:.3f}", "Flag accuracy", "neutral"),
                        ("Val recall", f"{closest.recall:.3f}", "Late catch rate", "neutral"),
                        ("Val F1", f"{closest.f1:.3f}", "Balance metric", "neutral"),
                        ("Flag rate", f"{closest.flag_rate:.1%}", f"TP={closest.tp}, FP={closest.fp}", "neutral"),
                    ]
                )
            )
            th_df = pd.DataFrame(
                [
                    {"Threshold": p.threshold, "Precision": p.precision, "Recall": p.recall, "F1": p.f1, "Flag Rate": p.flag_rate, "TP": p.tp, "FP": p.fp, "FN": p.fn, "TN": p.tn}
                    for p in th_analysis.points
                ]
            )
            with st.expander("Full validation threshold table", expanded=False):
                st.dataframe(
                    th_df.style.format({"Threshold": "{:.2f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "F1": "{:.4f}", "Flag Rate": "{:.1%}"}),
                    width="stretch",
                    hide_index=True,
                )
            if showing_full:
                ui_theme.render(
                    ui_theme.section_title(
                        "Full-dataset reference operating points (frozen report)",
                        "From reports/model_comparison.json (temporal test: 13,151 unique orders).",
                    )
                )
                st.markdown(
                    """
| Threshold | Precision | Recall | F1 | Flag Rate | Note |
|-----------|-----------|--------|----|-----------|------|
| `0.50` | 0.7743 | 0.5825 | 0.6648 | 41.3% | Default sklearn cutoff |
| `0.35` | 0.6145 | 0.8013 | 0.6956 | 71.7% | Default app operating setting |
| `0.05` | 0.5496 | 1.0000 | 0.7094 | 100.0% | Toy cost minimum under FN = 3×FP (flags all) |
                    """
                )
        else:
            st.info("Run `python scripts/train.py --sample --save-artifacts` to generate validation threshold analysis.")

    with tab_curves:
        if eval_summary and "curves_test" in eval_summary:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                ui_theme.render(ui_theme.section_title("ROC curves (sample test, 199 orders)"))
                st.plotly_chart(roc_curve_chart(eval_summary["curves_test"]), width="stretch", config={"displayModeBar": False})
            with c2:
                ui_theme.render(ui_theme.section_title("Precision-Recall curves (sample test, 199 orders)"))
                st.plotly_chart(
                    pr_curve_chart(eval_summary["curves_test"], baseline_rate=eval_summary.get("base_late_rate_test", 0.55)),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            ui_theme.render(
                ui_theme.section_title(
                    "Probability calibration reliability (sample test)",
                    "Closer to the dashed diagonal indicates better probability alignment.",
                )
            )
            st.plotly_chart(calibration_reliability_chart(eval_summary["calibration_test"]), width="stretch", config={"displayModeBar": False})
            st.caption(
                "Raw full-dataset XGBoost probabilities had Brier score 0.2028 (moderately uncalibrated). "
                "An optional isotonic/Platt adapter lives in adapters/ml/calibration.py."
            )
        else:
            st.info("ROC/PR curve artifacts are generated by `python scripts/train.py --sample --save-artifacts`.")

    with tab_err:
        if eval_summary and "error_analysis_test" in eval_summary:
            err_key = "at_0_35" if selected_threshold <= 0.42 else "at_0_5"
            err_label = "0.35" if err_key == "at_0_35" else "0.50"
            err = _error_obj_from_dict(eval_summary["error_analysis_test"][err_key])

            ui_theme.render(
                ui_theme.kpi_strip(
                    [
                        ("True positives", f"{err.true_positives:,}", "Late caught", "good"),
                        ("True negatives", f"{err.true_negatives:,}", "On-time cleared", "good"),
                        ("False positives", f"{err.false_positives:,}", f"FPR {err.fp_rate:.1%}", "caution"),
                        ("False negatives", f"{err.false_negatives:,}", f"FNR {err.fn_rate:.1%}", "problem"),
                    ]
                )
            )
            e_col, b_col = st.columns([1.15, 1.0], gap="large")
            with e_col:
                ui_theme.render(ui_theme.section_title(f"Errors by shipping mode (threshold {err_label})"))
                st.plotly_chart(error_breakdown_bar(err), width="stretch", config={"displayModeBar": False})
            with b_col:
                ui_theme.render(ui_theme.section_title("Shipping-mode lookup vs ML (sample test, 0.50)"))
                bm = eval_summary["shipping_mode_baseline_test_05"]
                xm = eval_summary["models"]["XGBoost"]["test_at_0_5"]
                lm = eval_summary["models"]["LogisticRegression"]["test_at_0_5"]
                comp_df = pd.DataFrame(
                    [
                        {"Approach": "Shipping-mode lookup", "F1": bm["f1"], "Precision": bm["precision"], "Recall": bm["recall"], "ROC-AUC": bm["auc_roc"], "Δ F1": 0.0},
                        {"Approach": "Logistic Regression", "F1": lm["f1"], "Precision": lm["precision"], "Recall": lm["recall"], "ROC-AUC": lm["auc_roc"], "Δ F1": round(lm["f1"] - bm["f1"], 4)},
                        {"Approach": "XGBoost", "F1": xm["f1"], "Precision": xm["precision"], "Recall": xm["recall"], "ROC-AUC": xm["auc_roc"], "Δ F1": round(xm["f1"] - bm["f1"], 4)},
                    ]
                )
                st.dataframe(
                    comp_df.style.format({"F1": "{:.4f}", "Precision": "{:.4f}", "Recall": "{:.4f}", "ROC-AUC": "{:.4f}", "Δ F1": "{:+.4f}"}),
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "First Class (~95% late) and Second Class (~77% late) are near-deterministic; "
                    "ML contributes most on the ambiguous Standard Class tier (~38% late)."
                )
        else:
            st.info("Error analysis artifacts are generated by `python scripts/train.py --sample --save-artifacts`.")
