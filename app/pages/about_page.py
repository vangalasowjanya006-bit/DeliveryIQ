"""About & Model Info page — 2-column technical reference and attribution."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.components import ui_theme


def render_about_page(
    pipeline: dict[str, Any],
    full_metrics: dict[str, Any] | None = None,
    full_stats: dict[str, Any] | None = None,
) -> None:
    """Render Page 8 — About & Model Info with editorial 2-column layout."""
    ui_theme.render(
        ui_theme.header(
            eyebrow="About & Model Info",
            headline="Technical architecture, data provenance & attribution",
            summary=(
                "Concise engineering reference covering how DeliveryIQ is structured, "
                "evaluated, persisted, and licensed. Detailed specs appear in expandable sections."
            ),
        )
    )

    ds = (full_stats or {}).get("dataset", {})
    eval_s = pipeline.get("eval_summary") or {}
    xgb_full = (full_metrics or {}).get("models", {}).get("XGBoost", {})
    lr_full = (full_metrics or {}).get("models", {}).get("LogisticRegression", {})

    main_col, rail_col = st.columns([1.45, 0.9], gap="large")

    with main_col:
        ui_theme.render(ui_theme.section_title("Architecture (Hexagonal / Ports & Adapters)"))
        st.markdown(
            """
DeliveryIQ isolates pure domain rules from ML frameworks and the web interface so
models, storage, and visualizations can evolve independently:

- **`domain/`** — Pure Python order entities, risk categories, ports, and feature extraction.
- **`adapters/`** — DataCo CSV ingestion (with automatic leakage stripping), feature encoding, Logistic Regression, XGBoost, SHAP, K-Means, calibration, MLflow tracking, model persistence, and Plotly charts.
- **`application/`** — Orchestration workflows for training, single prediction, batch scoring, overview cube slicing, and data profiling.
- **`app/`** — Entry point (`streamlit_app.py`), `pages/` (8 page modules), `components/` (design system & cohort views), and `assets/` (SVG logo mark).
            """
        )

        ui_theme.render(ui_theme.section_title("Dataset & data preparation"))
        st.markdown(
            f"""
| Path | Contents | Status |
|---|---|---|
| `data/dashboard/order_cube.csv` | {ds.get('total_orders', 65752):,} orders ({ds.get('total_rows', 180519):,} lines) | Loaded |
| `data/metrics/full_run_metrics.json` | Precomputed temporal metrics & top-10 SHAP importances | Loaded |
| `reports/model_comparison.json` | Frozen comparison report (`72.7%` shipping-mode SHAP share) | Loaded |
| `data/sample/sample.csv` | 1,000 PII-stripped lines ({len(pipeline.get('orders', [])):,} unique orders) | Loaded |
| `artifacts/` | Persisted sample model bundles & eval summary | {pipeline.get('artifact_status', 'Loaded')} |
| `data/raw/DataCoSupplyChainDataset.csv` | Full ~95 MB Kaggle CSV | Not bundled |

Line items sharing the same `Order Id` are merged into one order before splitting.
Post-shipment columns (`Days for shipping (real)`, `Delivery Status`,
`shipping date (DateOrders)`, and `Order Status`) are excluded to prevent leakage.
            """
        )

        ui_theme.render(ui_theme.section_title("Evaluation approach"))
        st.markdown(
            f"""
- **Chronological split:** Orders sorted by date so models learn from older orders and evaluate on newer ones.
- **Validation-only threshold tuning:** Recommended cutoff chosen on validation data (`0.30` on sample); default operating threshold is `0.35`.
- **Headline precomputed full-dataset test results:** Logistic Regression F1 `{lr_full.get('f1', 0.6531):.4f}`, XGBoost F1 `{xgb_full.get('f1', 0.6648):.4f}`.
- **Calibration:** Raw full-dataset XGBoost Brier score is `0.2028` (moderately uncalibrated); live probabilities are labeled as uncalibrated estimates.
            """
        )

    with rail_col:
        ui_theme.render(ui_theme.section_title("Technology stack"))
        st.markdown(
            """
| Layer | Tools |
|---|---|
| Core | Python 3.12, pandas, NumPy |
| ML | scikit-learn, XGBoost, Joblib |
| Explainability | SHAP, K-Means, PCA |
| Tracking | MLflow (local SQLite) |
| Web UI | Streamlit, Plotly |
| QA & Deploy | pytest, Hypothesis, mypy, Docker |
            """
        )

        ui_theme.render(ui_theme.section_title("Limitations"))
        st.markdown(
            """
Pre-shipment decision support only — no live GPS, vehicle tracking, exact ETAs,
live courier API integration, or guaranteed delivery outcomes.
            """
        )

        ui_theme.render(ui_theme.section_title("Attribution & License"))
        st.markdown(
            """
- **Dataset:** DataCo SMART Supply Chain for Big Data Analysis (Kaggle, 2015–2018).
- **License:** MIT License ([`LICENSE`](https://opensource.org/licenses/MIT)). Original upstream copyright (`Copyright (c) 2026 Tirth Joshi`) is preserved verbatim.
            """
        )

    st.markdown("---")
    with st.expander("Advanced details: Raw feature names and encoding", expanded=False):
        st.markdown(
            """
- **Categorical (one-hot encoded):** `shipping_mode`, `order_region`
- **Numeric (standard-scaled on training data only):** `days_for_shipment_scheduled`, `order_month`, `order_day_of_week`, `benefit_per_order`, `sales_per_customer`, `order_profit_per_order`, `item_count`, `total_quantity`, `total_discount`, `avg_unit_price`
- **Excluded identifiers / high-cardinality / sparse columns:** `Order Country`, `Order City`, `Order Zipcode` (85.8% missing in sample)
- **Target column (kept separate):** `Late_delivery_risk`
- **Total encoded features (sample bundle):** `37`
            """
        )
    with st.expander("Advanced details: Model hyperparameters & persistence", expanded=False):
        st.markdown(
            f"""
- **Logistic Regression:** `solver="lbfgs"`, `max_iter=1000`, `random_state=42`
- **XGBoost Classifier:** `n_estimators=100`, `max_depth=6`, `learning_rate=0.1`, `scale_pos_weight=0.82`, `eval_metric="logloss"`, `random_state=42`
- **Sample 3-way temporal split:** `{eval_s.get('n_train', 646)}` train / `{eval_s.get('n_val', 149)}` val / `{eval_s.get('n_test', 199)}` test orders
- **Tracking:** Local MLflow SQLite (`sqlite:///mlflow.db`) — no external server required
- **Calibration adapter:** `adapters/ml/calibration.py` (`IsotonicRegression` or Platt scaling; unit-tested, not wired into live serving)
- **Artifact compatibility:** Bundles under `artifacts/` intentionally keep legacy-compatible prefixes `routecast_{{xgb,logreg}}_{{model,encoder}}.joblib` + `metadata.json` (`schema_version: "1.0"`).
            """
        )
