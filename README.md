# DeliveryIQ

**Intelligent E-Commerce Delivery Risk Analytics**

DeliveryIQ is a machine learning-based delivery risk analytics platform that estimates the likelihood of late delivery before shipment. It combines historical delivery analytics, predictive modelling, SHAP explainability, batch CSV scoring, and customer segmentation in an 8-page Streamlit web application.

## Repository & Deployment

- **Repository:** https://github.com/vangalasowjanya006-bit/DeliveryIQ
- **Deployment:** Pending (Render-ready via the included `Dockerfile`)

## Overview

Operations teams handling large daily order volumes cannot manually review every pending shipment before dispatch. DeliveryIQ uses only pre-shipment order features to score late-delivery risk, compare model predictions against a simple shipping-mode baseline, and explain the factors behind each score.

## Key Features

- **Project Guide:** Problem statement, 8-step workflow, dataset summary, glossary, and limitations.
- **Overview Dashboard:** Historical delivery KPIs, shipping-mode comparisons, outcome split, market-by-mode heatmap, monthly trends, treemap, and outcome flow Sankey.
- **Risk Predictor:** Two-column single-order scoring workbench with probability gauge, risk band, mode baseline delta, and local SHAP explanation.
- **Batch Risk Analysis:** CSV upload (simplified template or raw DataCo schema), automatic leakage stripping, batch scoring, filtering, sorting, and CSV export.
- **Model Performance:** Comparison of shipping-mode baseline, Logistic Regression, and XGBoost with validation-only threshold tuning, ROC/PR curves, calibration plot, and error analysis.
- **Explainability:** Global SHAP importance, sample beeswarm summary, single-order additive waterfall, and feature-impact scatter plots.
- **Data Explorer:** Delivery breakdowns, missing-value and correlation audit, raw sample preview, and unsupervised K-Means customer segmentation (kept separate from classification).
- **About & Model Info:** Architecture, data sources, hyperparameters, attribution, and limitations.

## Dataset

DeliveryIQ uses the public **DataCo SMART Supply Chain for Big Data Analysis** dataset (Kaggle, 2015–2018). Line items sharing the same `Order Id` are aggregated into unique orders prior to splitting.

| Scope | Order-Line Rows | Unique Orders | Order-Level Late Rate | Role |
|---|---:|---:|---:|---|
| Full dataset (precomputed) | 180,519 | 65,752 | 54.82% (36,048 late) | Precomputed overview cube, headline metrics, and PCA clusters |
| Sample CSV (bundled) | 1,000 | 994 | 54.63% (543 late) | Local predictions, batch preview, SHAP beeswarm, and QA checks |

The ~95 MB raw CSV (`data/raw/DataCoSupplyChainDataset.csv`) is excluded from Git and the Docker image.

## Machine Learning Methodology & Results

Three approaches are evaluated on chronologically split orders using **12 pre-shipment features** (`37` encoded features after split-before-encode preprocessing). Post-shipment columns (`Days for shipping (real)`, `Delivery Status`, `shipping date (DateOrders)`) are stripped automatically to prevent leakage.

### Precomputed Full-Dataset Temporal Test Results

Source: [`data/metrics/full_run_metrics.json`](data/metrics/full_run_metrics.json) (52,601 train / 13,151 held-out future test orders, threshold `0.50`):

| Model | F1-Score | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6531 | 0.8515 | 0.5297 | 0.7241 |
| XGBoost | 0.6648 | 0.7743 | 0.5825 | 0.7233 |

Additional XGBoost operating points on the full temporal test set ([`reports/model_comparison.json`](reports/model_comparison.json)):

| Threshold | Precision | Recall | F1-Score | Flag Rate | Note |
|---|---:|---:|---:|---:|---|
| `0.50` | 0.7743 | 0.5825 | 0.6648 | 41.3% | Default sklearn cutoff |
| `0.35` | 0.6145 | 0.8013 | 0.6956 | 71.7% | Default app threshold |
| `0.05` | 0.5496 | 1.0000 | 0.7094 | 100.0% | Illustrative FN = 3xFP minimum (flags all) |

Shipping mode drives **72.7%** of mean |SHAP| across all 37 encoded features (First Class 95.3% late, Second Class 76.7%, Same Day 46.2%, Standard Class 38.1%). XGBoost outperforms Logistic Regression by `+0.0117` F1 on the full temporal test split. See [`docs/LIMITATIONS_AND_DECISIONS.md`](docs/LIMITATIONS_AND_DECISIONS.md) for the rule-vs-model analysis.

### Locally Reproduced Sample Temporal 3-Way Results

Source: [`artifacts/evaluation_summary.json`](artifacts/evaluation_summary.json) (646 train / 149 validation / 199 test unique orders, threshold `0.50`):

| Model | F1-Score | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Shipping-Mode Baseline | 0.6057 | 0.7571 | 0.5048 | 0.7111 |
| Logistic Regression | 0.6569 | 0.6768 | 0.6381 | 0.6999 |
| XGBoost | 0.6337 | 0.6598 | 0.6095 | 0.6792 |

## Technology Stack

| Layer | Tools |
|---|---|
| Core | Python 3.12, Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, Joblib |
| Explainability & Clustering | SHAP, K-Means, PCA |
| Tracking | MLflow (local SQLite) |
| Web Interface | Streamlit, Plotly |
| Testing & Tooling | Pytest, Hypothesis, Streamlit AppTest, Mypy (`--strict`), Black, Isort, Ruff |
| Deployment | Docker, Docker Compose |

## Architecture & Project Structure

DeliveryIQ follows **Hexagonal Architecture (Ports & Adapters)** so domain logic remains independent of ML libraries and the UI framework (see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)).

```text
DeliveryIQ/
├── app/
│   ├── assets/              # Geometric SVG logo mark
│   ├── components/          # Design system (ui_theme.py) & cohort views
│   ├── pages/               # 8 dedicated page modules
│   └── streamlit_app.py     # Top-nav shell & global controls bar
├── application/             # Orchestration use cases
├── domain/                  # Pure Python entities, ports & services
├── adapters/
│   ├── data/                # CSV repository & leakage protection
│   ├── ml/                  # Models, encoder, SHAP, K-Means, MLflow, model store
│   └── visualization/       # Plotly chart builders & labels
├── artifacts/               # Persisted sample model bundles & evaluation summary
├── data/
│   ├── dashboard/           # Aggregated order_cube.csv (65,752 orders)
│   ├── metrics/             # Precomputed full-dataset stats, metrics & PCA coordinates
│   └── sample/              # Bundled 1,000-row sample CSV
├── docs/
│   ├── ARCHITECTURE.md
│   ├── BUSINESS_IMPACT.md
│   ├── FUTURE_ENHANCEMENTS.md
│   ├── LIMITATIONS_AND_DECISIONS.md
│   └── screenshots/         # 8 live application screenshots
├── notebooks/               # Analysis notebooks
├── reports/                 # Frozen model comparison report
├── scripts/                 # Training, sample generation & cube export scripts
├── tests/                   # Pytest, Hypothesis & AppTest suite
├── .github/                 # CI, lint & security workflows
├── .streamlit/              # Theme & client configuration
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

Persisted model bundles in `artifacts/` intentionally retain legacy-compatible `routecast_{xgb,logreg}_{model,encoder,metadata}` filename prefixes to avoid breaking existing serialized artifacts and loaders.

## Application Screenshots

| Project Guide | Overview Dashboard |
|---|---|
| ![Project Guide](docs/screenshots/01_project_guide.png) | ![Overview Dashboard](docs/screenshots/02_overview_dashboard.png) |

| Risk Predictor | Batch Risk Analysis |
|---|---|
| ![Risk Predictor](docs/screenshots/03_risk_predictor.png) | ![Batch Risk Analysis](docs/screenshots/04_batch_risk_analysis.png) |

| Model Performance | Explainability |
|---|---|
| ![Model Performance](docs/screenshots/05_model_performance.png) | ![Explainability](docs/screenshots/06_explainability.png) |

| Data Explorer | About & Model Info |
|---|---|
| ![Data Explorer](docs/screenshots/07_data_explorer.png) | ![About & Model Info](docs/screenshots/08_about_model_info.png) |

## Installation & Execution

Requires Python 3.12 or higher.

```powershell
git clone https://github.com/vangalasowjanya006-bit/DeliveryIQ.git
cd DeliveryIQ
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501`.

### Docker

```powershell
docker compose up --build
```

Open `http://localhost:8502`. The `Dockerfile` binds to `0.0.0.0`, honors the `PORT` environment variable (`${PORT:-8501}`), runs as a non-root user, and exposes Streamlit's health check at `/_stcore/health`.

## Testing & Verification

```powershell
.venv\Scripts\python.exe -m pytest tests/ --tb=short -q
.venv\Scripts\python.exe -m compileall -q app application adapters domain scripts tests
.venv\Scripts\python.exe -m mypy domain/ adapters/ application/ --strict
```

Verified checks include 273 passing pytest tests across all 8 pages, strict mypy passing with zero issues across 25 source files, clean `compileall`, and Docker `/_stcore/health` verified on both default port `8501` and dynamic `PORT=9090`.

## Limitations

- Based on a historical dataset (2015–2018), not live operational feeds.
- No live GPS tracking or vehicle telemetry.
- No real-time courier API integration.
- No guaranteed delivery ETA; outputs are probability estimates for triage.
- Live model probabilities are currently uncalibrated (full-dataset XGBoost Brier score: `0.2028`).
- K-Means customer segmentation is unsupervised and separate from late-delivery classification.
- Business-impact estimates in [`docs/BUSINESS_IMPACT.md`](docs/BUSINESS_IMPACT.md) are illustrative scenario calculations with stated assumptions.

## License & Attribution

Distributed under the **MIT License** — see [`LICENSE`](LICENSE).

- **Original Upstream Copyright:** `Copyright (c) 2026 Tirth Joshi` (preserved verbatim in `LICENSE`).
- **Dataset Attribution:** DataCo SMART Supply Chain for Big Data Analysis (Kaggle).
- **About DeliveryIQ:** DeliveryIQ is an independently branded and redesigned derivative of the upstream project, reorganized under `app/pages/`, `app/components/`, and `app/assets/` with a white editorial top-navigation interface, updated container configuration, and fresh documentation and screenshots.
