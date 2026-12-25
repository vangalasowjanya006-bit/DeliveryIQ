# DeliveryIQ

**Intelligent E-Commerce Delivery Risk Analytics**

DeliveryIQ is a machine learning-based delivery risk analytics platform that estimates the likelihood of late delivery before shipment. It combines historical delivery analytics, predictive modelling, SHAP explainability, batch CSV scoring, and customer segmentation in a Streamlit application.

## Overview

Late deliveries affect customer satisfaction and increase operational costs. DeliveryIQ helps operations teams identify potentially delayed orders before shipment using pre-shipment information.

The platform compares machine learning models against a shipping-mode historical baseline and provides explanations for individual predictions.

## Key Features

| Feature | Description |
|---|---|
| Overview Dashboard | Historical delivery KPIs, shipping-mode analysis, trends, and outcome distribution. |
| Risk Predictor | Individual order risk prediction with probability scores and SHAP explanations. |
| Batch Risk Analysis | CSV upload, batch prediction, filtering, and downloadable results. |
| Model Performance | Comparison of Logistic Regression, XGBoost, and a historical baseline. |
| Explainability | Global and individual prediction explanations using SHAP. |
| Data Explorer | Dataset exploration, data quality analysis, and customer segmentation using K-Means. |
| Project Guide | Problem statement, workflow, dataset information, and limitations. |
| About & Model Info | Architecture, model details, technologies, and attribution. |

## Dataset

**DataCo SMART Supply Chain for Big Data Analysis** — Kaggle, 2015–2018.

| Dataset | Records | Unique Orders | Late Delivery Rate |
|---|---:|---:|---:|
| Full dataset | 180,519 | 65,752 | 54.82% |
| Bundled sample | 1,000 | 994 | 54.63% |

The original raw dataset (~95 MB) is not included in the repository. The bundled sample is used for local training, prediction, and testing.

## Machine Learning

Three approaches are compared using 12 pre-shipment features transformed into 37 encoded features. Post-shipment columns are excluded to prevent data leakage.

- Shipping-mode historical baseline
- Logistic Regression
- XGBoost

### Full-Dataset Evaluation

*Precomputed temporal test results (52,601 train / 13,151 test orders, threshold `0.50`).*

| Model | F1-Score | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6531 | 0.8515 | 0.5297 | 0.7241 |
| XGBoost | 0.6648 | 0.7743 | 0.5825 | 0.7233 |

### Sample Evaluation

*Locally reproduced temporal test results (646 train / 149 validation / 199 test orders, threshold `0.50`).*

| Model | F1-Score | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|
| Shipping-Mode Baseline | 0.6057 | 0.7571 | 0.5048 | 0.7111 |
| Logistic Regression | 0.6569 | 0.6768 | 0.6381 | 0.6999 |
| XGBoost | 0.6337 | 0.6598 | 0.6095 | 0.6792 |

These are two different evaluation scopes and are kept separate throughout the application.

## Dashboard Preview

| Overview Dashboard | Risk Predictor |
|---|---|
| ![Overview Dashboard](docs/screenshots/02_overview_dashboard.png) | ![Risk Predictor](docs/screenshots/03_risk_predictor.png) |

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.12 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Clustering | K-Means, PCA |
| Dashboard | Streamlit, Plotly |
| Experiment Tracking | MLflow |
| Testing | Pytest, Hypothesis, Mypy |
| Deployment | Docker, Docker Compose |

## Project Structure

```text
DeliveryIQ/
├── app/                # Streamlit entry point, assets, shared UI components, and 8 pages
├── application/        # Application orchestration and scoring workflows
├── domain/             # Pure Python entities, ports, and feature/risk rules
├── adapters/           # Data loading, ML models, SHAP, K-Means, and Plotly charts
├── artifacts/          # Persisted sample model bundles and evaluation summary
├── data/               # Precomputed dashboard data, metrics JSON, and bundled sample
├── docs/               # Project documentation and application screenshots
├── notebooks/          # Exploratory analysis and evaluation notebooks
├── reports/            # Frozen model comparison report
├── scripts/            # Training, sample generation, and data export scripts
├── tests/              # Automated unit, integration, property, and AppTest suite
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation & Execution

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

Open `http://localhost:8502`. The container binds to `0.0.0.0`, honors the `PORT` environment variable (`${PORT:-8501}`), and exposes Streamlit's health endpoint at `/_stcore/health`.

## Testing

```powershell
pytest tests/ --tb=short -q
```

Verified result: **273 tests passed**.

## Limitations

- Uses historical supply-chain data from 2015–2018.
- Does not provide live GPS tracking or courier API integration.
- Does not provide guaranteed delivery dates or exact ETAs.
- Prediction probabilities are currently uncalibrated.
- K-Means customer segmentation is separate from late-delivery classification.

## License

This project retains its original MIT License and upstream copyright attribution (`Copyright (c) 2026 Tirth Joshi`). DeliveryIQ is an independently branded and redesigned derivative of that project.

Dataset attribution: DataCo SMART Supply Chain for Big Data Analysis, available through Kaggle.

See `LICENSE` for the complete license terms.
