# DeliveryIQ

**Intelligent E-Commerce Delivery Risk Analytics**

DeliveryIQ is a machine learning web application that estimates whether an e-commerce order is likely to arrive late before shipment. It brings together historical delivery analysis, predictive modelling, prediction explanations, batch CSV scoring, and customer segmentation in a single Streamlit interface.

## About the Project

Late deliveries hurt customer satisfaction and add operational workload. DeliveryIQ helps teams spot orders that may be delayed while they are still awaiting dispatch, using only information available before shipment.

The application allows users to review historical delivery patterns, score individual orders or uploaded CSV batches, compare model results against a simple baseline, and understand which order details influenced a prediction.

## Problem Statement

Operations teams handling large volumes of daily orders cannot manually review every pending shipment before carrier pickup. Without a way to prioritize risk, potential delays are often noticed only after a customer complains.

DeliveryIQ gives teams a structured way to flag higher-risk orders early and focus attention where it matters most.

## How DeliveryIQ Works

1. **Collect order data:** Historical order records are loaded from CSV files with known late or on-time outcomes.
2. **Prevent data leakage:** Columns generated after shipment (such as actual shipping days or delivery status) are removed automatically so models only learn from pre-shipment information.
3. **Prepare features:** Twelve pre-shipment order details are extracted and converted into 37 encoded features.
4. **Train and compare models:** Orders are split chronologically so models learn from earlier orders and are evaluated on later ones. Logistic Regression and XGBoost are compared against a historical shipping-mode baseline.
5. **Score and explain:** Each order receives a late-delivery probability and a Late / On-Time flag based on the chosen threshold. SHAP explains which features pushed the prediction higher or lower.

## Key Features

- **Project Guide:** Plain-language overview of the problem, workflow, dataset, and limitations.
- **Overview Dashboard:** Historical delivery rates, shipping-mode comparisons, monthly trends, and outcome distributions.
- **Risk Predictor:** Single-order scoring before shipment with a probability gauge, baseline comparison, and SHAP explanation.
- **Batch Risk Analysis:** Upload a CSV file to score multiple orders, filter and sort results, and download the output.
- **Model Performance:** Comparison of Logistic Regression, XGBoost, and the historical shipping-mode baseline, including threshold analysis, ROC/PR curves, and error breakdowns.
- **Explainability:** Global feature importance rankings and individual prediction breakdowns using SHAP.
- **Data Explorer:** Delivery pattern analysis, data quality checks, correlations, and K-Means customer segmentation (kept separate from late-delivery prediction).
- **About & Model Info:** Technical architecture, model details, dataset sources, and attribution.

## Dataset

DeliveryIQ uses the public **DataCo SMART Supply Chain for Big Data Analysis** dataset (Kaggle, 2015–2018). Multiple line items belonging to the same `Order Id` are grouped into unique orders before modelling.

| Scope | Records | Unique Orders | Late Delivery Rate |
| --- | ---: | ---: | ---: |
| Full dataset | 180,519 | 65,752 | 54.82% |
| Bundled sample | 1,000 | 994 | 54.63% |

The full raw CSV (~95 MB) is not included in this repository. The bundled sample is used for local predictions, batch scoring previews, and automated testing.

## Machine Learning Approach

DeliveryIQ compares three approaches on the same chronological evaluation setup:

- **Shipping-mode historical baseline:** A simple non-ML reference that assigns each shipping mode its historical late-delivery rate.
- **Logistic Regression:** An interpretable linear model used as the statistical baseline classifier.
- **XGBoost:** A tree-based model capable of learning interactions across shipping mode, schedule, region, and order value.

All models use 12 pre-shipment features (transformed into 37 encoded features after splitting to prevent preprocessing leakage). Post-shipment details such as actual shipping days, delivery status, and shipping date are excluded.

K-Means clustering is also available inside **Data Explorer** to group orders by shared characteristics. It runs without the late-delivery label and is completely separate from late-delivery classification.

## Model Evaluation

Full-dataset results and bundled sample results represent different data scopes and should not be combined or treated as equivalent.

### Full-Dataset Evaluation

Precomputed chronological test results (52,601 training orders / 13,151 test orders, decision threshold `0.50`):

| Model | F1-Score | Precision | Recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6531 | 0.8515 | 0.5297 | 0.7241 |
| XGBoost | 0.6648 | 0.7743 | 0.5825 | 0.7233 |

### Bundled Sample Evaluation

Locally reproduced chronological test results (646 training / 149 validation / 199 test orders, decision threshold `0.50`):

| Model | F1-Score | Precision | Recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Shipping-Mode Baseline | 0.6057 | 0.7571 | 0.5048 | 0.7111 |
| Logistic Regression | 0.6569 | 0.6768 | 0.6381 | 0.6999 |
| XGBoost | 0.6337 | 0.6598 | 0.6095 | 0.6792 |

## Dashboard Screenshots

### Overview Dashboard

![DeliveryIQ Overview Dashboard](docs/screenshots/02_overview_dashboard.png)

### Risk Predictor

![DeliveryIQ Risk Predictor](docs/screenshots/03_risk_predictor.png)

## Technology Stack

- **Language:** Python 3.12
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost, Joblib
- **Explainability:** SHAP
- **Customer Segmentation:** K-Means, PCA
- **Web Application & Charts:** Streamlit, Plotly
- **Experiment Tracking:** MLflow
- **Testing & Code Quality:** Pytest, Hypothesis, Mypy
- **Containerization:** Docker, Docker Compose

## Project Structure

```text
DeliveryIQ/
├── app/                # Streamlit entry point, brand logo, UI components, and 8 pages
├── application/        # Workflows for training, scoring, profiling, and overview filters
├── domain/             # Core business entities, interfaces, and feature/risk logic
├── adapters/           # CSV loading, ML models, SHAP, K-Means, and Plotly charts
├── artifacts/          # Saved sample model bundles and evaluation summary
├── data/               # Precomputed dashboard data, metrics JSON, and bundled sample
├── docs/               # Supporting documentation and application screenshots
├── notebooks/          # Exploratory analysis and model evaluation notebooks
├── reports/            # Frozen model comparison report
├── scripts/            # Training, sample generation, and data export scripts
├── tests/              # Automated unit, integration, property, and AppTest suite
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Installation and Setup

Requires Python 3.12 or higher.

```powershell
git clone https://github.com/vangalasowjanya006-bit/DeliveryIQ.git
cd DeliveryIQ

python -m venv .venv
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Running the Streamlit Application

```powershell
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

## Running with Docker

```powershell
docker compose up --build
```

Open `http://localhost:8502` in your browser. The container binds to `0.0.0.0`, supports the `PORT` environment variable (`${PORT:-8501}`), and exposes the health endpoint at `/_stcore/health`.

## Testing

```powershell
pytest tests/ --tb=short -q
```

Verified baseline result: **273 tests passed**.

## Limitations

- Uses historical supply-chain records from 2015–2018 rather than live shipment data.
- Does not provide live GPS tracking or real-time courier API integration.
- Does not provide guaranteed delivery dates or exact ETAs.
- Model probabilities are currently uncalibrated and should be treated as risk estimates.
- K-Means customer segmentation is a separate analysis and does not predict late delivery.

## License and Dataset Attribution

This project retains its original MIT License and upstream copyright notice (`Copyright (c) 2026 Tirth Joshi`). DeliveryIQ is an independently branded and redesigned derivative of that project.

Dataset attribution: **DataCo SMART Supply Chain for Big Data Analysis**, available through Kaggle.

See `LICENSE` for the complete license terms.
