# DeliveryIQ

**Intelligent E-Commerce Delivery Risk Analytics**

**Live Demo:** [https://deliveryiq-hslr.onrender.com](https://deliveryiq-hslr.onrender.com)

DeliveryIQ is a machine learning web application that estimates whether an e-commerce order is likely to arrive late before shipment. By combining historical delivery analytics, predictive modelling, SHAP explanations, batch CSV scoring, and customer segmentation in a single Streamlit interface, it helps operations teams prioritize potentially delayed orders before dispatch.

## How It Works

1. **Order data ingestion:** Loads historical e-commerce orders from CSV files with recorded late or on-time outcomes.
2. **Leakage prevention:** Strips post-shipment columns (`Days for shipping (real)`, `Delivery Status`, `shipping date (DateOrders)`) and groups line items sharing an `Order Id` into unique orders.
3. **Feature preparation:** Extracts 12 pre-shipment order features and transforms them into 37 encoded features after splitting to prevent preprocessing leakage.
4. **Model training and evaluation:** Splits orders chronologically (train on earlier orders, evaluate on later ones) and compares Logistic Regression and XGBoost against a shipping-mode historical baseline.
5. **Prediction and explanation:** Outputs a late-delivery probability and a Late / On-Time flag using the selected threshold, paired with SHAP attributions explaining which features pushed the score higher or lower.

## Key Features

- **Project Guide:** Plain-language overview of the problem, workflow, dataset, and limitations.
- **Overview Dashboard:** Historical delivery rates, shipping-mode comparisons, monthly trends, market-by-mode heatmap, and outcome flow.
- **Risk Predictor:** Single-order pre-shipment scoring with probability gauge, risk category, shipping-mode average comparison, and local SHAP explanation.
- **Batch Risk Analysis:** CSV upload supporting template and raw DataCo schemas, automatic validation, filtering, sorting, and downloadable predictions.
- **Model Performance:** Comparison of baseline, Logistic Regression, and XGBoost, plus validation-only threshold tuning, ROC/PR curves, calibration plot, and error analysis.
- **Explainability:** Global SHAP rankings, sample beeswarm plot, single-order additive waterfall, and feature-impact scatter views.
- **Data Explorer:** Delivery breakdowns, data quality checks, correlations, and unsupervised K-Means customer segmentation (kept separate from late-delivery classification).
- **About & Model Info:** Technical architecture, dataset details, and model parameters.

## Dataset and Evaluation

DeliveryIQ uses the **DataCo SMART Supply Chain for Big Data Analysis** dataset (Kaggle, 2015–2018):

- **Full dataset (precomputed):** 180,519 order-line records, 65,752 unique orders, 54.82% late delivery rate. The ~95 MB raw CSV is excluded from the repository.
- **Bundled sample (local):** 1,000 order-line records, 994 unique orders, 54.63% late delivery rate. Used for local predictions, batch previews, and automated tests.

Evaluation scopes are kept strictly separate. All metrics below use a chronological split and decision threshold `0.50`.

### Full-Dataset Results (Precomputed)

52,601 training orders / 13,151 held-out test orders:

| Model | F1-Score | Precision | Recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.6531 | 0.8515 | 0.5297 | 0.7241 |
| XGBoost | 0.6648 | 0.7743 | 0.5825 | 0.7233 |

### Bundled Sample Results (Locally Reproduced)

646 training / 149 validation / 199 test orders:

| Model | F1-Score | Precision | Recall | ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Shipping-Mode Baseline | 0.6057 | 0.7571 | 0.5048 | 0.7111 |
| Logistic Regression | 0.6569 | 0.6768 | 0.6381 | 0.6999 |
| XGBoost | 0.6337 | 0.6598 | 0.6095 | 0.6792 |

K-Means segmentation in **Data Explorer** runs without the late-delivery label and is completely separate from classification.

## Dashboard Screenshots

### Overview Dashboard

![DeliveryIQ Overview Dashboard](docs/screenshots/02_overview_dashboard.png)

### Risk Predictor

![DeliveryIQ Risk Predictor](docs/screenshots/03_risk_predictor.png)

## Technology Stack

- **Core:** Python 3.12, Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost, Joblib
- **Explainability & Clustering:** SHAP, K-Means, PCA
- **Web App & Visualization:** Streamlit, Plotly
- **Tracking & Testing:** MLflow, Pytest, Hypothesis, Mypy
- **Containers:** Docker, Docker Compose

## Project Structure

```text
DeliveryIQ/
├── app/                # Streamlit entry point, logo asset, UI components, and 8 pages
├── application/        # Training, scoring, profiling, and overview workflows
├── domain/             # Core entities, ports, and feature/risk logic
├── adapters/           # CSV loader, ML models, SHAP, K-Means, and Plotly charts
├── artifacts/          # Persisted sample model bundles and evaluation summary
├── data/               # Precomputed dashboard cube, metrics JSON, and bundled sample
├── docs/               # Supporting documentation and screenshots
├── notebooks/          # Exploratory analysis and evaluation notebooks
├── reports/            # Frozen model comparison report
├── scripts/            # Training, sample generation, and data export scripts
├── tests/              # Unit, integration, property, and AppTest suite
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Running Locally and with Docker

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

**Docker**

```powershell
docker compose up --build
```

Open `http://localhost:8502`. The container binds to `0.0.0.0`, honors `PORT` (`${PORT:-8501}`), and exposes `/_stcore/health`.

**Testing**

```powershell
pytest tests/ --tb=short -q
```

Verified baseline: **273 tests passed**.

## Limitations

- Uses historical data (2015–2018), not live shipment feeds.
- Does not provide live GPS tracking, courier API integration, or guaranteed ETAs.
- Prediction probabilities are currently uncalibrated risk estimates.
- K-Means segmentation is descriptive and separate from late-delivery prediction.
