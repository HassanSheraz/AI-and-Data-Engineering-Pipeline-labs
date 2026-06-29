# Fraud Detection and Explainability Dashboard

This project completes the Emonics AI Lab fraud detection assignment. It builds an XGBoost fraud-screening model, evaluates it with an imbalance-aware threshold, generates SHAP explanations, and serves the results through a Streamlit dashboard for both technical and non-technical users.

## Deliverables included

- XGBoost model artifact: `models/baseline_xgb.json`
- Streamlit dashboard: `app/main.py`
- Training/evaluation script: `notebooks/main.py`
- Reusable helpers: `src/features.py`
- Evaluation metadata: `artifacts/model_metadata.json`
- Evaluation plots: `artifacts/precision_recall_curve.png`, `artifacts/roc_curve.png`
- SHAP plots: `artifacts/shap_beeswarm.png`, `artifacts/shap_waterfall_positive.png`, `artifacts/shap_waterfall_negative.png`, `artifacts/shap_waterfall_ambiguous.png`
- Split indices: `data/processed/*_indices.csv`
- Written report: `REPORT.md`

## Dataset

The project uses the Kaggle dataset `antonsruberts/fraud-detection-preprocesed`. The raw CSV is expected at:

```text
data/raw/creditcard_2023.csv
```

The dataset has 568,630 rows and 31 columns. The target column is `Class`, where `1` represents fraud and `0` represents non-fraud. In this Kaggle version, the classes are balanced: 284,315 fraud and 284,315 non-fraud records. The `id` column is removed before modeling because it is an identifier and not behavioral information.

## Setup

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

## Re-run training and artifacts

```bash
python notebooks/main.py
```

This script loads the raw data, creates stratified train/validation/test splits, trains the XGBoost model, selects a validation threshold, saves the model, stores split indices, creates ROC/precision-recall plots, and generates SHAP explanation images.

## Run the dashboard

```bash
streamlit run app/main.py
```

Dashboard pages:

1. **Overview**: shows total transactions, flagged count, flag rate, risk-score distribution, and model notes.
2. **Transaction Inspector**: lets a reviewer enter a transaction id, see the model's fraud probability, and read a plain-English SHAP explanation.
3. **Model Health**: shows validation/test metrics, ROC/precision-recall curves, and the global SHAP summary plot.

## Model decision rule

The final dashboard uses a threshold of `0.9976`, selected as the highest validation threshold that keeps recall at or above 95%. This makes the business rule explicit: the model should catch most fraudulent transactions while keeping false alerts low.

## Important limitation

This assignment dataset is already preprocessed and balanced, which is useful for a lab but not fully realistic. In production, fraud is usually much rarer, data changes over time, and a model like this would need monitoring for drift, fairness, false positives, and new fraud patterns.
