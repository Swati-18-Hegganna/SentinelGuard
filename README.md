# SentinelGuard — Banking Fraud Intelligence & Explainable Risk Scoring

A beginner-friendly educational MVP for identifying potentially suspicious payment transactions using machine learning.

## What this project does
- Generates a reproducible **synthetic** transaction dataset.
- Trains a Random Forest classifier with class balancing.
- Evaluates the model using precision, recall, F1-score, confusion matrix and ROC-AUC.
- Exposes predictions through a FastAPI REST API.
- Provides an interactive Streamlit analyst dashboard.
- Shows global feature importance and simple per-transaction risk reasons.
- Optionally uses SHAP if installed.

> **Important:** This is an educational demonstration. The included data is synthetic and does not represent real customers or bank transactions. It is not validated for real financial decisions, compliance, or production deployment. Never upload private customer data or secrets to GitHub.

## Project structure
```text
SentinelGuard/
├── app/
│   ├── __init__.py
│   ├── api.py
│   ├── dashboard.py
│   ├── model_utils.py
│   └── train.py
├── data/
│   └── transactions.csv       # created by generate_data.py
├── models/                    # trained model is created here
├── reports/                   # evaluation report and metrics
├── generate_data.py
├── requirements.txt
├── requirements-shap.txt
├── .gitignore
└── README.md
```

## Requirements
- Python 3.10 or newer
- VS Code (recommended)
- Internet connection for installing packages

## Run on Windows (PowerShell) or VS Code terminal

### 1. Open the project folder
Open the `SentinelGuard` folder in VS Code.

### 2. Create and activate a virtual environment
Windows PowerShell:
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Ubuntu / WSL:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Generate sample data and train the model
```bash
python generate_data.py
python -m app.train
```

Training saves:
- `models/fraud_model.joblib`
- `models/feature_columns.json`
- `reports/metrics.json`
- `reports/classification_report.txt`

### 5. Start the API
Open **Terminal 1**:
```bash
uvicorn app.api:app --reload
```
Open http://127.0.0.1:8000/docs to try the API.

### 6. Start the dashboard
Open **Terminal 2** (activate the same virtual environment first):
```bash
streamlit run app/dashboard.py
```
The dashboard opens in your browser. Keep the API terminal running.

## API example
Send a POST request to `http://127.0.0.1:8000/predict`:

```json
{
  "amount": 850.0,
  "hour": 2,
  "merchant_category": "electronics",
  "country": "foreign",
  "device_risk_score": 0.92,
  "ip_risk_score": 0.88,
  "transaction_velocity": 8,
  "account_age_days": 12,
  "is_international": 1
}
```

Example response fields:
- `fraud_probability`: estimated model probability (0 to 1)
- `risk_level`: Low, Medium or High
- `prediction`: 0 = not flagged, 1 = flagged
- `reasons`: readable risk signals based on the supplied input

## Model and limitations
The model is a Random Forest classifier trained on generated example patterns. Metrics are only a demonstration of the synthetic dataset and must not be interpreted as real-world fraud detection performance. Real banking systems require representative, lawfully obtained data, careful time-based validation, threshold calibration, human review, privacy/security controls and ongoing monitoring.

The default threshold is configurable with `FRAUD_THRESHOLD` (default `0.50`). Changing it changes the balance between missed fraud and false alerts.

### Optional SHAP explainability
Install the optional package:
```bash
pip install -r requirements-shap.txt
```
The dashboard attempts to display SHAP global feature importance when the package is available. If SHAP is unavailable or incompatible, the dashboard still works using Random Forest feature importance.

## GitHub upload
1. Create a new public or private repository named `SentinelGuard`.
2. In VS Code, open the `SentinelGuard` folder.
3. Do not upload `.venv/`, cache files, or secrets.
4. Use the Source Control panel to initialize a repository, stage files, commit with message `Initial SentinelGuard project`, then publish to GitHub.
5. Check that `README.md`, source code and requirements appear on GitHub.

## Suggested viva explanation
**Problem:** Rule-only checks can miss patterns and create unnecessary alerts.  
**Solution:** This prototype learns patterns from labeled example transactions and returns a fraud-risk score.  
**AI/ML:** Random Forest classification.  
**Backend:** FastAPI provides a `/predict` endpoint.  
**Frontend:** Streamlit provides an analyst dashboard.  
**Explainability:** Feature importance and readable risk signals help users understand the prediction.  
**Evaluation:** Precision, recall, F1-score, confusion matrix and ROC-AUC.

## Next improvements
- Replace synthetic data with a permitted, documented public dataset.
- Use time-based train/test splitting to avoid temporal leakage.
- Add threshold tuning based on business costs.
- Add SHAP explanations with a compatible environment.
- Add authentication, audit logging, encrypted storage and monitoring before any real deployment.

## Live Demo
https://sentinelguard-wj2hh3suyazq9j7b8yatxk.streamlit.app/
