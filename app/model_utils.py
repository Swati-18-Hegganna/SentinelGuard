from pathlib import Path
import json
import os
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
FEATURE_PATH = ROOT / "models" / "feature_columns.json"

CATEGORICAL = ["merchant_category", "country"]
NUMERIC = [
    "amount", "hour", "device_risk_score", "ip_risk_score",
    "transaction_velocity", "account_age_days", "is_international"
]
FEATURES = NUMERIC + CATEGORICAL

def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run: python generate_data.py && python -m app.train"
        )
    model = joblib.load(MODEL_PATH)
    return model

def prepare_one(payload: dict) -> pd.DataFrame:
    row = {key: payload[key] for key in FEATURES}
    return pd.DataFrame([row], columns=FEATURES)

def risk_reasons(payload: dict):
    reasons = []
    if payload["device_risk_score"] >= 0.7:
        reasons.append("Device risk score is elevated")
    if payload["ip_risk_score"] >= 0.7:
        reasons.append("IP risk score is elevated")
    if payload["transaction_velocity"] >= 5:
        reasons.append("Several transactions were made in a short period (demo signal)")
    if payload["is_international"] == 1:
        reasons.append("Transaction is marked as international")
    if payload["amount"] >= 1200:
        reasons.append("Transaction amount is unusually high for this demo")
    if payload["hour"] <= 4:
        reasons.append("Transaction occurred during a late-night/early-morning hour")
    if payload["account_age_days"] <= 45:
        reasons.append("Account age is relatively low")
    if not reasons:
        reasons.append("No high-risk input signal crossed the simple explanation rules")
    return reasons

def get_threshold():
    try:
        value = float(os.getenv("FRAUD_THRESHOLD", "0.50"))
        return min(max(value, 0.05), 0.95)
    except ValueError:
        return 0.50
