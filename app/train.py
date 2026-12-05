from pathlib import Path
import json
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_score, recall_score, f1_score
)
from app.model_utils import ROOT, FEATURES, NUMERIC, CATEGORICAL

DATA_PATH = ROOT / "data" / "transactions.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset missing. First run: python generate_data.py")
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df["is_fraud"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)
    ])
    pipeline = Pipeline([
        ("preprocess", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=180,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)
    report = classification_report(y_test, predictions, zero_division=0)
    metrics = {
        "dataset_rows": int(len(df)),
        "synthetic_fraud_rate": round(float(y.mean()), 4),
        "test_rows": int(len(y_test)),
        "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "note": "Metrics are from synthetic demonstration data only."
    }

    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_DIR / "fraud_model.joblib")
    (MODEL_DIR / "feature_columns.json").write_text(json.dumps(FEATURES, indent=2))
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORT_DIR / "classification_report.txt").write_text(report)
    print("Model training complete.")
    print(report)
    print("Metrics saved to reports/metrics.json")

if __name__ == "__main__":
    main()
