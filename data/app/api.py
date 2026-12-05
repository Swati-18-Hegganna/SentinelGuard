from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.model_utils import load_artifacts, prepare_one, risk_reasons, get_threshold

app = FastAPI(
    title="SentinelGuard Fraud Risk API",
    description="Educational synthetic-data fraud scoring prototype. Not for real financial decisions.",
    version="1.0.0"
)

class Transaction(BaseModel):
    amount: float = Field(gt=0, le=1000000)
    hour: int = Field(ge=0, le=23)
    merchant_category: str
    country: str
    device_risk_score: float = Field(ge=0, le=1)
    ip_risk_score: float = Field(ge=0, le=1)
    transaction_velocity: int = Field(ge=0, le=100)
    account_age_days: int = Field(ge=0, le=50000)
    is_international: int = Field(ge=0, le=1)

@app.get("/")
def home():
    return {"message": "SentinelGuard API is running", "docs": "/docs"}

@app.get("/health")
def health():
    try:
        load_artifacts()
        return {"status": "ok", "model_loaded": True}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

@app.post("/predict")
def predict(transaction: Transaction):
    try:
        model = load_artifacts()
        payload = transaction.model_dump()
        frame = prepare_one(payload)
        probability = float(model.predict_proba(frame)[0][1])
        threshold = get_threshold()
        flagged = int(probability >= threshold)
        if probability < 0.30:
            level = "Low"
        elif probability < 0.65:
            level = "Medium"
        else:
            level = "High"
        return {
            "prediction": flagged,
            "fraud_probability": round(probability, 4),
            "risk_level": level,
            "threshold": threshold,
            "reasons": risk_reasons(payload),
            "disclaimer": "Synthetic educational model; not a real banking decision."
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}")
