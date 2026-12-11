import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
from pathlib import Path
import json
import requests
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from app.model_utils import (
    ROOT, load_artifacts, FEATURES, NUMERIC, CATEGORICAL,
    prepare_one, risk_reasons, get_threshold
)

API_URL = "http://127.0.0.1:8000"
st.set_page_config(page_title="SentinelGuard", page_icon="🛡️", layout="wide")
st.title("🛡️ SentinelGuard")
st.subheader("Banking Fraud Intelligence & Explainable Risk Scoring")
st.warning("Educational prototype using synthetic data only. Do not use for real banking decisions.")

metrics_path = ROOT / "reports" / "metrics.json"
left, right = st.columns(2)
with left:
    st.markdown("### Transaction risk check")
    with st.form("transaction_form"):
        amount = st.number_input("Transaction amount", min_value=1.0, value=850.0, step=50.0)
        hour = st.slider("Transaction hour", 0, 23, 2)
        merchant = st.selectbox("Merchant category", ["groceries", "fuel", "travel", "electronics", "fashion", "utilities"])
        country = st.selectbox("Country type", ["domestic", "foreign"])
        device = st.slider("Device risk score", 0.0, 1.0, 0.75, 0.01)
        ip = st.slider("IP risk score", 0.0, 1.0, 0.72, 0.01)
        velocity = st.slider("Transaction velocity (demo count)", 0, 15, 5)
        account_age = st.number_input("Account age in days", min_value=0, max_value=50000, value=30)
        international = 1 if country == "foreign" else 0
        submitted = st.form_submit_button("Analyze transaction", type="primary")
    if submitted:
        payload = {
            "amount": amount, "hour": hour, "merchant_category": merchant,
            "country": country, "device_risk_score": device, "ip_risk_score": ip,
            "transaction_velocity": velocity, "account_age_days": account_age,
            "is_international": international
        }
        try:
            response = requests.post(f"{API_URL}/predict", json=payload, timeout=8)
            response.raise_for_status()
            result = response.json()
            st.metric("Estimated fraud probability", f"{result['fraud_probability']:.1%}")
            st.metric("Risk level", result["risk_level"])
            if result["prediction"] == 1:
                st.error("Flagged for review by the demo model")
            else:
                st.success("Not flagged at the current demo threshold")
            st.write("**Risk signals**")
            for reason in result["reasons"]:
                st.write(f"- {reason}")
            st.caption(result["disclaimer"])
        except requests.RequestException as exc:
            st.error(f"Could not reach the API. Start it in another terminal. Details: {exc}")

with right:
    st.markdown("### Model evaluation")
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        a, b = st.columns(2)
        a.metric("Precision", f"{metrics['precision']:.3f}")
        b.metric("Recall", f"{metrics['recall']:.3f}")
        a.metric("F1-score", f"{metrics['f1_score']:.3f}")
        b.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        st.caption(metrics["note"])
        st.write("Confusion matrix (actual rows × predicted columns)")
        st.dataframe(pd.DataFrame(metrics["confusion_matrix"],
                                  index=["Actual non-fraud", "Actual fraud"],
                                  columns=["Predicted non-fraud", "Predicted fraud"]))
    else:
        st.info("Train the model first: python generate_data.py && python -m app.train")

st.divider()
st.markdown("### Global feature importance")
try:
    model = load_artifacts()
    classifier = model.named_steps["classifier"]
    names = model.named_steps["preprocess"].get_feature_names_out()
    importance = pd.DataFrame({"feature": names, "importance": classifier.feature_importances_})
    importance = importance.sort_values("importance", ascending=False).head(12)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh(importance["feature"][::-1], importance["importance"][::-1])
    ax.set_xlabel("Random Forest feature importance")
    ax.set_ylabel("Input feature")
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Global feature importance is not a causal explanation for an individual transaction.")
except Exception as exc:
    st.info(f"Feature importance will appear after model training. {exc}")

with st.expander("Optional SHAP explanation"):
    st.write("Install `requirements-shap.txt` to add SHAP support. This MVP uses global Random Forest feature importance and readable input signals by default.")
