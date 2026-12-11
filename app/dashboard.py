
import sys
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Import project utilities
from app.model_utils import (
    ROOT,
    load_artifacts,
    FEATURES,
    NUMERIC,
    CATEGORICAL,
    prepare_one,
    risk_reasons,
    get_threshold
)

# Page configuration
st.set_page_config(
    page_title="SentinelGuard",
    page_icon="🛡️",
    layout="wide"
)

# Header
st.title("🛡️ SentinelGuard")
st.subheader("Banking Fraud Intelligence & Explainable Risk Scoring")

st.warning(
    "Educational prototype using synthetic data only. "
    "Do not use for real banking decisions."
)

# Metrics file
metrics_path = ROOT / "reports" / "metrics.json"

# Dashboard layout
left, right = st.columns(2)

# ---------------------------------
# TRANSACTION RISK CHECK
# ---------------------------------

with left:
    st.markdown("### Transaction Risk Check")

    with st.form("transaction_form"):

        amount = st.number_input(
            "Transaction amount",
            min_value=1.0,
            value=850.0,
            step=50.0
        )

        hour = st.slider(
            "Transaction hour",
            0, 23, 2
        )

        merchant = st.selectbox(
            "Merchant category",
            [
                "groceries",
                "fuel",
                "travel",
                "electronics",
                "fashion",
                "utilities"
            ]
        )

        country = st.selectbox(
            "Country type",
            ["domestic", "foreign"]
        )

        device = st.slider(
            "Device risk score",
            0.0, 1.0, 0.75, 0.01
        )

        ip = st.slider(
            "IP risk score",
            0.0, 1.0, 0.72, 0.01
        )

        velocity = st.slider(
            "Transaction velocity (demo count)",
            0, 15, 5
        )

        account_age = st.number_input(
            "Account age in days",
            min_value=0,
            max_value=50000,
            value=30
        )

        international = 1 if country == "foreign" else 0

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary"
        )

    if submitted:

        payload = {
            "amount": amount,
            "hour": hour,
            "merchant_category": merchant,
            "country": country,
            "device_risk_score": device,
            "ip_risk_score": ip,
            "transaction_velocity": velocity,
            "account_age_days": account_age,
            "is_international": international
        }

        try:
            # Load trained model
            model = load_artifacts()

            # Prepare transaction data
            frame = prepare_one(payload)

            # Predict fraud probability
            probability = float(
                model.predict_proba(frame)[0][1]
            )

            # Apply configured threshold
            threshold = get_threshold()

            prediction = int(
                probability >= threshold
            )

            # Determine risk level
            if probability < 0.30:
                level = "Low"
            elif probability < 0.65:
                level = "Medium"
            else:
                level = "High"

            # Display results
            st.markdown("### Analysis Results")

            st.metric(
                "Estimated fraud probability",
                f"{probability:.1%}"
            )

            st.metric(
                "Risk level",
                level
            )

            if prediction == 1:
                st.error(
                    "Flagged for review by the demo model"
                )
            else:
                st.success(
                    "Not flagged at the current demo threshold"
                )

            # Explain risk signals
            st.markdown("### Risk Signals")

            reasons = risk_reasons(payload)

            for reason in reasons:
                st.write(f"• {reason}")

            st.caption(
                "Synthetic educational model; "
                "not a real banking decision."
            )

        except FileNotFoundError as exc:
            st.error(f"Model file missing: {exc}")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


# ---------------------------------
# MODEL EVALUATION
# ---------------------------------

with right:

    st.markdown("### Model Evaluation")

    if metrics_path.exists():

        metrics = json.loads(
            metrics_path.read_text()
        )

        a, b = st.columns(2)

        a.metric(
            "Precision",
            f"{metrics['precision']:.3f}"
        )

        b.metric(
            "Recall",
            f"{metrics['recall']:.3f}"
        )

        a.metric(
            "F1-score",
            f"{metrics['f1_score']:.3f}"
        )

        b.metric(
            "ROC-AUC",
            f"{metrics['roc_auc']:.3f}"
        )

        st.caption(metrics["note"])

        st.write(
            "Confusion matrix "
            "(actual rows × predicted columns)"
        )

        confusion = pd.DataFrame(
            metrics["confusion_matrix"],
            index=[
                "Actual non-fraud",
                "Actual fraud"
            ],
            columns=[
                "Predicted non-fraud",
                "Predicted fraud"
            ]
        )

        st.dataframe(confusion)

    else:

        st.info(
            "Train the model first: "
            "python generate_data.py && python -m app.train"
        )


# ---------------------------------
# GLOBAL FEATURE IMPORTANCE
# ---------------------------------

st.divider()

st.markdown("### Global Feature Importance")

try:

    model = load_artifacts()

    classifier = model.named_steps["classifier"]

    names = (
        model.named_steps["preprocess"]
        .get_feature_names_out()
    )

    importance = pd.DataFrame({
        "feature": names,
        "importance": classifier.feature_importances_
    })

    importance = (
        importance
        .sort_values("importance", ascending=False)
        .head(12)
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.barh(
        importance["feature"][::-1],
        importance["importance"][::-1]
    )

    ax.set_xlabel(
        "Random Forest feature importance"
    )

    ax.set_ylabel("Input feature")

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Global feature importance is not a causal "
        "explanation for an individual transaction."
    )

except Exception as exc:

    st.info(
        f"Feature importance will appear after model training. {exc}"
    )


# ---------------------------------
# OPTIONAL SHAP EXPLANATION
# ---------------------------------

with st.expander("Optional SHAP Explanation"):

    st.write(
        "Install requirements-shap.txt to add SHAP support. "
        "This MVP uses global Random Forest feature importance "
        "and readable input signals by default."
    )
