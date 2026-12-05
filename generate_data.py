"""Create a reproducible synthetic transaction dataset for this demo only."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "transactions.csv"

def main(n_rows: int = 12000, seed: int = 42):
    rng = np.random.default_rng(seed)
    amount = np.clip(rng.lognormal(mean=3.8, sigma=1.0, size=n_rows), 1, 5000)
    hour = rng.integers(0, 24, size=n_rows)
    categories = np.array(["groceries", "fuel", "travel", "electronics", "fashion", "utilities"])
    merchant = rng.choice(categories, size=n_rows, p=[.25, .16, .08, .16, .18, .17])
    country = rng.choice(["domestic", "foreign"], size=n_rows, p=[.91, .09])
    device = rng.beta(2, 5, size=n_rows)
    ip = rng.beta(2, 5, size=n_rows)
    velocity = np.clip(rng.poisson(1.4, size=n_rows), 0, 15)
    age = np.clip(rng.gamma(3.0, 180.0, size=n_rows).astype(int), 1, 3000)
    international = (country == "foreign").astype(int)

    # Synthetic label-generating rule. It creates a learnable demo pattern,
    # not a model of actual criminal behaviour or real banking data.
    logit = (
        -5.0
        + 2.0 * (device > .78)
        + 2.2 * (ip > .78)
        + 0.22 * (velocity - 2).clip(0)
        + 1.0 * international
        + 0.8 * (amount > 1200)
        + 0.9 * (hour <= 4)
        + 0.8 * (age < 45)
        + 0.6 * np.isin(merchant, ["electronics", "travel"])
    )
    probability = 1 / (1 + np.exp(-logit))
    fraud = rng.binomial(1, probability)

    df = pd.DataFrame({
        "amount": amount.round(2),
        "hour": hour,
        "merchant_category": merchant,
        "country": country,
        "device_risk_score": device.round(3),
        "ip_risk_score": ip.round(3),
        "transaction_velocity": velocity,
        "account_age_days": age,
        "is_international": international,
        "is_fraud": fraud
    })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Created {len(df):,} synthetic rows at {OUT}")
    print(f"Synthetic fraud rate: {df['is_fraud'].mean():.2%}")

if __name__ == "__main__":
    main()
