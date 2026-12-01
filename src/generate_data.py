"""
Generates synthetic data for the Intelligent Reporting & NLP Analytics project:
  1. data/raw/mis_reports.csv     - short synthetic MIS/regulatory report snippets
                                    with a category label (for text classification)
  2. data/raw/reporting_volume.csv - a daily time series of report volume with
                                    trend + weekly seasonality + noise (for forecasting)
"""
import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(7)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CATEGORY_TEMPLATES = {
    "Liquidity Risk": [
        "Daily liquidity coverage ratio dropped to {v}% against a regulatory floor of 100%.",
        "Net stable funding ratio reported at {v}% for the current reporting period.",
        "Cash outflow stress test shows a {v}% deviation from the baseline scenario.",
    ],
    "Credit Risk": [
        "Non-performing loan ratio increased to {v}% in the retail lending portfolio.",
        "Provision coverage ratio for corporate exposures stands at {v}%.",
        "Credit downgrade migration rate for the quarter was {v}%.",
    ],
    "Operational Risk": [
        "System downtime incidents this month totaled {v} hours across core banking platforms.",
        "Reconciliation exceptions in the operations desk rose by {v}% week-on-week.",
        "Third-party vendor SLA breaches recorded {v} instances this quarter.",
    ],
    "Regulatory Compliance": [
        "AML transaction monitoring flagged {v} alerts requiring escalation to compliance.",
        "KYC refresh backlog stands at {v} customer accounts pending review.",
        "Regulatory reporting submission was filed with a {v}-day delay against the SLA.",
    ],
    "Market Risk": [
        "Value-at-risk (VaR) for the trading book was reported at {v} basis points.",
        "Interest rate sensitivity (PV01) exposure moved by {v}% versus last quarter.",
        "FX open position limit utilization reached {v}% of the approved threshold.",
    ],
}


def generate_mis_reports(n_per_category: int = 200) -> pd.DataFrame:
    rows = []
    for category, templates in CATEGORY_TEMPLATES.items():
        for _ in range(n_per_category):
            template = RNG.choice(templates)
            value = round(RNG.uniform(0.5, 45), 1)
            text = template.format(v=value)
            rows.append({"report_text": text, "category": category})
    df = pd.DataFrame(rows)
    return df.sample(frac=1, random_state=7).reset_index(drop=True)


def generate_reporting_volume(n_days: int = 730) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    t = np.arange(n_days)
    trend = 200 + 0.05 * t  # slow upward trend as the bank onboards more reporting lines
    weekly_seasonality = 30 * np.sin(2 * np.pi * t / 7)
    month_end_spike = np.where(pd.Series(dates).dt.is_month_end, 60, 0)
    noise = RNG.normal(0, 10, size=n_days)
    volume = trend + weekly_seasonality + month_end_spike + noise
    volume = np.clip(volume, 50, None).round().astype(int)

    sla_breach_risk = 1 / (1 + np.exp(-(volume - 280) / 15))  # logistic risk curve
    df = pd.DataFrame({
        "date": dates,
        "report_volume": volume,
        "sla_breach_risk": np.round(sla_breach_risk, 3),
    })
    return df


if __name__ == "__main__":
    raw_dir = os.path.join(BASE, "data", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    mis_df = generate_mis_reports()
    mis_path = os.path.join(raw_dir, "mis_reports.csv")
    mis_df.to_csv(mis_path, index=False)
    print(f"Wrote {len(mis_df)} MIS report snippets across {mis_df['category'].nunique()} categories -> {mis_path}")

    vol_df = generate_reporting_volume()
    vol_path = os.path.join(raw_dir, "reporting_volume.csv")
    vol_df.to_csv(vol_path, index=False)
    print(f"Wrote {len(vol_df)} days of reporting-volume time series -> {vol_path}")
