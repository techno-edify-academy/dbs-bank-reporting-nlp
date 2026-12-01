# Intelligent Reporting & NLP Analytics Platform

A portfolio project mirroring a bank's compliance/MIS reporting platform:
automated classification of regulatory report snippets, plus forecasting of
daily reporting volume and SLA-breach risk.

> Synthetic, from-scratch rebuild for interview/portfolio use — no
> proprietary data, code, or client IP is used.

## 1. Project Scope

**Problem:** A compliance/MIS team manually tags hundreds of daily report
snippets by risk category, and struggles to plan staffing ahead of
report-volume spikes that risk breaching SLAs.

**Goal:**
1. Auto-classify report snippets into risk categories (Liquidity, Credit,
   Operational, Regulatory Compliance, Market Risk).
2. Forecast daily reporting volume far enough ahead to flag likely SLA
   breaches before they happen.

## 2. Requirements

**Functional**
- Classify a report snippet into one of 5 categories with a confidence score.
- Forecast the next 30 days of report volume and derive an SLA-breach-risk
  flag per day.

**Non-functional**
- Classification must be interpretable enough for a compliance reviewer to
  sanity-check (hence probability output per class, not just a label).
- Forecast errors should be reported honestly (MAE/MAPE), not just accuracy.

## 3. Architecture

```
mis_reports.csv → TF-IDF (1-2 grams) → Logistic Regression → category + probabilities
                                                                    │
                                                          FastAPI /classify-report

reporting_volume.csv → train/test split (last 30 days held out)
                              │
                        SARIMAX(2,1,2)x(1,1,1,7)   (weekly seasonality)
                              │
                     30-day volume forecast → logistic SLA-breach-risk curve
```

## 4. Data

`src/generate_data.py` creates:
- `data/raw/mis_reports.csv` — 1,000 synthetic report snippets across 5 risk
  categories (200 each), generated from category-specific templates with
  randomized figures.
- `data/raw/reporting_volume.csv` — 730 days of daily report volume with a
  slow upward trend, weekly seasonality, a month-end spike, and noise — plus
  a derived SLA-breach-risk label.

**Honest note:** because the report templates use distinct vocabulary per
category, the classifier hits ~100% test accuracy — a real MIS report corpus
will have more overlapping language and land meaningfully lower. Treat the
number here as "the pipeline works correctly," not as a claim about
real-world accuracy.

## 5. Results

**Classification** (`results/classification_report.md`): 100% test accuracy
on the synthetic corpus (see honest note above) — full per-class
precision/recall in the file.

**Forecasting** (`results/forecast_metrics.md`):
- Forecast horizon: 30 days
- MAE: 8.85 reports/day
- MAPE: 3.81%
- 0/30 days in the holdout window flagged high SLA-breach risk (volume stayed
  under the 280/day risk threshold in this run)

## 6. Setup

```bash
cd 02-dbs-bank-reporting-nlp
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/generate_data.py
python src/train_text_classifier.py     # writes results/classification_report.md
python src/forecast_volume.py            # writes results/forecast_metrics.md

cd src && uvicorn api:app --reload --port 8001
# then open http://localhost:8001/docs
```

## 7. What's simplified vs. a real production system, and how to extend it

| This repo | Production equivalent |
|---|---|
| TF-IDF + Logistic Regression | Fine-tuned DistilBERT/RoBERTa via Hugging Face `Trainer` |
| SARIMAX | Prophet and/or an LSTM (`tf.keras`), often ensembled with SARIMAX |
| CSV files | PySpark ingestion from data lake / warehouse |
| Local files | Azure ML Pipelines with scheduled retraining + drift detection |
| No governance layer | Azure DevOps-managed MLOps governance, model versioning, audit logging |

This repo intentionally stays on classical, dependency-light methods so it
runs anywhere in seconds with no GPU or external API — the module boundaries
(`train_text_classifier.py`, `forecast_volume.py`) are written so each
upgrade in the table is a swap inside one file, not a rewrite of the
pipeline.
