"""
FastAPI service exposing:
  POST /classify-report -> predicted MIS/regulatory category for a report snippet

Run with:  uvicorn src.api:app --reload --port 8001
"""
import os
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = FastAPI(title="Intelligent Reporting & NLP Analytics API", version="0.1.0")

_bundle = joblib.load(os.path.join(BASE, "models", "mis_classifier.joblib"))
_vectorizer = _bundle["vectorizer"]
_clf = _bundle["clf"]


class ReportInput(BaseModel):
    report_text: str


@app.post("/classify-report")
def classify_report(report: ReportInput):
    X = _vectorizer.transform([report.report_text])
    pred = _clf.predict(X)[0]
    proba = dict(zip(_clf.classes_, _clf.predict_proba(X)[0].round(3).tolist()))
    return {"predicted_category": pred, "class_probabilities": proba}


@app.get("/health")
def health():
    return {"status": "ok"}
