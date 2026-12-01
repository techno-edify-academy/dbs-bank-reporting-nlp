"""
Automated classification of MIS/regulatory report snippets, mirroring:
  "Built an NLP pipeline using Hugging Face Transformers (DistilBERT, RoBERTa)
   for automated classification and summarisation of regulatory and MIS
   reports, reducing manual tagging effort by 55%."

WHY THIS VERSION IS SIMPLIFIED
This sandbox has no access to huggingface.co to download pretrained
DistilBERT/RoBERTa weights. This script uses TF-IDF + Logistic Regression,
a strong, fast classical baseline for short, template-structured report text.

TO MATCH THE ORIGINAL STACK (once you have internet/HF access):
  from transformers import AutoTokenizer, AutoModelForSequenceClassification
  tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
  model = AutoModelForSequenceClassification.from_pretrained(
      "distilbert-base-uncased", num_labels=len(categories))
  # then fine-tune with the HF Trainer API on the same mis_reports.csv
The train/test split and evaluation code below stays identical either way —
only the vectorizer + model block changes.
"""
import os
import json
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    df = pd.read_csv(os.path.join(BASE, "data", "raw", "mis_reports.csv"))
    X_train, X_test, y_train, y_test = train_test_split(
        df["report_text"], df["category"], test_size=0.25, random_state=7, stratify=df["category"]
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, C=5.0)
    clf.fit(X_train_vec, y_train)

    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    print(f"Test accuracy: {acc:.3f}\n")
    print(classification_report(y_test, y_pred))

    models_dir = os.path.join(BASE, "models")
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "clf": clf}, os.path.join(models_dir, "mis_classifier.joblib"))

    results_dir = os.path.join(BASE, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "classification_report.json"), "w") as f:
        json.dump({"accuracy": acc, "report": report}, f, indent=2)

    with open(os.path.join(results_dir, "classification_report.md"), "w") as f:
        f.write("# MIS Report Classification — Results\n\n")
        f.write(f"**Test accuracy:** {acc:.3f}\n\n")
        f.write("| Category | Precision | Recall | F1 |\n|---|---|---|---|\n")
        for cat, m in report.items():
            if isinstance(m, dict) and "precision" in m and cat not in ("accuracy",):
                f.write(f"| {cat} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1-score']:.2f} |\n")


if __name__ == "__main__":
    main()
