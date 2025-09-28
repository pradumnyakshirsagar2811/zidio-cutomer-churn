
"""
train_model.py
Trains churn prediction models on customers.csv and saves model artifacts:
- scaler.joblib
- rf_model.joblib
- lr_model.joblib
- model_report.json
Usage: python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
import joblib, json
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), ".")
customers = pd.read_csv(os.path.join(DATA_DIR, "customers.csv"), parse_dates=["last_purchase_date","signup_date"])

# Feature engineering
df = customers.copy()
df["days_since_last_purchase"] = (pd.Timestamp.now() - df["last_purchase_date"]).dt.days
df["signup_days_ago"] = (pd.Timestamp.now() - df["signup_date"]).dt.days
df["gender_enc"] = LabelEncoder().fit_transform(df["gender"])
features = ["age","tenure_months","monthly_spend","num_logins_30d","days_since_last_purchase","signup_days_ago","gender_enc"]
X = df[features].fillna(0)
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_train_s, y_train)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_s, y_train)

# Evaluate
def eval_model(m, Xs, ys):
    preds = m.predict(Xs)
    probs = m.predict_proba(Xs)[:,1] if hasattr(m, "predict_proba") else None
    report = classification_report(ys, preds, output_dict=True)
    auc = roc_auc_score(ys, probs) if probs is not None else None
    return report, auc

rf_report, rf_auc = eval_model(rf, X_test_s, y_test)
lr_report, lr_auc = eval_model(lr, X_test_s, y_test)

artifacts = {
    "features": features,
    "rf_metrics": {"classification_report": rf_report, "roc_auc": rf_auc},
    "lr_metrics": {"classification_report": lr_report, "roc_auc": lr_auc}
}

joblib.dump(scaler, os.path.join(DATA_DIR, "scaler.joblib"))
joblib.dump(rf, os.path.join(DATA_DIR, "rf_model.joblib"))
joblib.dump(lr, os.path.join(DATA_DIR, "lr_model.joblib"))

with open(os.path.join(DATA_DIR, "model_report.json"), "w") as f:
    json.dump(artifacts, f, indent=2)

print("Training complete. Artifacts saved: scaler.joblib, rf_model.joblib, lr_model.joblib, model_report.json")
