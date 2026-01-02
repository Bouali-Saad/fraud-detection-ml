import json
import pandas as pd
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from xgboost import XGBClassifier

# =====================================================
# Load model and threshold (ONCE at startup)
# =====================================================

model = XGBClassifier()
model.load_model("models/champion_xgb.json")

with open("models/threshold.json", "r") as f:
    threshold_info = json.load(f)

THRESHOLD = float(threshold_info["threshold"])

# =====================================================
# FastAPI app
# =====================================================

app = FastAPI(title="Fraud Detection API")

# =====================================================
# Input schema (JSON)
# =====================================================

class Transaction(BaseModel):
    Time: float
    Amount: float

    V1: float; V2: float; V3: float; V4: float; V5: float
    V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float

# =====================================================
# Feature engineering (MUST match training)
# =====================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # Rename
    out = out.rename(columns={"Amount": "amount"})

    # Rebuild event_time
    start = pd.Timestamp("2013-01-01")
    out["event_time"] = start + pd.to_timedelta(out["Time"], unit="s")

    # Features
    out["log_amount"] = np.log1p(out["amount"])
    out["hour"] = out["event_time"].dt.hour
    out["day"] = out["event_time"].dt.day
    out["dayofweek"] = out["event_time"].dt.dayofweek

    return out

FEATURES = (
    ["amount", "log_amount", "hour", "day", "dayofweek"] +
    [f"V{i}" for i in range(1, 29)]
)

# =====================================================
# Endpoints
# =====================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "threshold": THRESHOLD
    }

@app.post("/predict")
def predict(tx: Transaction):
    df = pd.DataFrame([tx.model_dump()])
    df = build_features(df)

    X = df[FEATURES]
    score = float(model.predict_proba(X)[:, 1][0])
    is_fraud = int(score >= THRESHOLD)

    return {
        "is_fraud": is_fraud,
        "score": score,
        "threshold": THRESHOLD
    }