"""
backend/main.py
---------------
FastAPI service exposing the Loan Approval model.

Provides:
- GET  /         : Health check
- POST /predict  : JSON in -> Approval probability out (stores request in SQLite)
"""

import json
import os
import sqlite3
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "model", "features.json")
DB_PATH = os.path.join(BASE_DIR, "loan_predictions.db")

# ── Manual Categorical Encodings (LabelEncoders from training) ───────────────
# Inferred from model training output
ENCODING_MAPS = {
    "employment_status": {"employed": 0, "self-employed": 1, "unemployed": 2},
    "education": {"graduate": 0, "not graduate": 1},
    "marital_status": {"married": 0, "single": 1},
}


# ── Global state ─────────────────────────────────────────────────────────────
model = None
feature_names = None

# ── Models ───────────────────────────────────────────────────────────────────
class LoanApplication(BaseModel):
    age: int = Field(..., ge=18, le=100)
    income: float = Field(..., ge=0)
    credit_score: int = Field(..., ge=300, le=850)
    loan_amount: float = Field(..., ge=0)
    loan_term: int = Field(..., ge=1)
    employment_status: Literal["employed", "self-employed", "unemployed"]
    education: Literal["graduate", "not graduate"]
    marital_status: Literal["married", "single"]

class PredictionResponse(BaseModel):
    approval_probability: float

# ── App Setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Loan Prediction API",
    description="API for predicting loan approval probabilities.",
    version="1.0.0",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Database Initialization ──────────────────────────────────────────────────
def init_db() -> None:
    """Creates the SQLite database and predictions table if they don't exist."""
    # Ensure directory exists for DB path, just in case
    db_dir = os.path.dirname(DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
        
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                age INTEGER,
                income REAL,
                credit_score INTEGER,
                loan_amount REAL,
                loan_term INTEGER,
                employment_status TEXT,
                education TEXT,
                marital_status TEXT,
                approval_probability REAL,
                timestamp DATETIME
            )
        """)
        conn.commit()


# ── Startup Logic ────────────────────────────────────────────────────────────
@app.on_event("startup")
def startup_event():
    """Loads model and feature mapping into memory + initialises DB."""
    global model, feature_names
    
    init_db()

    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Missing model file: {MODEL_PATH}")
    if not os.path.exists(FEATURES_PATH):
        raise RuntimeError(f"Missing features file: {FEATURES_PATH}")

    model = joblib.load(MODEL_PATH)
    with open(FEATURES_PATH, "r", encoding="utf-8") as f:
        feature_names = json.load(f)


# ── Endpoints ────────────────────────────────────────────────────────────────
@app.get("/")
def health_check():
    """Simple health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "features_loaded": bool(feature_names),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: LoanApplication):
    """Predicts the likelihood of loan approval based on application data."""
    if model is None or not feature_names:
        raise HTTPException(
            status_code=503,
            detail="Service not ready: Model / features missing.",
        )

    # 1. Map categoricals
    try:
        emp_encoded = ENCODING_MAPS["employment_status"][request.employment_status]
        edu_encoded = ENCODING_MAPS["education"][request.education]
        mar_encoded = ENCODING_MAPS["marital_status"][request.marital_status]
    except KeyError as e:
        raise HTTPException(status_code=400, detail=f"Invalid categorical value: {e}")

    # 2. Build feature dictionary cleanly
    input_data = {
        "age": request.age,
        "income": request.income,
        "credit_score": request.credit_score,
        "loan_amount": request.loan_amount,
        "loan_term": request.loan_term,
        "employment_status": emp_encoded,
        "education": edu_encoded,
        "marital_status": mar_encoded,
    }

    # 3. Create DataFrame ordered exactly as seen in training
    try:
        row = [input_data[f] for f in feature_names]
        df = pd.DataFrame([row], columns=feature_names)
    except KeyError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Missing mapping for required feature: {e}",
        )

    # 4. Predict probability for class 1 (approved)
    # predict_proba returns e.g. [[0.18, 0.82]]
    probs = model.predict_proba(df)[0]
    
    # Check if there are 2 classes in the array or just 1 (edge case)
    if len(probs) > 1:
        approval_prob = round(float(probs[1]), 2)
    else:
        # Extreme tie or constant class logic (fallback fallback)
        approval_prob = round(float(probs[0]), 2) if model.classes_[0] == 1 else 0.0

    # 5. Insert into SQLite for record-keeping
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO predictions (
                age, income, credit_score, loan_amount, loan_term,
                employment_status, education, marital_status,
                approval_probability, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            request.age,
            request.income,
            request.credit_score,
            request.loan_amount,
            request.loan_term,
            request.employment_status,
            request.education,
            request.marital_status,
            approval_prob,
            datetime.utcnow().isoformat()
        ))
        conn.commit()

    return {"approval_probability": approval_prob}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
