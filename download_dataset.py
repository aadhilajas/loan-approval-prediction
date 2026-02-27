"""
download_dataset.py
-------------------
Generates a realistic synthetic loan approval dataset (Kaggle Loan Prediction-style)
and saves it to data/loan_data.csv.

Features
--------
Numerical  : age, income, credit_score, loan_amount, loan_term
Categorical: employment_status, education, marital_status
Target     : loan_approved (0 / 1)

Usage
-----
    python download_dataset.py
"""

import os
import numpy as np
import pandas as pd

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
RNG  = np.random.default_rng(SEED)
N    = 2500          # dataset size

# ── Output path ──────────────────────────────────────────────────────────────
OUTPUT_DIR  = "data"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "loan_data.csv")


# ─────────────────────────────────────────────────────────────────────────────
# Helper: clip an array and round to integers
# ─────────────────────────────────────────────────────────────────────────────
def _int_clip(arr: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return np.clip(arr, lo, hi).astype(int)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Categorical features
# ─────────────────────────────────────────────────────────────────────────────
employment_status = RNG.choice(
    ["employed", "self-employed", "unemployed"],
    size=N,
    p=[0.60, 0.25, 0.15],
)

education = RNG.choice(
    ["graduate", "not graduate"],
    size=N,
    p=[0.65, 0.35],
)

marital_status = RNG.choice(
    ["married", "single"],
    size=N,
    p=[0.55, 0.45],
)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Numerical features (realistic distributions)
# ─────────────────────────────────────────────────────────────────────────────
# Age: 22–65, roughly normal centred at 38
age = _int_clip(RNG.normal(loc=38, scale=10, size=N), 22, 65)

# Income: log-normal to mimic right-skewed salary distribution (in USD)
# median ≈ $55k, range $15k–$250k
income_raw = RNG.lognormal(mean=10.9, sigma=0.5, size=N)
income = _int_clip(income_raw, 15_000, 250_000)

# Credit score: normal centred at 680, range 300–850
credit_score = _int_clip(RNG.normal(loc=680, scale=75, size=N), 300, 850)

# Loan amount: depends loosely on income (3–6× annual income, capped at $600k)
loan_amount_raw = income * RNG.uniform(0.5, 5.0, size=N)
loan_amount = _int_clip(loan_amount_raw, 5_000, 600_000)

# Loan term: typical mortgage/personal loan terms in months
loan_term = RNG.choice([12, 24, 36, 60, 84, 120, 180, 240, 360], size=N,
                        p=[0.05, 0.10, 0.15, 0.20, 0.15, 0.15, 0.10, 0.05, 0.05])

# ─────────────────────────────────────────────────────────────────────────────
# 3. Target: loan_approved (logistic-style rule → realistic ≈60 % approval)
# ─────────────────────────────────────────────────────────────────────────────
# Build a score from feature signals
score = (
      0.010 * (credit_score - 650)          # high credit → more likely approved
    + 0.000_005 * income                    # higher income helps
    - 0.000_003 * loan_amount               # larger loan → more risk
    - 0.001 * loan_term                     # longer term → slight risk
    + (education == "graduate").astype(int) * 0.5
    + (employment_status == "employed").astype(int) * 0.8
    + (employment_status == "self-employed").astype(int) * 0.3
    + (marital_status == "married").astype(int) * 0.2
    - 1.5                                   # intercept (calibrate base rate)
)

# Convert to probability via sigmoid
prob_approved = 1 / (1 + np.exp(-score))

# Draw binary outcome
loan_approved = (RNG.random(size=N) < prob_approved).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Assemble DataFrame
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame({
    "age":               age,
    "income":            income,
    "credit_score":      credit_score,
    "loan_amount":       loan_amount,
    "loan_term":         loan_term,
    "employment_status": employment_status,
    "education":         education,
    "marital_status":    marital_status,
    "loan_approved":     loan_approved,
})

# ─────────────────────────────────────────────────────────────────────────────
# 5. Save to CSV
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)
df.to_csv(OUTPUT_FILE, index=False)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Summary report
# ─────────────────────────────────────────────────────────────────────────────
print(f"[OK] Dataset saved -> {OUTPUT_FILE}")
print(f"    Rows: {len(df):,}   |   Columns: {len(df.columns)}")
print(f"    Approval rate : {df['loan_approved'].mean():.1%}\n")
print("-- Numerical summary ------------------------------------------")
print(df[["age", "income", "credit_score", "loan_amount", "loan_term"]].describe().round(1))
print("\n-- Categorical counts -----------------------------------------")
for col in ["employment_status", "education", "marital_status"]:
    print(f"\n{col}:\n{df[col].value_counts().to_string()}")
