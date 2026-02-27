"""
model/train.py
--------------
Trains a DecisionTreeClassifier on the loan approval dataset.

Outputs
-------
model/model.pkl              - Trained model (joblib)
model/features.json          - Ordered list of feature names
model/tree.png               - Decision-tree visualisation
model/feature_importance.png - Bar chart of feature importances

Usage
-----
    python model/train.py
"""

import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for servers / CI)
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "loan_data.csv")
MODEL_DIR  = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH    = os.path.join(MODEL_DIR, "model.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "features.json")
TREE_IMG      = os.path.join(MODEL_DIR, "tree.png")
FI_IMG        = os.path.join(MODEL_DIR, "feature_importance.png")

# ── Constants ─────────────────────────────────────────────────────────────────
TARGET          = "loan_approved"
CATEGORICAL_COLS = ["employment_status", "education", "marital_status"]
RANDOM_STATE    = 42
TEST_SIZE       = 0.20
MAX_DEPTH       = 5


# ─────────────────────────────────────────────────────────────────────────────
# 1. Load
# ─────────────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        sys.exit(f"[ERROR] Dataset not found: {path}\n"
                 "Run download_dataset.py first.")
    df = pd.read_csv(path)
    print(f"[INFO] Loaded {len(df):,} rows from '{path}'")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. Preprocess
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """
    Encode categorical columns in-place using LabelEncoder.
    Returns the encoded DataFrame and a dict of fitted encoders.
    """
    encoders: dict[str, LabelEncoder] = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"[INFO] Encoded '{col}': {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return df, encoders


# ─────────────────────────────────────────────────────────────────────────────
# 3. Train
# ─────────────────────────────────────────────────────────────────────────────
def train(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)
    print(f"[INFO] Model trained  (max_depth={MAX_DEPTH}, "
          f"leaves={clf.get_n_leaves()}, depth={clf.get_depth()})")
    return clf


# ─────────────────────────────────────────────────────────────────────────────
# 4. Evaluate
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(
    clf: DecisionTreeClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    y_pred = clf.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    separator = "-" * 42
    print(f"\n{separator}")
    print(" Evaluation Results")
    print(separator)
    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Rejected', 'Approved'])}")


# ─────────────────────────────────────────────────────────────────────────────
# 5 & 6. Save model and feature names
# ─────────────────────────────────────────────────────────────────────────────
def save_artifacts(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
) -> None:
    joblib.dump(clf, MODEL_PATH)
    print(f"[INFO] Model saved    -> {MODEL_PATH}")

    with open(FEATURES_PATH, "w", encoding="utf-8") as f:
        json.dump(feature_names, f, indent=2)
    print(f"[INFO] Features saved -> {FEATURES_PATH}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Visualise decision tree
# ─────────────────────────────────────────────────────────────────────────────
def plot_decision_tree(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    class_names: list[str],
    path: str,
) -> None:
    fig, ax = plt.subplots(figsize=(28, 12))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Decision Tree — Loan Approval", fontsize=16, fontweight="bold", pad=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Tree image     -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Feature importance plot
# ─────────────────────────────────────────────────────────────────────────────
def plot_feature_importance(
    clf: DecisionTreeClassifier,
    feature_names: list[str],
    path: str,
) -> None:
    importances = clf.feature_importances_
    fi_series = (
        pd.Series(importances, index=feature_names)
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.RdYlGn(fi_series.values / fi_series.values.max())
    bars = ax.barh(fi_series.index, fi_series.values, color=colors, edgecolor="white")

    for bar, val in zip(bars, fi_series.values):
        ax.text(
            bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", ha="left", fontsize=9
        )

    ax.set_xlabel("Gini Importance", fontsize=11)
    ax.set_title("Feature Importances — Loan Approval Model",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(0, fi_series.values.max() * 1.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] FI plot        -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    print("=" * 42)
    print(" Loan Approval — Training Pipeline")
    print("=" * 42)

    # 1. Load
    df = load_data(DATA_PATH)

    # 2. Preprocess
    df, _encoders = preprocess(df)

    feature_cols = [c for c in df.columns if c != TARGET]
    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"[INFO] Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    # 3. Train
    clf = train(X_train, y_train)

    # 4. Evaluate
    evaluate(clf, X_test, y_test)

    # 5 & 6. Save model + features
    save_artifacts(clf, feature_cols)

    # 7. Decision-tree visualisation
    plot_decision_tree(
        clf,
        feature_names=feature_cols,
        class_names=["Rejected", "Approved"],
        path=TREE_IMG,
    )

    # 8. Feature importance
    plot_feature_importance(clf, feature_cols, FI_IMG)

    print("\n[DONE] All artifacts saved successfully.")


if __name__ == "__main__":
    main()
