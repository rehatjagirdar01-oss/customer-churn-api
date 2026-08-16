"""
Trains the churn prediction model and its preprocessing pipeline.

Reads gold_churn_data.csv, fits a ColumnTransformer (imputation + one-hot
encoding) and a RandomForestClassifier on top of it, evaluates on a held-out
test split, and saves two separate artifacts:

  app/transformer.pkl  -> the fitted ColumnTransformer (preprocessing only)
  app/model.pkl         -> the fitted classifier (trained on transformed data)

Also writes app/model_metadata.json with basic training info and test
metrics, for traceability.

Run from the project root:
    python train_model.py
"""

import json
import pickle
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = "gold_churn_data.csv"
MODEL_PATH = "app/model.pkl"
TRANSFORMER_PATH = "app/transformer.pkl"
METADATA_PATH = "app/model_metadata.json"

RANDOM_STATE = 42


def load_and_split_xy(path: str):
    df = pd.read_csv(path)

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    X = X.drop(columns=["customerID"])
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")

    y = y.map({"Yes": 1, "No": 0})

    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="mean"), numerical_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_cols,
            ),
        ]
    )
    return preprocessor, categorical_cols, numerical_cols


def main():
    print(f"Loading data from {DATA_PATH} ...")
    X, y = load_and_split_xy(DATA_PATH)
    print(f"Features shape: {X.shape}, target distribution:\n{y.value_counts(normalize=True)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocessor, categorical_cols, numerical_cols = build_preprocessor(X_train)

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    model.fit(X_train_transformed, y_train)

    y_pred = model.predict(X_test_transformed)
    y_proba = model.predict_proba(X_test_transformed)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }
    print("Test set metrics:", metrics)

    with open(TRANSFORMER_PATH, "wb") as f:
        pickle.dump(preprocessor, f)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    metadata = {
        "model_type": type(model).__name__,
        "hyperparameters": model.get_params(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "numerical_features": numerical_cols,
        "categorical_features": categorical_cols,
        "test_metrics": metrics,
    }
    # hyperparameters dict can contain non-JSON-serializable values (e.g. None is fine,
    # but be defensive in case sklearn adds objects in future versions)
    metadata["hyperparameters"] = {
        k: (v if isinstance(v, (str, int, float, bool, type(None))) else str(v))
        for k, v in metadata["hyperparameters"].items()
    }

    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved transformer to {TRANSFORMER_PATH}")
    print(f"Saved metadata to {METADATA_PATH}")


if __name__ == "__main__":
    main()
