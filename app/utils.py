"""
Helper functions used by the Flask app: loading the trained model and
preprocessing pipeline, and turning a raw customer dict into a prediction.
"""

import os
import pickle

import pandas as pd

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "model.pkl")
TRANSFORMER_PATH = os.path.join(APP_DIR, "transformer.pkl")


def load_artifacts():
    """Load the fitted preprocessing pipeline and model from disk."""
    with open(TRANSFORMER_PATH, "rb") as f:
        transformer = pickle.load(f)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return transformer, model


def customer_dict_to_dataframe(customer: dict) -> pd.DataFrame:
    """Convert a single customer's raw JSON fields into a one-row DataFrame.

    Drops 'customerID' if present (the model was never trained on it) and
    coerces TotalCharges to numeric, mirroring the training-time cleanup.
    """
    row = dict(customer)
    row.pop("customerID", None)

    df = pd.DataFrame([row])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    return df


def predict_churn(customer: dict, transformer, model):
    """Run the full predict path for a single customer dict.

    Returns (churn_probability: float, churn_prediction: 'Yes'/'No').
    """
    df = customer_dict_to_dataframe(customer)

    # Make sure the DataFrame has every column the transformer expects,
    # even if the caller omitted an optional field. Missing numeric values
    # are handled by the pipeline's imputer; missing categoricals fall back
    # to a placeholder the OneHotEncoder will simply not recognize
    # (handle_unknown="ignore" keeps this from crashing).
    expected_cols = []
    for _, _, cols in transformer.transformers_:
        expected_cols.extend(cols)
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None

    transformed = transformer.transform(df)
    probability = float(model.predict_proba(transformed)[0, 1])
    prediction = "Yes" if probability >= 0.5 else "No"

    return probability, prediction
