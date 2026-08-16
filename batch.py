"""
Batch-scores a CSV of customers against the running /predict API.

Usage (from the project root, with the API already running on localhost:8000):
    python batch.py --input test_data/all_customers.csv

Writes:
    scored_customers.csv   - original rows + churn_probability + churn_prediction
    logs/batch_log.txt     - total requests, failures, average probability
"""

import argparse
import logging
import os

import pandas as pd
import requests

API_URL = "http://localhost:8000/predict"
LOG_DIR = "logs"
LOG_PATH = os.path.join(LOG_DIR, "batch_log.txt")
OUTPUT_PATH = "scored_customers.csv"

# Columns that aren't customer input features (labels / engineered columns
# not expected by the API, or identifiers we want to keep for reporting but
# not send as model input).
NON_FEATURE_COLS = {"Churn"}


def setup_logging():
    os.makedirs(LOG_DIR, exist_ok=True)
    logger = logging.getLogger("batch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    file_handler = logging.FileHandler(LOG_PATH, mode="w")
    file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console_handler)

    return logger


def row_to_customer_payload(row: pd.Series) -> dict:
    customer = row.drop(labels=[c for c in NON_FEATURE_COLS if c in row.index]).to_dict()
    # NaN -> None so it serializes as JSON null instead of failing
    customer = {k: (None if pd.isna(v) else v) for k, v in customer.items()}
    return {"customer": customer}


def main():
    parser = argparse.ArgumentParser(description="Batch-score customers for churn.")
    parser.add_argument("--input", required=True, help="Path to input CSV of customers.")
    args = parser.parse_args()

    logger = setup_logging()

    logger.info(f"Reading input file: {args.input}")
    df = pd.read_csv(args.input)
    if df.columns[0].startswith("Unnamed"):
        df = df.drop(columns=[df.columns[0]])

    total_requests = 0
    failures = 0
    probabilities = []

    probability_col = []
    prediction_col = []

    for _, row in df.iterrows():
        payload = row_to_customer_payload(row)
        total_requests += 1

        try:
            response = requests.post(API_URL, json=payload, timeout=10)
            if response.status_code == 200:
                result = response.json()
                prob = result.get("churn_probability")
                pred = result.get("churn_prediction")
                probability_col.append(prob)
                prediction_col.append(pred)
                if prob is not None:
                    probabilities.append(prob)
            else:
                failures += 1
                logger.warning(
                    f"Row {total_requests}: non-200 response "
                    f"({response.status_code}): {response.text}"
                )
                probability_col.append(None)
                prediction_col.append(None)
        except requests.RequestException as exc:
            failures += 1
            logger.warning(f"Row {total_requests}: request failed: {exc}")
            probability_col.append(None)
            prediction_col.append(None)

    df["churn_probability"] = probability_col
    df["churn_prediction"] = prediction_col
    df.to_csv(OUTPUT_PATH, index=False)

    avg_probability = sum(probabilities) / len(probabilities) if probabilities else 0.0

    logger.info("---- Batch scoring summary ----")
    logger.info(f"Total requests: {total_requests}")
    logger.info(f"Failures: {failures}")
    logger.info(f"Average churn probability: {avg_probability:.4f}")
    logger.info(f"Scored output written to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
