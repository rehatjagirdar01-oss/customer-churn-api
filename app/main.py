"""
Real-time churn inference API.

Run from the project root as a module:
    python -m app.main

Listens on localhost:8000 and exposes:
    POST /predict   - score a single customer
    GET  /health    - basic liveness check
"""

import logging

from flask import Flask, jsonify, request

from app.utils import load_artifacts, predict_churn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Load the trained pipeline once, at process startup, instead of per-request.
transformer, model = load_artifacts()
logger.info("Model and transformer loaded successfully.")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)

    if not payload or "customer" not in payload:
        return (
            jsonify({"error": "Request body must be JSON with a 'customer' object."}),
            400,
        )

    customer = payload["customer"]

    try:
        probability, prediction = predict_churn(customer, transformer, model)
    except Exception as exc:  # noqa: BLE001 - want to surface any failure as a 400
        logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {exc}"}), 400

    return (
        jsonify(
            {
                "churn_probability": round(probability, 4),
                "churn_prediction": prediction,
            }
        ),
        200,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
