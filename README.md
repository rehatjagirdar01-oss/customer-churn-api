# Customer Churn Prediction API

Deploys a trained churn-prediction model as a real-time Flask API, plus a
batch-scoring pipeline for scoring many customers at once.

## Project structure

```
customer-churn-api/
│
├── app/
│   ├── __init__.py          # empty file, makes 'app' a module
│   ├── main.py               # Flask application, run via python -m app.main
│   ├── model.pkl              # Trained churn model
│   ├── model_metadata.json    # Training info + test metrics
│   ├── transformer.pkl        # Preprocessing pipeline
│   └── utils.py                # Helper functions
│
├── test_data/
│   ├── sample_input.json      # JSON input for /predict endpoint
│   └── all_customers.csv      # CSV input for batch scoring
│
├── gold_churn_data.csv     # Training data
├── train_model.py           # Trains model.pkl + transformer.pkl from gold_churn_data.csv
├── batch.py                  # Batch scoring script
├── requirements.txt
├── Procfile                  # For Render/Heroku-style deployment
├── render.yaml                # Render service config
├── runtime.txt                 # Python version pin
├── README.md
└── .gitignore
```

## Setup

```bash
cd customer-churn-api
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## (Optional) Retrain the model

`app/model.pkl` and `app/transformer.pkl` are already committed, so this
step isn't required to run the API. Re-run it only if you change
`gold_churn_data.csv` or the preprocessing/model code:

```bash
python train_model.py
```

This reads `gold_churn_data.csv`, fits the `ColumnTransformer`
(mean-imputation for numeric columns, one-hot encoding for categorical
columns) and a `RandomForestClassifier` on top of it, and overwrites
`app/model.pkl`, `app/transformer.pkl`, and `app/model_metadata.json`.

## Run the API

```bash
python -m app.main
```

The server listens on `localhost:8000`. Test it:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @test_data/sample_input.json
```

Expected response shape:

```json
{
  "churn_probability": 0.59,
  "churn_prediction": "Yes"
}
```

There's also a `GET /health` endpoint for a basic liveness check.

## Run batch scoring

With the API running in one terminal, run this in another:

```bash
python batch.py --input test_data/all_customers.csv
```

This sends every row in the CSV to `/predict`, writes
`scored_customers.csv` (original columns + `churn_probability` +
`churn_prediction`), and logs total requests, failures, and the average
churn probability to `logs/batch_log.txt`.

---

## Maintenance Plan

### 🧠 Retraining

Retrain when performance on a rolling monitoring window (see Drift
detection below) drops meaningfully below the metrics recorded in
`app/model_metadata.json` at initial training time, or on a fixed
quarterly cadence, whichever comes first. Retraining reruns
`train_model.py` against the latest labeled churn data (once true churn
outcomes are known for recent customers), which regenerates
`model.pkl`, `transformer.pkl`, and `model_metadata.json` with fresh
hyperparameter search and test-set evaluation. New artifacts are
validated against a held-out set before replacing the production files,
and the previous artifacts are kept as a fallback in case the new model
underperforms in production.

### 📉 Drift detection

Track two things over time: input (feature) drift and prediction drift.
For input drift, periodically compare the distribution of incoming
`/predict` requests (via the logged features in `batch.py` runs) against
the training distribution stored in `model_metadata.json`, using simple
summary-statistic checks (mean/std shifts, category frequency shifts) or
a population stability index. For prediction drift, monitor the average
`churn_probability` logged in `logs/batch_log.txt` batch-over-batch — a
sustained shift signals either real behavior change or a stale model.
Both should be reviewed weekly at minimum, with alerts if either moves
beyond a set threshold.

### 🗃 Versioning

Tag each trained artifact with the `trained_at_utc` timestamp and
`test_metrics` already captured in `model_metadata.json`, and keep that
file alongside every deployed `model.pkl`/`transformer.pkl` pair so any
running version is traceable. Store prior versions (e.g. in cloud
storage or a model registry) rather than overwriting them, so a bad
deploy can be rolled back quickly. The model and its preprocessing
pipeline are always versioned and deployed together, since a mismatched
transformer/model pair would silently produce invalid predictions.
