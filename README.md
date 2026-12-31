# Fraud Detection System

Scores card transactions, explains why one looks risky, raises an alert and lets an investigator review it.

> **The data is synthetic** ([Sparkov simulated transactions](https://www.kaggle.com/kartik2112/fraud-detection)). Results do not show how the system would perform on real payments.

## How it works

```mermaid
flowchart LR
    R[Replay script] --> A[FastAPI]
    A <--> P[(PostgreSQL)]
    A --> M[Model, calibrator, SHAP]
    D[Streamlit dashboard] <--> A
```

Training and the API use the same feature code (`src/features/`), and a script checks that both give the same values.

**Stack:** Python, scikit-learn, XGBoost, SHAP, FastAPI, SQLAlchemy, Alembic, PostgreSQL, Streamlit, Docker Compose, GitHub Actions.

## Results

Final test on `fraudTest.csv` (555,719 transactions, 2,145 frauds), untouched until the model and threshold were fixed:

| PR-AUC | Recall | Precision | Alerts |
|---|---|---|---|
| 0.952 | 0.972 | 0.485 | 4,298 |

The alert threshold (0.013) was chosen by cost, **assuming $5 per review**. It also assumes every reviewed fraud is stopped.

Model comparison on validation data: [notebooks/model_comparison.md](notebooks/model_comparison.md).

## Design choices

- **Split by time**, so the model never learns from the future.
- **History features use only earlier transactions**, with tests for this.
- **Probabilities are calibrated** (sigmoid) before a threshold is applied.
- **Card numbers are stored only as keyed hashes.**
- **A repeated transaction is scored once.**

## Run it (Windows PowerShell)

You need Docker Desktop, Git and Python 3.13. Download `fraudTrain.csv` and `fraudTest.csv` from Kaggle into `data/`.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env    # then replace every change-me

# train and save the model
.venv\Scripts\python -m src.training.calibrate
.venv\Scripts\python -m src.training.threshold
.venv\Scripts\python -m scripts.save_model

# create the tables and load card history
docker compose up -d --wait db
.venv\Scripts\python -m alembic upgrade head
.venv\Scripts\python -m scripts.load_history

# start everything
docker compose up -d --build --wait
.venv\Scripts\python -m scripts.replay --limit 1000
```

Dashboard: http://127.0.0.1:8501. API documentation: http://127.0.0.1:8000/docs.

## Tests

With the database running and the tables created:

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
```

## Limitations

- Synthetic data, so fraud patterns are likely easier than real ones.
- The review cost is an assumption.
- One shared API key; there are no user accounts.
- No monitoring for changes in the data over time, and no automatic retraining.
- Runs locally; it is not deployed.
