# HANDOFF: Fraud Detection System

Update this after every milestone. Full design is in PROJECT\_SPEC.md.

## Goal

Resume-level, end-to-end fraud detection system. First of 3 ML projects (next: demand forecasting, recommendation system). Deep learning and AI projects come later.

## Decisions so far

* Sparkov dataset (has card, time and location fields; the ULB Kaggle set does not).
* FastAPI, PostgreSQL, Streamlit, Docker. Redis and Kafka left out of version 1.
* Python 3.12 or 3.13 (pinned package versions need 3.12+).
* Local Windows; database on port 5433.
* Split by time; features use past transactions only; SMOTE on training data only.

## Current phase

Phase 3 (in progress).

## Progress

* \[x] 0 Setup
* \[X] 1 Exploration and split
* \[X] 2 Features
* \[ ] 3 Models
* \[ ] 4 Calibration, threshold, SHAP, final test
* \[ ] 5 Database and API
* \[ ] 6 Replay and dashboard
* \[ ] 7 Docker, CI, deployment, README

## Working

PostgreSQL starts with Docker Compose; connection test and lint pass.
Time split (tested) and exploration; findings in notebooks/findings.md.

Feature code in src/features/ (15 features), tested against future data.

## Broken or unfinished

Nothing known..

## Results (measured only)

|Model|Data split|PR-AUC|Recall|Precision|
|-|-|-|-|-|

## How to run

PowerShell, from the project folder:

```
py -3.12 -m venv .venv
.venv\\\\\\\\Scripts\\\\\\\\python -m pip install -r requirements.txt
copy .env.example .env      # then edit .env
docker compose up -d --wait
.venv\\\\\\\\Scripts\\\\\\\\python -m pytest -v
.venv\\\\\\\\Scripts\\\\\\\\python -m ruff check .
```

Model comparison: fit Jan-Sep 2019, validate Oct-Dec 2019.

## Next step

Random Forest, then XGBoost. Baseline LR: PR-AUC 0.595, recall 0.754, precision 0.279 at 1% FPR.

