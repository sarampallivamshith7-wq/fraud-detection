# Fraud Detection System: Project Specification

## 1. Goal
Score each card transaction, explain why it looks risky, raise an alert, and let an investigator review it.

**Out of scope for version 1:** real payment data, Kafka, Kubernetes, deep learning, user sign-up.

## 2. Tech stack
| Layer | Choice |
|---|---|
| Language | Python 3.11+ |
| Data and ML | Pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, SHAP |
| Backend | FastAPI, Pydantic, SQLAlchemy, Alembic |
| Database | PostgreSQL |
| Frontend | Streamlit (talks only to the API, never to the database) |
| Quality | pytest, Ruff, GitHub Actions |
| Deployment | Docker Compose |

Pin exact versions in `requirements.txt`. Redis is a later upgrade, only if measured latency needs it.

## 3. Dataset
Sparkov simulated card transactions: https://www.kaggle.com/kartik2112/fraud-detection
Files: `fraudTrain.csv`, `fraudTest.csv`. It is synthetic, and the README must say so.

## 4. Architecture
```
Replay script ──> FastAPI ──> Feature builder <──> PostgreSQL (history)
                     │              │
                     │              v
                     │        Model + calibrator + SHAP
                     │              │
                     └──> save score and alert ──> PostgreSQL
Streamlit dashboard <──> FastAPI

Offline: CSV -> features -> train -> evaluate -> saved model artifact
```

**Key rule:** training and the API use the same feature code in `src/features/`, so their results match.

## 5. Folder structure
```
fraud-detection/
  data/            (not committed)
  models/          (artifacts, not committed)
  notebooks/
  src/features/    src/training/
  api/             main.py, routes/, schemas.py, db.py, scoring.py
  app/             streamlit_app.py
  scripts/         load_history.py, replay.py
  migrations/      tests/
  docker-compose.yml  .env.example  requirements.txt
  README.md  HANDOFF.md  PROJECT_SPEC.md
```

## 6. Database
| Table | Columns |
|---|---|
| transactions | trans_id (PK), card_hash, ts, amount, merchant, category, lat, long, merch_lat, merch_long, created_at |
| predictions | id (PK), trans_id (FK, unique), probability, decision, reasons (JSONB), model_version, latency_ms, created_at |
| alerts | id (PK), prediction_id (FK, unique), status (open / confirmed / false_alarm), note, reviewed_at |

- Index `transactions (card_hash, ts)`.
- Store a keyed hash of the card number (secret in `.env`). Never store names or street addresses.
- Keep the true `is_fraud` label out of the scoring request.

## 7. API (`/api/v1`)
| Method and path | Purpose |
|---|---|
| POST /transactions/score | Score one transaction |
| GET /alerts?status=open&limit=50 | List alerts |
| GET /alerts/{id} | Alert detail with reasons and card history |
| PATCH /alerts/{id} | Mark confirmed or false alarm |
| GET /stats | Volume, alert rate, latency |
| GET /health | Service and model status |

Example request:
```json
{"trans_id": "t-001", "card_number": "4000000000000000",
 "ts": "2020-06-21T12:14:25", "amount": 842.5,
 "merchant": "example_store", "category": "shopping_net",
 "lat": 36.07, "long": -81.17, "merch_lat": 36.01, "merch_long": -82.04}
```
Response fields: `trans_id`, `probability`, `decision` (approve / review), `reasons`, `model_version`.

**API rules**
- Require an `X-API-Key` header (except `/health`); read the key from the environment.
- A repeated `trans_id` returns the stored result and creates nothing new.
- Use 401 for a bad key, 422 for invalid input, 503 if the model isn't loaded.
- Never log card numbers, including in validation errors.
- Lock per card while scoring, so simultaneous transactions see consistent history.

## 8. Machine learning
**Features** (only transactions before the current one):
- amount, log amount, category, hour, day of week
- count and total spend for the card in the last 1h, 24h, 7d
- amount divided by the card's past average
- distance from home to merchant
- minutes since previous transaction
- new merchant for this card (yes/no)

**Splits:** divide `fraudTrain` by time into train, calibration and threshold-validation parts. Keep `fraudTest` for the final evaluation. Check the date ranges first.

**Models:** Logistic Regression (baseline), Random Forest, XGBoost. Test Isolation Forest as an extra feature and keep it only if it helps.

**Imbalance:** compare no treatment, class weights and SMOTE (training part only).

**Probability and threshold:** calibrate the chosen model, then pick the threshold by cost (missed fraud amount against review cost, with the assumed cost written down).

**Metrics:** PR-AUC, precision, recall, recall at a fixed false-positive rate, calibration curve. Don't rely on accuracy.

## 9. Dashboard pages
1. **Live feed:** recent scores and new alerts, refreshed every few seconds.
2. **Investigator:** alert queue, top reasons, card history, confirm or dismiss.
3. **Performance:** offline metrics, threshold trade-off, latency.

## 10. Roadmap
| Phase | Week | Build | Done when |
|---|---|---|---|
| 0 | 1 | Repo, environment, Postgres in Docker | One command starts the database |
| 1 | 2 | Data exploration and time split | Findings written, no leakage |
| 2 | 3 | Feature code | Tests prove no future data is used |
| 3 | 4 | Models and experiments | Comparison table on validation data |
| 4 | 5 | Calibration, threshold, SHAP, final test | Saved, versioned model |
| 5 | 6 | Database, API, history loader | API tests pass; offline and API features match |
| 6 | 7 | Replay script and dashboard | Alert appears and can be reviewed |
| 7 | 8 | Docker, CI, deployment, README, demo video | A stranger can run it from the README |

Load `fraudTrain` into the database before replaying `fraudTest`, or cards will have no history.

## 11. Resume bullet (fill in only with measured values)
"Built a fraud scoring system (XGBoost, FastAPI, PostgreSQL, Docker) on ___ simulated transactions, reaching PR-AUC ___ and recall ___ at ___% false-positive rate, with ___ ms p95 latency."
