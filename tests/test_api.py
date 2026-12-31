import os

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, func, select

from api.db import Alert, Prediction, Transaction
from api.main import app
from src.features.build import build_features
from src.training.boost import make_model
from src.training.calibrate import calibrate

REQUEST = {
    "trans_id": "test-api-1", "card_number": "4000000000000000",
    "ts": "2020-06-21T12:14:25", "amount": 842.5, "merchant": "example_store",
    "category": "shopping_net", "lat": 36.07, "long": -81.17,
    "merch_lat": 36.01, "merch_long": -82.04,
}


def tiny_model():
    rng = np.random.default_rng(0)
    n = 300
    data = pd.DataFrame({
        "ts": pd.date_range("2019-01-01", periods=n, freq="5h"),
        "card_hash": rng.integers(0, 5, n).astype(str),
        "amount": rng.random(n) * 1000, "merchant": "m", "category": "shopping_net",
        "lat": 36.0, "long": -81.0, "merch_lat": 36.0, "merch_long": -82.0,
    })
    features, labels = build_features(data), (data["amount"] > 700).astype(int)
    return calibrate(make_model().fit(features, labels), features, labels, "sigmoid")


def remove_test_rows():
    ids = select(Prediction.id).where(Prediction.trans_id.like("test-api-%"))
    with app.state.engine.begin() as connection:
        connection.execute(delete(Alert).where(Alert.prediction_id.in_(ids)))
        connection.execute(delete(Prediction).where(Prediction.trans_id.like("test-api-%")))
        connection.execute(delete(Transaction).where(Transaction.trans_id.like("test-api-%")))


@pytest.fixture
def client():
    app.state.model = tiny_model()
    app.state.info = {"version": "test", "threshold": 0.5}
    remove_test_rows()
    yield TestClient(app, headers={"X-API-Key": os.environ["API_KEY"]})
    remove_test_rows()
    app.state.model = app.state.info = None


def test_score_is_saved_once(client):
    first = client.post("/api/v1/transactions/score", json=REQUEST)
    second = client.post("/api/v1/transactions/score", json=REQUEST)

    assert first.status_code == 200
    assert first.json()["decision"] == "review"
    assert second.json() == first.json()
    with app.state.engine.connect() as connection:
        for table in (Prediction, Alert):
            count = select(func.count()).select_from(table)
            if table is Prediction:
                count = count.where(Prediction.trans_id == "test-api-1")
            else:
                count = count.join(Prediction).where(Prediction.trans_id == "test-api-1")
            assert connection.scalar(count) == 1


def test_wrong_key_is_rejected(client):
    response = client.post("/api/v1/transactions/score", json=REQUEST,
                           headers={"X-API-Key": "wrong"})

    assert response.status_code == 401


def test_invalid_input_does_not_echo_the_card_number(client):
    response = client.post("/api/v1/transactions/score", json={**REQUEST, "amount": -1})

    assert response.status_code == 422
    assert REQUEST["card_number"] not in response.text


def test_missing_model_gives_503(client):
    app.state.model = None

    response = client.post("/api/v1/transactions/score", json=REQUEST)

    assert response.status_code == 503


def test_investigator_can_review_an_alert(client):
    client.post("/api/v1/transactions/score", json=REQUEST)
    open_alerts = client.get("/api/v1/alerts?limit=200").json()
    alert = next(a for a in open_alerts if a["trans_id"] == "test-api-1")
    url = f"/api/v1/alerts/{alert['id']}"

    detail = client.get(url).json()
    reviewed = client.patch(url, json={"status": "confirmed", "note": "test"})

    assert "card_hash" not in detail
    assert detail["history"] == []
    assert reviewed.json()["status"] == "confirmed"
    assert client.get(url).json()["reviewed_at"] is not None


def test_unknown_alert_and_status(client):
    assert client.get("/api/v1/alerts/999999999").status_code == 404
    assert client.patch("/api/v1/alerts/1", json={"status": "open"}).status_code == 422
    assert client.get("/api/v1/stats").status_code == 200


def test_recent_lists_the_latest_score(client):
    client.post("/api/v1/transactions/score", json=REQUEST)

    latest = client.get("/api/v1/transactions/recent?limit=1").json()[0]

    assert latest["amount"] == REQUEST["amount"]
    assert latest["decision"] == "review"
