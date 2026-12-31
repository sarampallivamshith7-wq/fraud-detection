from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func, select, update

from api.db import Alert, Prediction, Transaction
from api.routes.transactions import require_api_key
from api.schemas import AlertReview

router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])

ALERT_QUERY = (
    select(
        Alert.id, Alert.status, Alert.note, Alert.reviewed_at,
        Prediction.probability, Prediction.reasons, Prediction.model_version,
        Transaction.trans_id, Transaction.ts, Transaction.amount,
        Transaction.merchant, Transaction.category, Transaction.card_hash,
    )
    .join(Prediction, Alert.prediction_id == Prediction.id)
    .join(Transaction, Prediction.trans_id == Transaction.trans_id)
)


def public(row) -> dict:
    """An alert as the API returns it, without the card hash."""
    return {name: value for name, value in row.items() if name != "card_hash"}


@router.get("/alerts")
def list_alerts(
    request: Request,
    status: Literal["open", "confirmed", "false_alarm"] = "open",
    limit: int = Query(50, ge=1, le=200),
):
    query = ALERT_QUERY.where(Alert.status == status).order_by(Alert.id.desc()).limit(limit)
    with request.app.state.engine.connect() as connection:
        return [public(row) for row in connection.execute(query).mappings()]


@router.get("/alerts/{alert_id}")
def alert_detail(alert_id: int, request: Request):
    with request.app.state.engine.connect() as connection:
        alert = connection.execute(ALERT_QUERY.where(Alert.id == alert_id)).mappings().first()
        if not alert:
            raise HTTPException(404, "Alert not found")
        history = (
            select(Transaction.ts, Transaction.amount, Transaction.merchant, Transaction.category)
            .where(Transaction.card_hash == alert["card_hash"], Transaction.ts < alert["ts"])
            .order_by(Transaction.ts.desc())
            .limit(20)
        )
        rows = connection.execute(history).mappings()
        return {**public(alert), "history": [dict(row) for row in rows]}


@router.patch("/alerts/{alert_id}")
def review_alert(alert_id: int, body: AlertReview, request: Request):
    change = (
        update(Alert)
        .where(Alert.id == alert_id)
        .values(status=body.status, note=body.note, reviewed_at=func.now())
        .returning(Alert.id, Alert.status, Alert.note, Alert.reviewed_at)
    )
    with request.app.state.engine.begin() as connection:
        row = connection.execute(change).mappings().first()
    if not row:
        raise HTTPException(404, "Alert not found")
    return dict(row)


@router.get("/stats")
def stats(request: Request):
    p95 = func.percentile_cont(0.95).within_group(Prediction.latency_ms)
    with request.app.state.engine.connect() as connection:
        scored, average, slowest = connection.execute(
            select(func.count(), func.avg(Prediction.latency_ms), p95)
        ).one()
        alerts = connection.scalar(select(func.count()).select_from(Alert))
    return {
        "scored": scored,
        "alerts": alerts,
        "alert_rate": alerts / scored if scored else 0.0,
        "latency_ms_average": average,
        "latency_ms_p95": slowest,
    }
