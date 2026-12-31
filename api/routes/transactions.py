import os
import secrets

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.security import APIKeyHeader
from sqlalchemy import select

from api.db import Prediction, Transaction
from api.schemas import ScoreOut, TransactionIn
from api.scoring import score

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_api_key(key: str | None = Depends(api_key_header)) -> None:
    if not key or not secrets.compare_digest(key.encode(), os.environ["API_KEY"].encode()):
        raise HTTPException(401, "Missing or wrong API key")


router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])


@router.post("/transactions/score", response_model=ScoreOut)
def score_transaction(body: TransactionIn, request: Request):
    state = request.app.state
    if state.model is None:
        raise HTTPException(503, "Model is not loaded")
    data = {**body.model_dump(), "card_number": body.card_number.get_secret_value()}
    try:
        with state.engine.begin() as connection:
            return score(connection, data, state.model, state.info)
    except ValueError as error:
        raise HTTPException(409, str(error)) from None


@router.get("/transactions/recent")
def recent(request: Request, limit: int = Query(20, ge=1, le=100)):
    query = (
        select(Transaction.ts, Transaction.amount, Transaction.category,
               Prediction.probability, Prediction.decision)
        .join(Prediction, Prediction.trans_id == Transaction.trans_id)
        .order_by(Prediction.id.desc())
        .limit(limit)
    )
    with request.app.state.engine.connect() as connection:
        return [dict(row) for row in connection.execute(query).mappings()]
