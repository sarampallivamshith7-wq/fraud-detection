import time

import pandas as pd
from sqlalchemy import Connection, func, insert, select

from api.db import Alert, Prediction, Transaction
from api.security import hash_card
from src.explain import explain
from src.features.build import build_features

COLUMNS = ["card_hash", "ts", "amount", "merchant", "category",
           "lat", "long", "merch_lat", "merch_long"]


def features_for(connection: Connection, transaction: dict) -> pd.DataFrame:
    """Features for one new transaction, using the card's stored history."""
    query = (
        select(*(getattr(Transaction, name) for name in COLUMNS))
        .where(
            Transaction.card_hash == transaction["card_hash"],
            Transaction.ts <= transaction["ts"],
            Transaction.trans_id != transaction["trans_id"],
        )
        .order_by(Transaction.ts)
    )
    rows = [dict(row) for row in connection.execute(query).mappings()]
    rows.append({name: transaction[name] for name in COLUMNS})
    # same function as training; the new transaction is the last row
    return build_features(pd.DataFrame(rows)).tail(1).reset_index(drop=True)


def to_json_value(value):
    """Turn NumPy values into plain ones, and a missing value into None."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def stored_result(connection: Connection, trans_id: str) -> dict | None:
    query = select(Prediction.__table__).where(Prediction.trans_id == trans_id)
    row = connection.execute(query).mappings().first()
    return dict(row) if row else None


def score(connection: Connection, request: dict, model, info: dict) -> dict:
    """Score a new transaction and save it. Must run inside one database transaction."""
    started = time.perf_counter()
    transaction = {name: value for name, value in request.items() if name != "card_number"}
    transaction["card_hash"] = hash_card(request["card_number"])

    # one request at a time per card; released when the database transaction ends
    lock = func.pg_advisory_xact_lock(func.hashtext(transaction["card_hash"]))
    connection.execute(select(lock))

    previous = stored_result(connection, transaction["trans_id"])
    if previous:
        return previous
    if connection.scalar(select(Transaction.trans_id)
                         .where(Transaction.trans_id == transaction["trans_id"])):
        raise ValueError("trans_id is already in the history without a score")

    features = features_for(connection, transaction)
    probability = float(model.predict_proba(features)[0, 1])
    reasons = [{**reason, "value": to_json_value(reason["value"])}
               for reason in explain(model, features)]
    result = {
        "trans_id": transaction["trans_id"],
        "probability": probability,
        "decision": "review" if probability >= info["threshold"] else "approve",
        "reasons": reasons,
        "model_version": info["version"],
    }

    connection.execute(insert(Transaction).values(**transaction))
    latency_ms = (time.perf_counter() - started) * 1000
    prediction_id = connection.execute(
        insert(Prediction).values(**result, latency_ms=latency_ms).returning(Prediction.id)
    ).scalar_one()
    if result["decision"] == "review":
        connection.execute(insert(Alert).values(prediction_id=prediction_id))
    return result
