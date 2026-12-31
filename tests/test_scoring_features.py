import pandas as pd
from sqlalchemy import create_engine, insert

from api.db import Transaction, database_url
from api.scoring import features_for
from src.features.build import build_features


def make_transaction(number: int, ts: str, amount: float, merchant: str) -> dict:
    return {
        "trans_id": f"test-parity-{number}", "card_hash": "test-card",
        "ts": pd.Timestamp(ts).to_pydatetime(), "amount": amount,
        "merchant": merchant, "category": "travel",
        "lat": 10.0, "long": 20.0, "merch_lat": 10.5, "merch_long": 20.5,
    }


def test_api_features_match_training_features():
    rows = [
        make_transaction(1, "2019-01-01 10:00", 20, "a"),
        make_transaction(2, "2019-01-03 09:00", 30, "b"),
        make_transaction(3, "2019-01-03 09:30", 500, "a"),
        make_transaction(4, "2019-01-04 09:00", 40, "c"),  # in the future
    ]
    offline = build_features(pd.DataFrame(rows)).iloc[[2]].reset_index(drop=True)

    with create_engine(database_url()).connect() as connection:
        connection.execute(insert(Transaction), rows)
        online = features_for(connection, rows[2])
        connection.rollback()

    pd.testing.assert_frame_equal(online, offline, check_dtype=False)
