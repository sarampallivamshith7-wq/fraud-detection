import pandas as pd
from sqlalchemy import Connection, select

from api.db import Transaction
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
