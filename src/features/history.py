import pandas as pd

WINDOWS = ("1h", "24h", "7D")


def history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Count and spend of each card's earlier transactions in each time window."""
    ordered = df.sort_values("ts", kind="stable")
    parts = []
    for _, card in ordered.groupby("card_hash", sort=False):
        amounts = card.set_index("ts")["amount"]
        columns = {}
        for window in WINDOWS:
            # closed="left" leaves out the current transaction
            past = amounts.rolling(window, closed="left")
            columns[f"count_{window}"] = past.count().fillna(0).to_numpy()
            columns[f"spend_{window}"] = past.sum().fillna(0).to_numpy()
        parts.append(pd.DataFrame(columns, index=card.index))
    return pd.concat(parts).loc[df.index]