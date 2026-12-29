import pandas as pd

from src.features.basic import basic_features
from src.features.history import history_features, previous_features

CSV_COLUMNS = {
    "trans_date_trans_time": "ts",
    "cc_num": "card_hash",
    "amt": "amount",
    "merchant": "merchant",
    "category": "category",
    "lat": "lat",
    "long": "long",
    "merch_lat": "merch_lat",
    "merch_long": "merch_long",
}


def load_transactions(path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        usecols=[*CSV_COLUMNS, "is_fraud"],
        parse_dates=["trans_date_trans_time"],
    )
    return df.rename(columns=CSV_COLUMNS)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [basic_features(df), history_features(df), previous_features(df)],
        axis=1,
    )