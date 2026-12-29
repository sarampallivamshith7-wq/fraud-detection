import pandas as pd
import pytest

from src.features.basic import basic_features


def test_basic_features():
    df = pd.DataFrame({
        "ts": pd.to_datetime(["2019-01-01 23:30:00"]),
        "amount": [100.0],
        "category": ["travel"],
        "lat": [0.0], "long": [0.0],
        "merch_lat": [1.0], "merch_long": [0.0],
    })

    row = basic_features(df).iloc[0]

    assert row["hour"] == 23
    assert row["day_of_week"] == 1  # Tuesday (Monday is 0)
    assert row["log_amount"] == pytest.approx(4.6151, abs=0.001)
    assert row["distance_km"] == pytest.approx(111.19, abs=0.1)