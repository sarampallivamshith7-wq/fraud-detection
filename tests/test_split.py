import pandas as pd

from src.training.split import TIME_COL, split_by_time


def test_split_is_ordered_and_loses_no_rows():
    df = pd.DataFrame({TIME_COL: pd.to_datetime([
        "2019-12-31 23:59:59",
        "2020-01-01 00:00:00",
        "2020-03-31 23:59:59",
        "2020-04-01 00:00:00",
    ])})

    parts = split_by_time(df)

    assert [len(p) for p in parts.values()] == [1, 2, 1]
    assert sum(len(p) for p in parts.values()) == len(df)
    assert parts["train"][TIME_COL].max() < parts["calibration"][TIME_COL].min()
    assert parts["calibration"][TIME_COL].max() < parts["threshold"][TIME_COL].min()