from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TIME_COL = "trans_date_trans_time"


def summarise(name: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    df = pd.read_csv(
        DATA_DIR / name,
        usecols=[TIME_COL, "is_fraud"],
        parse_dates=[TIME_COL],
    )
    start, end = df[TIME_COL].min(), df[TIME_COL].max()
    print(f"{name}: {len(df):,} rows, {start} to {end}, fraud {df['is_fraud'].mean():.3%}")
    return start, end


if __name__ == "__main__":
    _, train_end = summarise("fraudTrain.csv")
    test_start, _ = summarise("fraudTest.csv")
    print("Test starts after train ends:", test_start > train_end)