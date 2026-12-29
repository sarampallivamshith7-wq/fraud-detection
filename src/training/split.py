from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TIME_COL = "trans_date_trans_time"
CALIBRATION_START = pd.Timestamp("2020-01-01")
THRESHOLD_START = pd.Timestamp("2020-04-01")


def split_by_time(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ts = df[TIME_COL]
    return {
        "train": df[ts < CALIBRATION_START],
        "calibration": df[(ts >= CALIBRATION_START) & (ts < THRESHOLD_START)],
        "threshold": df[ts >= THRESHOLD_START],
    }


if __name__ == "__main__":
    data = pd.read_csv(
        DATA_DIR / "fraudTrain.csv",
        usecols=[TIME_COL, "is_fraud"],
        parse_dates=[TIME_COL],
    )
    for name, part in split_by_time(data).items():
        print(f"{name}: {len(part):,} rows, {part['is_fraud'].sum():,} frauds, "
              f"rate {part['is_fraud'].mean():.3%}")