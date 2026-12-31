import argparse
import os
import time

import httpx
import pandas as pd
from dotenv import load_dotenv

from src.training.split import DATA_DIR

URL = "http://127.0.0.1:8000/api/v1/transactions/score"
FIELDS = ["merchant", "category", "lat", "long", "merch_lat", "merch_long"]


def to_request(row: pd.Series) -> dict:
    """One CSV row as an API request. The true fraud label is never sent."""
    return {
        "trans_id": row["trans_num"],
        "card_number": str(row["cc_num"]),
        "ts": row["trans_date_trans_time"].isoformat(),
        "amount": float(row["amt"]),
        **{name: row[name] for name in FIELDS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=200, help="how many payments to send")
    parser.add_argument("--start", type=int, default=0, help="payments to skip first")
    parser.add_argument("--delay", type=float, default=0.2, help="seconds between payments")
    args = parser.parse_args()
    load_dotenv()

    data = pd.read_csv(
        DATA_DIR / "fraudTest.csv",
        usecols=["trans_num", "cc_num", "trans_date_trans_time", "amt", "is_fraud", *FIELDS],
        parse_dates=["trans_date_trans_time"],
        skiprows=range(1, args.start + 1),  # row 0 holds the column names
        nrows=args.limit,  # the file is already in time order
    )
    flagged = caught = 0
    with httpx.Client(headers={"X-API-Key": os.environ["API_KEY"]}, timeout=30) as client:
        for number, (_, row) in enumerate(data.iterrows(), start=1):
            response = client.post(URL, json=to_request(row))
            response.raise_for_status()
            result = response.json()
            if result["decision"] == "review":
                flagged += 1
                caught += int(row["is_fraud"])
                print(f"{number}: ALERT ${row['amt']:,.2f} {row['category']} "
                      f"p={result['probability']:.2f}")
            time.sleep(args.delay)

    print(f"Sent {len(data)}, alerts {flagged}, real frauds among alerts {caught}, "
          f"frauds sent {data['is_fraud'].sum()}")
