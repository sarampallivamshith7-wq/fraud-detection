import pandas as pd
import psycopg

from api.db import database_url
from api.security import hash_card
from src.training.split import DATA_DIR

# CSV column -> database column
COLUMNS = {
    "trans_num": "trans_id",
    "cc_num": "card_hash",
    "trans_date_trans_time": "ts",
    "amt": "amount",
    "merchant": "merchant",
    "category": "category",
    "lat": "lat",
    "long": "long",
    "merch_lat": "merch_lat",
    "merch_long": "merch_long",
}


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename and order the columns, and hash each card number."""
    rows = raw.rename(columns=COLUMNS)[list(COLUMNS.values())]
    hashes = {card: hash_card(card) for card in rows["card_hash"].unique()}
    return rows.assign(card_hash=rows["card_hash"].map(hashes))


def copy_rows(connection: psycopg.Connection, rows: pd.DataFrame) -> None:
    names = ", ".join(rows.columns)
    with connection.cursor().copy(f"COPY transactions ({names}) FROM STDIN") as copy:
        for row in rows.itertuples(index=False, name=None):
            copy.write_row(row)


def connect() -> psycopg.Connection:
    url = database_url().set(drivername="postgresql")
    return psycopg.connect(url.render_as_string(hide_password=False))


if __name__ == "__main__":
    raw = pd.read_csv(
        DATA_DIR / "fraudTrain.csv",
        usecols=list(COLUMNS),
        parse_dates=["trans_date_trans_time"],
    )
    with connect() as connection:
        if connection.execute("SELECT 1 FROM transactions LIMIT 1").fetchone():
            raise SystemExit("The table already has rows, so nothing was loaded.")
        copy_rows(connection, prepare(raw))
        total = connection.execute("SELECT count(*) FROM transactions").fetchone()[0]
    print(f"Loaded {total:,} transactions")
