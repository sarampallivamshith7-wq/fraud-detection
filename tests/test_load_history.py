import pandas as pd

from api.security import hash_card
from scripts.load_history import COLUMNS, connect, copy_rows, prepare


def test_hash_is_stable_and_depends_on_the_secret():
    assert hash_card("4000", "a") == hash_card("4000", "a")
    assert hash_card("4000", "a") != hash_card("4000", "b")
    assert "4000" not in hash_card("4000", "a")


def test_rows_are_stored_without_the_card_number():
    raw = pd.DataFrame([dict.fromkeys(COLUMNS, 1.0)]).assign(
        trans_num="test-load-1", cc_num=4000000000000000,
        trans_date_trans_time=pd.Timestamp("2019-01-01"), merchant="m", category="c",
    )
    connection = connect()
    try:
        copy_rows(connection, prepare(raw))
        stored = connection.execute(
            "SELECT card_hash FROM transactions WHERE trans_id = 'test-load-1'"
        ).fetchone()[0]
        assert stored == hash_card("4000000000000000")
    finally:
        connection.rollback()  # leave the database as it was
        connection.close()
