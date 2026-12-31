from sqlalchemy import create_engine, inspect

from api.db import database_url


def test_migration_created_the_tables_and_index():
    inspector = inspect(create_engine(database_url()))

    assert {"transactions", "predictions", "alerts"} <= set(inspector.get_table_names())
    indexes = inspector.get_indexes("transactions")
    assert ["card_hash", "ts"] in [index["column_names"] for index in indexes]
