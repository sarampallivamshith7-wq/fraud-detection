import pandas as pd
from sqlalchemy import create_engine

from api.db import database_url
from api.scoring import features_for
from api.security import hash_card
from src.features.build import build_features, load_transactions
from src.training.split import DATA_DIR

data = load_transactions(DATA_DIR / "fraudTrain.csv")
offline = build_features(data)
# the CSV has no trans_id in data, so read it separately (same row order)
data["trans_id"] = pd.read_csv(DATA_DIR / "fraudTrain.csv", usecols=["trans_num"])["trans_num"]

sample = data.sample(200, random_state=42)
different = 0
with create_engine(database_url()).connect() as connection:
    for index, row in sample.iterrows():
        transaction = {**row.to_dict(), "card_hash": hash_card(row["card_hash"])}
        online = features_for(connection, transaction)
        try:
            pd.testing.assert_frame_equal(
                online, offline.loc[[index]].reset_index(drop=True), check_dtype=False)
        except AssertionError as error:
            different += 1
            if different == 1:
                print(error)

print(f"Checked {len(sample)} transactions, {different} with different features")
