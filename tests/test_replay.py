import pandas as pd

from api.schemas import TransactionIn
from scripts.replay import to_request


def test_request_is_valid_and_has_no_fraud_label():
    row = pd.Series({
        "trans_num": "abc", "cc_num": 4000000000000000,
        "trans_date_trans_time": pd.Timestamp("2020-06-21 12:14:25"), "amt": 2.86,
        "merchant": "m", "category": "c", "lat": 33.9, "long": -80.9,
        "merch_lat": 33.9, "merch_long": -81.2, "is_fraud": 1,
    })

    request = to_request(row)

    assert "is_fraud" not in request
    assert TransactionIn(**request).card_number.get_secret_value() == "4000000000000000"
