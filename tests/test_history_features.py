import pandas as pd

from src.features.history import history_features, previous_features


def make_transactions():
    return pd.DataFrame({
        "card_hash": ["a", "a", "a", "b"],
        "ts": pd.to_datetime([
            "2019-01-01 10:00", "2019-01-01 10:30",
            "2019-01-01 10:45", "2019-01-01 10:15",
        ]),
        "amount": [20.0, 30.0, 500.0, 999.0],
        "merchant": ["shop", "shop", "jeweller", "shop"],
    })


def test_only_earlier_transactions_of_the_same_card_count():
    result = history_features(make_transactions())

    assert result["spend_1h"].tolist() == [0, 20, 50, 0]
    assert result["count_1h"].tolist() == [0, 1, 2, 0]


def test_future_transactions_do_not_change_earlier_features():
    df = make_transactions()

    full = history_features(df)
    without_future = history_features(df.drop(index=2))

    pd.testing.assert_frame_equal(full.drop(index=2), without_future)




def test_previous_features():
    result = previous_features(make_transactions())

    assert result["amount_to_average"].tolist()[1:3] == [1.5, 20.0]
    assert result["minutes_since_previous"].tolist()[1:3] == [30, 15]
    assert result["new_merchant"].tolist() == [1, 0, 1, 1]
    # A card's first transaction has no past to compare with
    assert result["amount_to_average"].isna().tolist() == [True, False, False, True]


def test_future_transactions_do_not_change_previous_features():
    df = make_transactions()

    full = previous_features(df)
    without_future = previous_features(df.drop(index=2))

    pd.testing.assert_frame_equal(full.drop(index=2), without_future)