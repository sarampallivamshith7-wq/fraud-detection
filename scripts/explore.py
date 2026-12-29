import pandas as pd

from src.training.split import DATA_DIR, TIME_COL, split_by_time

data = pd.read_csv(
    DATA_DIR / "fraudTrain.csv",
    usecols=[TIME_COL, "is_fraud", "amt", "category"],
    parse_dates=[TIME_COL],
)
train = split_by_time(data)["train"]

print("Amount by class (0 = genuine, 1 = fraud)")
print(train.groupby("is_fraud")["amt"].describe().round(2))

print("\nFraud rate (%) by hour of day")
by_hour = train.groupby(train[TIME_COL].dt.hour)["is_fraud"].mean()
print((by_hour * 100).round(3).to_string())

print("\nFraud rate (%) by category")
by_category = train.groupby("category")["is_fraud"].mean().sort_values(ascending=False)
print((by_category * 100).round(3).to_string())