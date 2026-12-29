import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0


def distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance over the Earth's surface (haversine formula)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def basic_features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "amount": df["amount"],
        "log_amount": np.log1p(df["amount"]),
        "category": df["category"],
        "hour": df["ts"].dt.hour,
        "day_of_week": df["ts"].dt.day_of_week,
        "distance_km": distance_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"]),
    }, index=df.index)