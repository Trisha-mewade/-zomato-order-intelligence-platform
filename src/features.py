
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Features used for ETA prediction

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction",
    "rating",
    "avg_prep_min",
    "price_tier"
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "promo_used",
    "is_peak",
    "is_value_outlier",
    "cuisine",
    "distance_band"
]

def build_features(df, freq_counts):
    """
    Create ETA regression features.

    Parameters
    ----------
    df : pandas.DataFrame
        Order data.
    freq_counts : dict
        Restaurant frequency counts calculated from training data.

    Returns
    -------
    pandas.DataFrame
        Feature-engineered order data.
    """

    df = df.copy()

    # 1. Join restaurant information
    project_root = Path(__file__).resolve().parent.parent
    restaurants_path = project_root / "data" / "restaurants.csv"
    restaurants = pd.read_csv(restaurants_path)
    
    df = df.merge(
        restaurants,
        on="restaurant_id",
        how="left"
    )

    # 2. Extract hour from order timestamp
    order_time = pd.to_datetime(
        df["order_ts"],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce"
    )

    df["hour"] = order_time.dt.hour

    # 3. Identify peak hours (7 PM to 9 PM)
    df["is_peak"] = df["hour"].between(19, 21).astype(int)

    # 4. Cyclical encoding of hour
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # 5. Frequency encoding of restaurant ID
    df["restaurant_frequency"] = (
        df["restaurant_id"].map(freq_counts).fillna(0)
    )

    # 6. Distance and rain interaction
    rain_indicator = df["weather"].isin(
        ["rain", "heavy_rain"]
    ).astype(int)

    df["distance_rain_interaction"] = (
        df["distance_km"] * rain_indicator
    )

    # 7. Distance bands
    df["distance_band"] = pd.cut(
        df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["Short", "Medium", "Long"]
    )

    return df


def build_preprocessor(numeric_features, categorical_features, linear_model=True):
    """
    Create preprocessing for ETA regression models.

    Linear models use drop='first' to avoid redundant dummy columns.
    Tree models keep all one-hot encoded categories.
    """

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            drop="first" if linear_model else None,
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor

