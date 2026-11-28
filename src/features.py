import numpy as np
import pandas as pd

FEATURE_COLS = [
    # Identity
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    # Calendar
    "wday",
    "month",
    "snap_CA",
    "event_name_1",
    "event_type_1",
    # Price
    "sell_price",
    "price_change_1w",
    "price_ratio_to_hist",
    # Safe Lags (>= 28 days old)
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_56",
    # Safe Rolling stats (shifted by 28 days first)
    "roll_mean_7_shift28",
    "roll_std_7_shift28",
    "roll_mean_28_shift28",
    "roll_std_28_shift28",
]

CAT_COLS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "event_name_1",
    "event_type_1",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds leak-free features for a 28-day direct multi-step forecast.
    Every target-derived feature uses at least a 28-day shift so rows
    up to train_end + 28 never touch unknown future sales.
    """
    out = df.sort_values(["id", "day_num"]).copy()
    grp = out.groupby("id", observed=True)["units"]

    # 1. Sales Lags (>= 28 days)
    for lag in (28, 35, 42, 56):
        out[f"lag_{lag}"] = grp.shift(lag).astype("float32")

    # 2. Rolling features on 28-day shifted series (zero leakage)
    shifted_28 = grp.shift(28)
    shifted_grp = shifted_28.groupby(out["id"], observed=True)

    out["roll_mean_7_shift28"] = (
        shifted_grp.transform(lambda s: s.rolling(7, min_periods=1).mean()).astype("float32")
    )
    out["roll_std_7_shift28"] = (
        shifted_grp.transform(lambda s: s.rolling(7, min_periods=2).std()).astype("float32")
    )
    out["roll_mean_28_shift28"] = (
        shifted_grp.transform(lambda s: s.rolling(28, min_periods=1).mean()).astype("float32")
    )
    out["roll_std_28_shift28"] = (
        shifted_grp.transform(lambda s: s.rolling(28, min_periods=2).std()).astype("float32")
    )

    # 3. Price features (prices are planned/known ahead)
    price_grp = out.groupby("id", observed=True)["sell_price"]
    prev_price = price_grp.shift(7)
    out["price_change_1w"] = ((out["sell_price"] - prev_price) / prev_price).fillna(0.0).astype("float32")

    hist_mean_price = price_grp.transform(lambda s: s.expanding(min_periods=1).mean())
    out["price_ratio_to_hist"] = (out["sell_price"] / hist_mean_price).fillna(1.0).astype("float32")

    # 4. Clean categorical dtypes for LightGBM
    for col in CAT_COLS:
        out[col] = out[col].astype(str).fillna("MISSING").astype("category")

    out["wday"] = out["wday"].astype("int8")
    out["month"] = out["month"].astype("int8")
    out["snap_CA"] = out["snap_CA"].astype("int8")

    return out