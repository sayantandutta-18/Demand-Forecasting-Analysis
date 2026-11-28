import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import build_features, FEATURE_COLS


def _make_dummy_series(n_days: int = 90) -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "id": ["FOODS_1_001_CA_1"] * n_days,
            "item_id": ["FOODS_1_001"] * n_days,
            "dept_id": ["FOODS_1"] * n_days,
            "cat_id": ["FOODS"] * n_days,
            "store_id": ["CA_1"] * n_days,
            "state_id": ["CA"] * n_days,
            "day_num": np.arange(1, n_days + 1, dtype="int32"),
            "date": dates,
            "wday": ((dates.dayofweek + 2) % 7 + 1).astype("int8"),
            "month": dates.month.astype("int8"),
            "snap_CA": np.zeros(n_days, dtype="int8"),
            "event_name_1": [None] * n_days,
            "event_type_1": [None] * n_days,
            "sell_price": np.full(n_days, 2.5, dtype="float32"),
            "units": np.arange(1, n_days + 1, dtype="float32"),
        }
    )


def test_no_future_sales_leakage_in_28d_horizon():
    """Altering sales in the 28-day forecast window (days 63..90) must NOT change any feature in days 63..90."""
    df_orig = _make_dummy_series(90)
    df_perturbed = df_orig.copy()
    # Corrupt future sales inside the 28-day forecast horizon (day_num > 62)
    df_perturbed.loc[df_perturbed["day_num"] > 62, "units"] = 99999.0

    feat_orig = build_features(df_orig)
    feat_pert = build_features(df_perturbed)

    horizon_mask = feat_orig["day_num"] > 62
    for col in FEATURE_COLS:
        s1 = feat_orig.loc[horizon_mask, col].reset_index(drop=True)
        s2 = feat_pert.loc[horizon_mask, col].reset_index(drop=True)
        pd.testing.assert_series_equal(s1, s2, obj=f"Leakage detected in {col}")