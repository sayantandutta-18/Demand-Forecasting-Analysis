from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from features import build_features, FEATURE_COLS
from inventory import compute_safety_stock_from_val


def run_batch_forecast(cfg: dict) -> pd.DataFrame:
    """
    Runs batch 28-day forecast and computes suggested weekly order quantities,
    saving results to Parquet for FastAPI and Streamlit consumption.
    """
    parquet_path = Path(cfg["paths"]["processed_parquet"])
    model_path = Path(cfg["paths"]["model_artifact"])
    out_path = Path(cfg["paths"]["batch_output"])

    train_end = cfg["splits"]["train_end_day"]
    fcst_start = cfg["splits"]["forecast_start_day"]
    fcst_end = cfg["splits"]["forecast_end_day"]
    val_start = cfg["splits"]["val_start_day"]
    val_end = cfg["splits"]["val_end_day"]

    inv_cfg = cfg["inventory"]
    lead_time = inv_cfg["lead_time_days"]
    review_period = inv_cfg["review_period_days"]
    cover_days = lead_time + review_period
    s_cost = inv_cfg["shortage_cost"]
    h_cost = inv_cfg["holding_cost"]

    df = pd.read_parquet(parquet_path)
    df["day_num"] = df["d"].str.slice(2).astype("int32")

    # Mask future units as NaN before building features to guarantee zero leakage
    df_masked = df[df["day_num"] <= fcst_end].copy()
    df_masked.loc[df_masked["day_num"] > train_end, "units"] = np.nan

    df_feat = build_features(df_masked)
    artifact = joblib.load(model_path)
    model = artifact["model"]

    # Estimate item-level safety stock from recent validation window
    val_df = df_feat[(df_feat["day_num"] >= val_start) & (df_feat["day_num"] <= val_end)].copy()
    val_df["units"] = df.set_index(["id", "day_num"]).loc[
        pd.MultiIndex.from_frame(val_df[["id", "day_num"]]), "units"
    ].to_numpy()
    val_df["forecast"] = np.clip(model.predict(val_df[FEATURE_COLS]), 0.0, None)
    ss_series = compute_safety_stock_from_val(val_df, "forecast", s_cost, h_cost, cover_days)

    # Predict 28-day horizon
    fcst_df = df_feat[(df_feat["day_num"] >= fcst_start) & (df_feat["day_num"] <= fcst_end)].copy()
    fcst_df["forecast_units"] = np.clip(model.predict(fcst_df[FEATURE_COLS]), 0.0, None)
    fcst_df["horizon_day"] = fcst_df["day_num"] - train_end

    # Compute 9-day cover forecast & suggested order for Week 1 review cycle
    first_cover = fcst_df[fcst_df["horizon_day"] <= cover_days]
    fcst_9d = first_cover.groupby("id", observed=True)["forecast_units"].sum()

    # Use last known day's units as proxy for current stock-on-hand in batch advisory
    last_day = df[df["day_num"] == train_end].set_index("id")["units"]

    order_summary = pd.DataFrame({"fcst_9d_units": fcst_9d}).reset_index()
    order_summary["safety_stock"] = order_summary["id"].map(ss_series).fillna(0.0)
    order_summary["est_stock_on_hand"] = order_summary["id"].map(last_day).fillna(0.0)
    order_summary["target_stock"] = order_summary["fcst_9d_units"] + order_summary["safety_stock"]
    order_summary["suggested_order_units"] = np.ceil(
        np.maximum(0.0, order_summary["target_stock"] - order_summary["est_stock_on_hand"])
    ).astype("int32")

    # Merge order advice onto daily forecast table
    keep_cols = [
        "id", "item_id", "dept_id", "cat_id", "store_id", "d", "day_num", "date",
        "weekday", "sell_price", "snap_CA", "event_name_1", "horizon_day", "forecast_units"
    ]
    out = fcst_df[keep_cols].merge(order_summary, on="id", how="left")

    # Strict output assertions
    assert not out.duplicated(subset=["id", "day_num"]).any(), "Duplicate product-days found!"
    assert (out["forecast_units"] >= 0).all(), "Negative forecasts detected!"
    assert (out["suggested_order_units"] >= 0).all(), "Negative orders detected!"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"Batch predictions saved to {out_path} ({len(out):,} rows, {out['id'].nunique():,} products)")
    return out