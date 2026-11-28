from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from features import build_features, FEATURE_COLS
from baselines import predict_moving_avg_28


def compute_safety_stock_from_val(
    df_val: pd.DataFrame,
    forecast_col: str,
    shortage_cost: float = 5.0,
    holding_cost: float = 1.0,
    cover_days: int = 9,
) -> pd.Series:
    """
    Estimates per-item safety stock from validation 9-day cumulative error (actual - forecast)
    using the critical fractile: shortage_cost / (shortage_cost + holding_cost).
    """
    target_quantile = shortage_cost / (shortage_cost + holding_cost)
    df_s = df_val.sort_values(["id", "day_num"]).copy()
    df_s["err"] = df_s["units"] - df_s[forecast_col]

    # Rolling 9-day error sum within validation window
    err_9d = (
        df_s.groupby("id", observed=True)["err"]
        .transform(lambda s: s.rolling(cover_days, min_periods=cover_days).sum())
        .dropna()
    )
    err_df = pd.DataFrame({"id": df_s.loc[err_9d.index, "id"], "err_9d": err_9d})
    ss = err_df.groupby("id", observed=True)["err_9d"].quantile(target_quantile).clip(lower=0.0)
    return ss


def simulate_weekly_ordering(
    sim_df: pd.DataFrame,
    forecast_col: str,
    safety_stock: pd.Series,
    shortage_cost: float = 5.0,
    holding_cost: float = 1.0,
    lead_time: int = 2,
    review_period: int = 7,
) -> dict:
    """
    Simulates weekly review ordering over a 28-day horizon (4 weekly order cycles).
    Assumes initial stock on hand equals the first 9-day expected demand so day-1 starts balanced.
    """
    cover_days = lead_time + review_period  # 9 days
    sim_df = sim_df.sort_values(["id", "day_num"]).copy()
    days = sorted(sim_df["day_num"].unique())
    start_day = days[0]

    items = sim_df["id"].unique()
    ss_map = safety_stock.reindex(items).fillna(0.0).to_dict()

    # Pre-index daily actuals and forecasts for fast simulation
    actual_piv = sim_df.pivot(index="id", columns="day_num", values="units").reindex(items).fillna(0.0)
    fcst_piv = sim_df.pivot(index="id", columns="day_num", values=forecast_col).reindex(items).fillna(0.0)

    # Initialize stock on hand to cover initial 2-day lead time + safety stock
    init_cols = days[:lead_time]
    on_hand = actual_piv[init_cols].sum(axis=1).to_numpy(dtype=np.float64) + np.array([ss_map[i] for i in items])
    ss_vec = np.array([ss_map[i] for i in items], dtype=np.float64)

    # Pipeline orders arriving on a given day_num: dict[arrival_day -> np.ndarray]
    pipeline: dict[int, np.ndarray] = {}

    total_shortage = 0.0
    total_holding_days = 0.0
    total_ordered = 0.0

    for idx, d in enumerate(days):
        # 1. Receive any arriving order at start of day
        if d in pipeline:
            on_hand += pipeline.pop(d)

        # 2. Place weekly order every 7 days (days 0, 7, 14, 21)
        if idx % review_period == 0:
            cover_slice = days[idx : min(idx + cover_days, len(days))]
            # Scale up if near end of horizon so cover_days window stays 9 days
            scale = cover_days / len(cover_slice)
            fcst_9d = fcst_piv[cover_slice].sum(axis=1).to_numpy(dtype=np.float64) * scale
            on_order = sum(pipeline.values()) if pipeline else np.zeros_like(on_hand)

            target_stock = fcst_9d + ss_vec
            order_qty = np.ceil(np.maximum(0.0, target_stock - on_hand - on_order))
            total_ordered += float(order_qty.sum())

            arrival_day = d + lead_time
            pipeline[arrival_day] = pipeline.get(arrival_day, np.zeros_like(on_hand)) + order_qty

        # 3. Fulfill daily demand
        demand = actual_piv[d].to_numpy(dtype=np.float64)
        sold = np.minimum(on_hand, demand)
        shortage = demand - sold
        on_hand -= sold

        total_shortage += float(shortage.sum())
        total_holding_days += float(on_hand.sum())

    # Convert daily holding cost to comparable period rate (holding_cost per 9-day period -> / 9 per day)
    daily_holding_rate = holding_cost / cover_days
    cost_shortage = total_shortage * shortage_cost
    cost_holding = total_holding_days * daily_holding_rate
    total_cost = cost_shortage + cost_holding

    return {
        "Shortage_Units": round(total_shortage, 1),
        "Ending_Leftover_Units": round(float(on_hand.sum()), 1),
        "Total_Ordered_Units": round(total_ordered, 1),
        "Shortage_Cost": round(cost_shortage, 2),
        "Holding_Cost": round(cost_holding, 2),
        "Total_Simulated_Cost": round(total_cost, 2),
    }


def run_week6_simulation(
    parquet_path: Path = Path("data/processed/ca1.parquet"),
    model_path: Path = Path("models/lgbm_ca1.joblib"),
) -> None:
    print("Loading data and saved Tweedie LightGBM model...")
    df = pd.read_parquet(parquet_path)
    df["day_num"] = df["d"].str.slice(2).astype("int32")
    df_feat = build_features(df)

    artifact = joblib.load(model_path)
    model = artifact["model"]

    # Step 1: Estimate safety stock on Validation 3 (d_1886 - d_1913)
    val_df = df_feat[(df_feat["day_num"] >= 1886) & (df_feat["day_num"] <= 1913)].copy()
    val_train = df_feat[df_feat["day_num"] <= 1885]
    val_df["lgbm_fcst"] = np.clip(model.predict(val_df[FEATURE_COLS]), 0.0, None)
    val_df["ma28_fcst"] = predict_moving_avg_28(val_train, val_df, 1885)

    # Step 2: Run simulated ordering on Final Test period (d_1914 - d_1941)
    test_df = df_feat[(df_feat["day_num"] >= 1914) & (df_feat["day_num"] <= 1941)].copy()
    test_train = df_feat[df_feat["day_num"] <= 1913]
    test_df["lgbm_fcst"] = np.clip(model.predict(test_df[FEATURE_COLS]), 0.0, None)
    test_df["ma28_fcst"] = predict_moving_avg_28(test_train, test_df, 1913)

    # Test across multiple cost ratios (sensitivity analysis)
    scenarios = [
        ("Balanced (Shortage=3, Holding=1)", 3.0, 1.0, 2),
        ("Base Case (Shortage=5, Holding=1)", 5.0, 1.0, 2),
        ("High Stockout Penalty (Shortage=10, Holding=1)", 10.0, 1.0, 2),
        ("Longer Lead Time (Shortage=5, Holding=1, LT=4d)", 5.0, 1.0, 4),
    ]

    rows = []
    for label, s_cost, h_cost, lt in scenarios:
        cover = lt + 7
        ss_lgbm = compute_safety_stock_from_val(val_df, "lgbm_fcst", s_cost, h_cost, cover)
        ss_ma28 = compute_safety_stock_from_val(val_df, "ma28_fcst", s_cost, h_cost, cover)

        res_lgbm = simulate_weekly_ordering(test_df, "lgbm_fcst", ss_lgbm, s_cost, h_cost, lt, 7)
        res_ma28 = simulate_weekly_ordering(test_df, "ma28_fcst", ss_ma28, s_cost, h_cost, lt, 7)

        rows.append({"Scenario": label, "Policy": "Moving_Avg_28", **res_ma28})
        rows.append({"Scenario": label, "Policy": "Tweedie_LGBM", **res_lgbm})

    out_df = pd.DataFrame(rows)
    print("\n=== SIMULATED INVENTORY ORDERING RESULTS (d_1914 - d_1941) ===")
    print("Note: All results are simulated (ignores spoilage, pack sizes, and shelf limits).")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    run_week6_simulation()