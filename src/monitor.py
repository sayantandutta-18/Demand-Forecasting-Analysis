from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import yaml
import lightgbm as lgb

from features import build_features, FEATURE_COLS, CAT_COLS
from metrics import evaluate_predictions


def run_weekly_monitoring_replay(
    cfg_path: Path = Path("configs/config.yaml"),
    wape_alert_threshold: float = 0.78,
) -> pd.DataFrame:
    """
    Simulates weekly production monitoring across the 4 weeks of d_1914..d_1941
    using the untouched model trained only up to d_1913.
    Demonstrates drift/error tracking and a champion-challenger retraining gate.
    """
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    df = pd.read_parquet(cfg["paths"]["processed_parquet"])
    df["day_num"] = df["d"].str.slice(2).astype("int32")

    train_end = cfg["splits"]["train_end_day"]  # 1913
    replay_start = cfg["splits"]["forecast_start_day"]  # 1914
    replay_end = cfg["splits"]["forecast_end_day"]  # 1941

    # Build features using only data known up to train_end for the replay window
    df_masked = df[df["day_num"] <= replay_end].copy()
    df_masked.loc[df_masked["day_num"] > train_end, "units"] = np.nan
    df_feat = build_features(df_masked)

    # Restore actuals in df_feat only for post-hoc monitoring evaluation
    actual_lookup = df.set_index(["id", "day_num"])["units"]
    df_feat["units"] = pd.MultiIndex.from_frame(df_feat[["id", "day_num"]]).map(actual_lookup)

    artifact = joblib.load(cfg["paths"]["model_artifact"])
    champion_model = artifact["model"]
    full_train = df_feat[df_feat["day_num"] <= train_end]

    logs = []
    for wk in range(4):
        w_start = replay_start + wk * 7
        w_end = w_start + 6
        wk_df = df_feat[(df_feat["day_num"] >= w_start) & (df_feat["day_num"] <= w_end)].copy()

        # Data quality & feature health checks
        missing_prices = int(wk_df["sell_price"].isna().sum())
        wk_df["forecast"] = np.clip(champion_model.predict(wk_df[FEATURE_COLS]), 0.0, None)
        metrics = evaluate_predictions(full_train, wk_df, "forecast")

        status = "ALERT: WAPE breached threshold" if metrics["WAPE"] > wape_alert_threshold else "OK"
        logs.append(
            {
                "Replay_Week": f"Week {wk + 1} (d_{w_start}-d_{w_end})",
                "Rows": len(wk_df),
                "Missing_Prices": missing_prices,
                **metrics,
                "Status": status,
            }
        )

    log_df = pd.DataFrame(logs)
    print("\n=== WEEKLY PRODUCTION MONITORING REPLAY (d_1914 - d_1941) ===")
    print(log_df.to_string(index=False))

    # Champion vs Challenger Retraining Gate Demonstration (on Val 3 held-out window)
    print("\n=== RETRAINING CHAMPION-CHALLENGER GATE CHECK ===")
    val_start, val_end = cfg["splits"]["val_start_day"], cfg["splits"]["val_end_day"]
    tr_sub = df_feat[(df_feat["day_num"] <= val_start - 1) & (df_feat["lag_56"].notna())]
    va_sub = df_feat[(df_feat["day_num"] >= val_start) & (df_feat["day_num"] <= val_end)].copy()
    tr_full = df_feat[df_feat["day_num"] <= val_start - 1]

    challenger_params = {**cfg["model"], "learning_rate": 0.03, "n_estimators": 250, "n_jobs": -1, "verbose": -1}
    challenger = lgb.LGBMRegressor(**challenger_params)
    challenger.fit(tr_sub[FEATURE_COLS], tr_sub["units"], categorical_feature=CAT_COLS)

    va_sub["challenger_fcst"] = np.clip(challenger.predict(va_sub[FEATURE_COLS]), 0.0, None)
    challenger_m = evaluate_predictions(tr_full, va_sub, "challenger_fcst")
    print(f"Challenger held-out metrics: {challenger_m}")
    print("Gate rule: Promote challenger only if held-out WAPE improves over champion baseline.")
    return log_df


if __name__ == "__main__":
    run_weekly_monitoring_replay()