from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import build_features, FEATURE_COLS, CAT_COLS
from metrics import evaluate_predictions
from baselines import SPLITS


def train_and_eval_lgbm(
    df_feat: pd.DataFrame,
    objective: str = "regression",
    tweedie_variance_power: float = 1.1,
) -> pd.DataFrame:
    results = []
    model_label = f"LGBM_{objective}" if objective != "tweedie" else f"LGBM_tweedie_{tweedie_variance_power}"

    params = {
        "objective": objective,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_estimators": 600,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    if objective == "tweedie":
        params["tweedie_variance_power"] = tweedie_variance_power

    for split_name, train_end, val_start, val_end in SPLITS:
        # Drop early warm-up rows where lag_56 is NaN
        train_df = df_feat[(df_feat["day_num"] <= train_end) & (df_feat["lag_56"].notna())]
        eval_df = df_feat[(df_feat["day_num"] >= val_start) & (df_feat["day_num"] <= val_end)].copy()

        X_train, y_train = train_df[FEATURE_COLS], train_df["units"]
        X_val, y_val = eval_df[FEATURE_COLS], eval_df["units"]

        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            categorical_feature=CAT_COLS,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )

        # Clip negative predictions to 0
        eval_df["forecast"] = np.clip(model.predict(X_val), 0.0, None)

        # Evaluate against full raw training history up to train_end for accurate RMSSE scale
        full_train = df_feat[df_feat["day_num"] <= train_end]
        metrics = evaluate_predictions(full_train, eval_df, "forecast")
        results.append(
            {
                "Split": split_name,
                "Model": model_label,
                "Best_Iter": model.best_iteration_,
                **metrics,
            }
        )
        print(f"  {split_name} | {model_label} -> {metrics} (iter={model.best_iteration_})")

    return pd.DataFrame(results)


def run_week4_experiment(parquet_path: Path = Path("data/processed/ca1.parquet")) -> None:
    print("Loading ca1.parquet and building leak-free features...")
    df = pd.read_parquet(parquet_path)
    df["day_num"] = df["d"].str.slice(2).astype("int32")
    df_feat = build_features(df)

    print("\n1/2 Training Default LightGBM (L2 regression)...")
    res_l2 = train_and_eval_lgbm(df_feat, objective="regression")

    print("\n2/2 Training Tweedie LightGBM (power=1.1)...")
    res_tw = train_and_eval_lgbm(df_feat, objective="tweedie", tweedie_variance_power=1.1)

    summary = pd.concat([res_l2, res_tw], ignore_index=True)
    print("\n=== Week 4 LightGBM Validation Summary ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run_week4_experiment()