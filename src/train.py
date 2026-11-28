from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from features import build_features, FEATURE_COLS, CAT_COLS
from metrics import evaluate_predictions
from baselines import SPLITS, predict_naive_weekly, predict_moving_avg_28

FINAL_TEST_SPLIT = ("Final Test", 1913, 1914, 1941)


def fit_predict_split(
    df_feat: pd.DataFrame,
    train_end: int,
    eval_start: int,
    eval_end: int,
    params: dict,
) -> tuple[lgb.LGBMRegressor, pd.DataFrame]:
    train_df = df_feat[(df_feat["day_num"] <= train_end) & (df_feat["lag_56"].notna())]
    eval_df = df_feat[(df_feat["day_num"] >= eval_start) & (df_feat["day_num"] <= eval_end)].copy()

    model = lgb.LGBMRegressor(**params)
    model.fit(
        train_df[FEATURE_COLS],
        train_df["units"],
        eval_set=[(eval_df[FEATURE_COLS], eval_df["units"])],
        categorical_feature=CAT_COLS,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    eval_df["forecast"] = np.clip(model.predict(eval_df[FEATURE_COLS]), 0.0, None)
    return model, eval_df


def run_week5_pipeline(
    parquet_path: Path = Path("data/processed/ca1.parquet"),
    model_out: Path = Path("models/lgbm_ca1.joblib"),
) -> None:
    print("1/4 Loading data and building upgraded leak-free features...")
    df = pd.read_parquet(parquet_path)
    df["day_num"] = df["d"].str.slice(2).astype("int32")
    df_feat = build_features(df)

    # Candidate Tweedie configurations to tune on validation splits
    candidates = {
        "Tweedie_p1.1_L127": {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "learning_rate": 0.04,
            "num_leaves": 127,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 1.0,
            "n_estimators": 800,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        },
        "Tweedie_p1.2_L127": {
            "objective": "tweedie",
            "tweedie_variance_power": 1.2,
            "learning_rate": 0.04,
            "num_leaves": 127,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.7,
            "reg_alpha": 1.0,
            "reg_lambda": 1.0,
            "n_estimators": 800,
            "random_state": 42,
            "n_jobs": -1,
            "verbose": -1,
        },
    }

    print("\n2/4 Tuning candidates across 3 validation splits...")
    val_rows = []
    best_iters = {}
    for name, params in candidates.items():
        iters = []
        for split_name, train_end, val_start, val_end in SPLITS:
            model, eval_df = fit_predict_split(df_feat, train_end, val_start, val_end, params)
            full_train = df_feat[df_feat["day_num"] <= train_end]
            m = evaluate_predictions(full_train, eval_df, "forecast")
            val_rows.append({"Candidate": name, "Split": split_name, "Iter": model.best_iteration_, **m})
            iters.append(model.best_iteration_)
            print(f"  {name} | {split_name} -> {m} (iter={model.best_iteration_})")
        best_iters[name] = int(np.mean(iters))

    val_df = pd.DataFrame(val_rows)
    mean_summary = val_df.groupby("Candidate")[["WAPE", "Bias", "RMSSE"]].mean().round(4)
    print("\n=== Validation Mean Summary ===")
    print(mean_summary)

    best_name = mean_summary["WAPE"].idxmin()
    best_params = candidates[best_name].copy()
    best_params["n_estimators"] = max(best_iters[best_name], 150)
    print(f"\nSelected best model: {best_name} (n_estimators={best_params['n_estimators']})")

    # 3. Run Final Untouched Test ONCE (d_1914 to d_1941)
    print("\n3/4 Running Final Untouched Test (d_1914 - d_1941) ONCE...")
    _, train_end, test_start, test_end = FINAL_TEST_SPLIT
    train_df = df_feat[(df_feat["day_num"] <= train_end) & (df_feat["lag_56"].notna())]
    test_df = df_feat[(df_feat["day_num"] >= test_start) & (df_feat["day_num"] <= test_end)].copy()
    full_train = df_feat[df_feat["day_num"] <= train_end]

    final_model = lgb.LGBMRegressor(**best_params)
    final_model.fit(train_df[FEATURE_COLS], train_df["units"], categorical_feature=CAT_COLS)
    test_df["forecast"] = np.clip(final_model.predict(test_df[FEATURE_COLS]), 0.0, None)

    # Compare against baselines on Final Test
    test_results = []
    for b_name, b_fn in [("Naive_Weekly", predict_naive_weekly), ("Moving_Avg_28", predict_moving_avg_28)]:
        tmp = test_df.copy()
        tmp["forecast"] = b_fn(full_train, tmp, train_end)
        test_results.append({"Model": b_name, **evaluate_predictions(full_train, tmp, "forecast")})

    test_results.append({"Model": best_name, **evaluate_predictions(full_train, test_df, "forecast")})
    print("\n=== FINAL TEST RESULTS (d_1914 - d_1941) ===")
    print(pd.DataFrame(test_results).to_string(index=False))

    # 4. Error breakdown by Category and Forecast Week (1..4)
    print("\n=== Final Test Breakdown by Category ===")
    cat_rows = []
    for cat, grp in test_df.groupby("cat_id", observed=True):
        cat_rows.append({"Category": cat, **evaluate_predictions(full_train[full_train["cat_id"] == cat], grp, "forecast")})
    print(pd.DataFrame(cat_rows).to_string(index=False))

    print("\n=== Final Test Breakdown by Forecast Week ===")
    test_df["forecast_week"] = ((test_df["day_num"] - test_start) // 7) + 1
    wk_rows = []
    for wk, grp in test_df.groupby("forecast_week"):
        wk_rows.append({"Forecast_Week": f"Week {wk}", **evaluate_predictions(full_train, grp, "forecast")})
    print(pd.DataFrame(wk_rows).to_string(index=False))

    # Save trained model artifact for Week 6 Order Simulation & Production
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "feature_cols": FEATURE_COLS, "cat_cols": CAT_COLS, "model_name": best_name}, model_out)
    print(f"\nSaved production model to {model_out}")


if __name__ == "__main__":
    run_week5_pipeline()