import sys
from pathlib import Path
import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from data import build_ca1_dataset
from features import build_features, FEATURE_COLS, CAT_COLS
from metrics import evaluate_predictions
from predict import run_batch_forecast


def load_config(cfg_path: Path = Path("configs/config.yaml")) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline(cfg_path: Path = Path("configs/config.yaml")) -> None:
    cfg = load_config(cfg_path)
    parquet_path = Path(cfg["paths"]["processed_parquet"])
    model_path = Path(cfg["paths"]["model_artifact"])

    # 1. Ensure processed dataset exists
    if not parquet_path.exists():
        print("[Stage 1] Processed dataset missing; building from raw CSVs...")
        build_ca1_dataset(Path(cfg["paths"]["raw_dir"]), parquet_path)
    else:
        print(f"[Stage 1] Found processed dataset: {parquet_path}")

    # 2. Build leak-free features
    print("[Stage 2] Building leak-free features...")
    df = pd.read_parquet(parquet_path)
    df["day_num"] = df["d"].str.slice(2).astype("int32")
    df_feat = build_features(df)

    # 3. Train & evaluate with MLflow tracking
    print("[Stage 3] Training Tweedie LightGBM & logging to MLflow...")
    train_end = cfg["splits"]["train_end_day"]
    fcst_start = cfg["splits"]["forecast_start_day"]
    fcst_end = cfg["splits"]["forecast_end_day"]

    train_df = df_feat[(df_feat["day_num"] <= train_end) & (df_feat["lag_56"].notna())]
    eval_df = df_feat[(df_feat["day_num"] >= fcst_start) & (df_feat["day_num"] <= fcst_end)].copy()
    full_train = df_feat[df_feat["day_num"] <= train_end]

    model_params = {**cfg["model"], "n_jobs": -1, "verbose": -1}

    mlflow.set_experiment(cfg["project"]["name"])
    with mlflow.start_run(run_name=f"batch_{cfg['project']['store_id']}_d{train_end}"):
        mlflow.log_params(model_params)
        mlflow.log_param("train_end_day", train_end)
        mlflow.log_param("num_features", len(FEATURE_COLS))

        model = lgb.LGBMRegressor(**model_params)
        model.fit(train_df[FEATURE_COLS], train_df["units"], categorical_feature=CAT_COLS)

        eval_df["forecast"] = np.clip(model.predict(eval_df[FEATURE_COLS]), 0.0, None)
        metrics = evaluate_predictions(full_train, eval_df, "forecast")
        mlflow.log_metrics(metrics)
        print(f"   Evaluation Metrics ({fcst_start}-{fcst_end}): {metrics}")

        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"model": model, "feature_cols": FEATURE_COLS, "cat_cols": CAT_COLS, "metrics": metrics},
            model_path,
        )
        mlflow.log_artifact(str(model_path))

    # 4. Generate batch forecasts & order recommendations
    print("[Stage 4] Generating batch 28-day forecasts and order advice...")
    run_batch_forecast(cfg)
    print("\nPipeline finished successfully!")


if __name__ == "__main__":
    run_pipeline()