import numpy as np
import pandas as pd


def compute_wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = np.sum(np.abs(actual))
    return float(np.sum(np.abs(actual - forecast)) / denom) if denom > 0 else np.nan


def compute_bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = np.sum(actual)
    return float(np.sum(forecast - actual) / denom) if denom > 0 else np.nan


def compute_rmsse(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    forecast_col: str = "forecast",
) -> float:
    """
    Computes mean RMSSE across all items in eval_df.
    Scale denominator uses 1-step naive MSE from each item's first non-zero sale in train_df.
    """
    # Compute per-item denominator from training history (starting at first non-zero sale)
    train_sorted = train_df.sort_values(["id", "day_num"])
    scales = {}
    for item_id, grp in train_sorted.groupby("id", observed=True):
        y = grp["units"].to_numpy(dtype=np.float64)
        nz = np.flatnonzero(y > 0)
        if len(nz) > 0:
            y = y[nz[0]:]
        if len(y) > 1:
            denom = np.mean(np.diff(y) ** 2)
        else:
            denom = np.nan
        scales[item_id] = denom

    eval_sorted = eval_df.sort_values(["id", "day_num"])
    rmsse_list = []
    for item_id, grp in eval_sorted.groupby("id", observed=True):
        denom = scales.get(item_id, np.nan)
        if np.isnan(denom) or denom <= 0:
            continue
        err_mse = np.mean((grp["units"].to_numpy(dtype=np.float64) - grp[forecast_col].to_numpy(dtype=np.float64)) ** 2)
        rmsse_list.append(np.sqrt(err_mse / denom))

    return float(np.mean(rmsse_list)) if rmsse_list else np.nan


def evaluate_predictions(
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    forecast_col: str = "forecast",
) -> dict:
    actual = eval_df["units"].to_numpy(dtype=np.float64)
    pred = eval_df[forecast_col].to_numpy(dtype=np.float64)
    return {
        "WAPE": round(compute_wape(actual, pred), 4),
        "Bias": round(compute_bias(actual, pred), 4),
        "RMSSE": round(compute_rmsse(train_df, eval_df, forecast_col), 4),
    }