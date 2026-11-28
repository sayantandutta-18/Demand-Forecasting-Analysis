from pathlib import Path
import pandas as pd
from metrics import evaluate_predictions

SPLITS = [
    ("Val 1", 1829, 1830, 1857),
    ("Val 2", 1857, 1858, 1885),
    ("Val 3", 1885, 1886, 1913),
]


def predict_naive_weekly(train_df: pd.DataFrame, eval_df: pd.DataFrame, train_end: int) -> pd.Series:
    """Repeat the last 7 known days (train_end - 6 .. train_end) across the 28-day horizon."""
    last_week = train_df[train_df["day_num"] >= train_end - 6].copy()
    last_week["dow_offset"] = (last_week["day_num"] - (train_end - 6)) % 7
    lookup = last_week.set_index(["id", "dow_offset"])["units"]

    eval_offset = (eval_df["day_num"] - (train_end + 1)) % 7
    idx = pd.MultiIndex.from_arrays([eval_df["id"], eval_offset], names=["id", "dow_offset"])
    return idx.map(lookup).fillna(0.0).to_numpy()


def predict_moving_avg_28(train_df: pd.DataFrame, eval_df: pd.DataFrame, train_end: int) -> pd.Series:
    """Mean of the last 28 known days (train_end - 27 .. train_end) per product."""
    last_28 = train_df[train_df["day_num"] >= train_end - 27]
    item_mean = last_28.groupby("id", observed=True)["units"].mean()
    return eval_df["id"].map(item_mean).fillna(0.0).to_numpy()


def run_baselines(parquet_path: Path = Path("data/processed/ca1.parquet")) -> pd.DataFrame:
    df = pd.read_parquet(parquet_path)
    df["day_num"] = df["d"].str.slice(2).astype("int32")

    results = []
    for split_name, train_end, val_start, val_end in SPLITS:
        train_df = df[df["day_num"] <= train_end]
        eval_df = df[(df["day_num"] >= val_start) & (df["day_num"] <= val_end)].copy()

        # 1. Naive Weekly
        eval_df["forecast"] = predict_naive_weekly(train_df, eval_df, train_end)
        m_naive = evaluate_predictions(train_df, eval_df, "forecast")
        results.append({"Split": split_name, "Model": "Naive_Weekly", **m_naive})

        # 2. Moving Average 28
        eval_df["forecast"] = predict_moving_avg_28(train_df, eval_df, train_end)
        m_ma = evaluate_predictions(train_df, eval_df, "forecast")
        results.append({"Split": split_name, "Model": "Moving_Avg_28", **m_ma})

        # Category breakdown for Moving Avg 28
        for cat, cat_eval in eval_df.groupby("cat_id", observed=True):
            cat_train = train_df[train_df["cat_id"] == cat]
            cm = evaluate_predictions(cat_train, cat_eval, "forecast")
            results.append({"Split": split_name, "Model": f"MA28_{cat}", **cm})

    res_df = pd.DataFrame(results)
    print("\n=== Baseline Validation Results ===")
    print(res_df.to_string(index=False))
    return res_df


if __name__ == "__main__":
    run_baselines()