from pathlib import Path
import pandas as pd


def build_ca1_dataset(
    raw_dir: Path = Path("data/raw"),
    out_path: Path = Path("data/processed/ca1.parquet"),
) -> pd.DataFrame:


    print("1/4 Loading raw CSVs...")
    sales = pd.read_csv(raw_dir / "sales_train_evaluation.csv")
    calendar = pd.read_csv(raw_dir / "calendar.csv", parse_dates=["date"])
    prices = pd.read_csv(raw_dir / "sell_prices.csv")

    print(f"   Raw shapes -> sales: {sales.shape}, calendar: {calendar.shape}, prices: {prices.shape}")

    # Filter to CA_1 before melting to save memory
    sales = sales[sales["store_id"] == "CA_1"].copy()
    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]

    print(f"2/4 Melting {len(sales):,} CA_1 products from wide to long...")
    df = sales.melt(id_vars=id_cols, var_name="d", value_name="units")
    df["units"] = df["units"].astype("int32")

    # Join calendar and weekly prices, checking row counts
    rows_before = len(df)
    print(f"3/4 Joining calendar and prices (rows before join: {rows_before:,})...")
    df = df.merge(calendar, on="d", how="left", validate="many_to_one")
    df = df.merge(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    )
    assert len(df) == rows_before, f"Row count changed: {rows_before} -> {len(df)}"
    print("   Join verified: row count unchanged.")

    # Sort chronologically and drop days before each product's first listed price
    print("4/4 Filtering pre-listing rows and saving Parquet...")
    df = df.sort_values(["id", "date"]).reset_index(drop=True)
    listed = df["sell_price"].notna().groupby(df["id"]).cummax()
    df = df[listed].reset_index(drop=True)

    # Downcast types for smaller file size and faster loading
    df["sell_price"] = df["sell_price"].astype("float32")
    for col in ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "weekday"]:
        df[col] = df[col].astype("category")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Done! Saved {len(df):,} rows and {df.shape[1]} columns to {out_path}")
    return df


if __name__ == "__main__":
    build_ca1_dataset()