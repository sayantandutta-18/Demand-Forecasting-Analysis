from pathlib import Path
from functools import lru_cache
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

BATCH_PATH = Path("data/processed/batch_predictions.parquet")

app = FastAPI(
    title="Retail Demand Forecasting & Order API",
    version="1.0.0",
    description="Serves batch 28-day unit forecasts and suggested restock orders for Store CA_1.",
)


@lru_cache(maxsize=1)
def load_batch_data() -> pd.DataFrame:
    if not BATCH_PATH.exists():
        raise FileNotFoundError(f"Batch predictions not found at {BATCH_PATH}. Run `python main.py` first.")
    df = pd.read_parquet(BATCH_PATH)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


@app.get("/health")
def health_check():
    exists = BATCH_PATH.exists()
    rows = len(load_batch_data()) if exists else 0
    return {"status": "ok" if exists else "missing_predictions", "rows_loaded": rows}


@app.get("/forecast/{store_id}/{item_id}")
def get_item_forecast(store_id: str, item_id: str):
    df = load_batch_data()
    sub = df[(df["store_id"] == store_id) & (df["item_id"] == item_id)].sort_values("horizon_day")
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No forecast found for {store_id}/{item_id}")

    first = sub.iloc[0]
    daily = sub[
        ["horizon_day", "d", "date", "weekday", "sell_price", "snap_CA", "event_name_1", "forecast_units"]
    ].copy()
    daily["forecast_units"] = daily["forecast_units"].round(3)

    return {
        "store_id": store_id,
        "item_id": item_id,
        "dept_id": str(first["dept_id"]),
        "cat_id": str(first["cat_id"]),
        "order_advice": {
            "fcst_9d_units": round(float(first["fcst_9d_units"]), 2),
            "safety_stock": round(float(first["safety_stock"]), 2),
            "est_stock_on_hand": round(float(first["est_stock_on_hand"]), 2),
            "target_stock": round(float(first["target_stock"]), 2),
            "suggested_order_units": int(first["suggested_order_units"]),
        },
        "daily_forecast": daily.to_dict(orient="records"),
    }


@app.get("/orders/{store_id}")
def get_store_orders(
    store_id: str,
    category: str | None = Query(default=None, description="Filter by FOODS, HOBBIES, or HOUSEHOLD"),
    min_order: int = Query(default=1, ge=0, description="Minimum suggested order units"),
    limit: int = Query(default=100, ge=1, le=3049),
):
    df = load_batch_data()
    sub = df[df["store_id"] == store_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Store {store_id} not found")

    if category:
        sub = sub[sub["cat_id"] == category.upper()]

    # One order summary row per item
    orders = (
        sub.groupby(["item_id", "dept_id", "cat_id"], observed=True, as_index=False)
        .agg(
            fcst_9d_units=("fcst_9d_units", "first"),
            safety_stock=("safety_stock", "first"),
            est_stock_on_hand=("est_stock_on_hand", "first"),
            target_stock=("target_stock", "first"),
            suggested_order_units=("suggested_order_units", "first"),
            fcst_28d_total=("forecast_units", "sum"),
        )
    )
    orders = orders[orders["suggested_order_units"] >= min_order].sort_values(
        "suggested_order_units", ascending=False
    )

    return {
        "store_id": store_id,
        "total_matching_items": int(len(orders)),
        "orders": orders.head(limit).round(2).to_dict(orient="records"),
    }