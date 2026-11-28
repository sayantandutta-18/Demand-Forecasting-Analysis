import sys
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api import app as api_module


def test_api_endpoints_with_sample_batch(tmp_path, monkeypatch):
    sample_path = tmp_path / "batch_predictions.parquet"
    sample_df = pd.DataFrame(
        {
            "id": ["FOODS_1_001_CA_1", "FOODS_1_001_CA_1"],
            "item_id": ["FOODS_1_001", "FOODS_1_001"],
            "dept_id": ["FOODS_1", "FOODS_1"],
            "cat_id": ["FOODS", "FOODS"],
            "store_id": ["CA_1", "CA_1"],
            "d": ["d_1914", "d_1915"],
            "day_num": [1914, 1915],
            "date": pd.to_datetime(["2016-04-25", "2016-04-26"]),
            "weekday": ["Monday", "Tuesday"],
            "sell_price": [2.99, 2.99],
            "snap_CA": [0, 0],
            "event_name_1": ["MISSING", "MISSING"],
            "horizon_day": [1, 2],
            "forecast_units": [4.2, 3.8],
            "fcst_9d_units": [35.0, 35.0],
            "safety_stock": [5.0, 5.0],
            "est_stock_on_hand": [10.0, 10.0],
            "target_stock": [40.0, 40.0],
            "suggested_order_units": [30, 30],
        }
    )
    sample_df.to_parquet(sample_path, index=False)

    monkeypatch.setattr(api_module, "BATCH_PATH", sample_path)
    api_module.load_batch_data.cache_clear()

    client = TestClient(api_module.app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_orders = client.get("/orders/CA_1")
    assert r_orders.status_code == 200
    assert r_orders.json()["orders"][0]["suggested_order_units"] == 30

    r_fcst = client.get("/forecast/CA_1/FOODS_1_001")
    assert r_fcst.status_code == 200
    assert len(r_fcst.json()["daily_forecast"]) == 2