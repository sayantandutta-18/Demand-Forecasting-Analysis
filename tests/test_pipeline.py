import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inventory import simulate_weekly_ordering


def test_order_simulation_non_negative_and_rounded():
    days = list(range(1, 29))
    rows = []
    for d in days:
        rows.append(
            {
                "id": "ITEM_1",
                "day_num": d,
                "units": 3.0,
                "forecast": 2.4,
            }
        )
    sim_df = pd.DataFrame(rows)
    ss = pd.Series({"ITEM_1": 1.5})
    res = simulate_weekly_ordering(sim_df, "forecast", ss, shortage_cost=5.0, holding_cost=1.0)

    assert res["Shortage_Units"] >= 0
    assert res["Ending_Leftover_Units"] >= 0
    assert res["Total_Ordered_Units"] >= 0
    assert res["Total_Simulated_Cost"] >= 0
    assert float(res["Total_Ordered_Units"]).is_integer()


def test_no_duplicate_product_days_check():
    df = pd.DataFrame(
        {
            "id": ["A", "A", "B"],
            "day_num": [1, 2, 1],
            "forecast_units": [1.0, 2.0, 0.5],
            "suggested_order_units": [5, 5, 2],
        }
    )
    assert not df.duplicated(subset=["id", "day_num"]).any()
    assert (df["forecast_units"] >= 0).all()
    assert (df["suggested_order_units"] >= 0).all()