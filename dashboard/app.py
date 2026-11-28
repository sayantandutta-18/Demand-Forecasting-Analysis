from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Store CA_1 Inventory Planner", layout="wide")

BATCH_PATH = Path("data/processed/batch_predictions.parquet")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_parquet(BATCH_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


st.title("Retail Demand Forecasting & Stock Order Planner (Store CA_1)")
st.caption(
    "28-day Tweedie LightGBM forecast + 9-day review-cycle order recommendations (2-day lead time + 7-day cycle). "
    "Order quantities are simulated and ignore spoilage, pack sizes, and shelf capacity."
)

if not BATCH_PATH.exists():
    st.error("Batch predictions file not found. Run `python main.py` in your terminal first.")
    st.stop()

df = load_data()

# Sidebar filters
st.sidebar.header("Filters")
categories = ["ALL"] + sorted(df["cat_id"].astype(str).unique().tolist())
selected_cat = st.sidebar.selectbox("Category", categories)

filtered = df if selected_cat == "ALL" else df[df["cat_id"].astype(str) == selected_cat]

# Item-level order summary
order_summary = (
    filtered.groupby(["item_id", "dept_id", "cat_id"], observed=True, as_index=False)
    .agg(
        fcst_28d_units=("forecast_units", "sum"),
        fcst_9d_units=("fcst_9d_units", "first"),
        safety_stock=("safety_stock", "first"),
        est_stock_on_hand=("est_stock_on_hand", "first"),
        target_stock=("target_stock", "first"),
        suggested_order_units=("suggested_order_units", "first"),
    )
    .sort_values("suggested_order_units", ascending=False)
)

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Products Shown", f"{len(order_summary):,}")
c2.metric("28-Day Forecast Units", f"{order_summary['fcst_28d_units'].sum():,.0f}")
c3.metric("Suggested Order Units (Week 1)", f"{order_summary['suggested_order_units'].sum():,.0f}")
c4.metric("Items Needing Restock", f"{(order_summary['suggested_order_units'] > 0).sum():,}")

st.divider()

# Left: Restock Priority Table | Right: Single-Product 28-Day Drilldown
left, right = st.columns([1.15, 1])

with left:
    st.subheader("Suggested Weekly Restock Orders")
    min_order = st.slider("Minimum Suggested Order Units", 0, 50, 1)
    display_orders = order_summary[order_summary["suggested_order_units"] >= min_order].copy()
    st.dataframe(display_orders.round(2), use_container_width=True, height=420)

    csv_bytes = display_orders.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Order Sheet (CSV)",
        data=csv_bytes,
        file_name=f"ca1_suggested_orders_{selected_cat.lower()}.csv",
        mime="text/csv",
    )

with right:
    st.subheader("Product 28-Day Forecast Drilldown")
    item_list = order_summary["item_id"].astype(str).tolist()
    selected_item = st.selectbox("Select Product (`item_id`)", item_list)

    item_daily = filtered[filtered["item_id"].astype(str) == selected_item].sort_values("horizon_day")
    item_meta = order_summary[order_summary["item_id"].astype(str) == selected_item].iloc[0]

    m1, m2, m3 = st.columns(3)
    m1.metric("9-Day Forecast", f"{item_meta['fcst_9d_units']:.1f}")
    m2.metric("Safety Stock", f"{item_meta['safety_stock']:.1f}")
    m3.metric("Suggested Order", f"{int(item_meta['suggested_order_units'])} units")

    chart_df = item_daily.set_index("date")[["forecast_units"]]
    st.bar_chart(chart_df)
    st.dataframe(
        item_daily[["horizon_day", "date", "weekday", "sell_price", "snap_CA", "event_name_1", "forecast_units"]].round(2),
        use_container_width=True,
        height=240,
    )