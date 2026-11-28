# Retail Demand Forecasting & Inventory Replenishment (Store CA_1)

![CI Tests](https://github.com/sayantandutta-18/Demand-Forecasting-Analysis/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LightGBM](https://img.shields.io/badge/Model-Tweedie%20LightGBM-green)
![FastAPI](https://img.shields.io/badge/API-FastAPI-teal)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)

An end-to-end system that forecasts **28 days of daily unit sales** and suggests **weekly restock orders**, built on the **M5 Forecasting (Walmart)** dataset for store `CA_1` (3,049 products, 4.78M+ product-day records).

## Highlights

| Area | Result (final test, `d_1914`–`d_1941`) |
| --- | --- |
| Forecast accuracy | WAPE **0.7331**, compared with 0.7478 (28-day moving average) and 0.8680 (naive weekly) |
| Simulated ordering cost | **7.8%–9.2% lower** than moving-average ordering across four scenarios |
| Delivery | MLflow tracking, FastAPI, Streamlit, Docker and GitHub Actions CI |

## Contents

1. [Business Problem & Scope](#1-business-problem--scope)
2. [Architecture](#2-architecture)
3. [Repository Structure](#3-repository-structure)
4. [EDA Highlights](#4-eda-highlights)
5. [Model Evaluation](#5-model-evaluation)
6. [Inventory Simulation](#6-inventory-simulation)
7. [Quickstart](#7-quickstart)
8. [Limitations & Roadmap](#8-limitations--roadmap)

---

## 1. Business Problem & Scope

- **User:** a store inventory planner managing `FOODS`, `HOUSEHOLD` and `HOBBIES`.
- **Objective:** forecast daily unit sales for 28 days and generate weekly order quantities, with a **2-day lead time** and **7-day review cycle** (9-day cover window).

**Version 1 includes:**

- One global **Tweedie LightGBM** model for a single store, suited to data with many zero-sales days
- Leakage checks using `pytest`
- Safety stock from empirical forecast-error quantiles, plus a weekly order simulation
- A `main.py` pipeline with MLflow tracking, FastAPI, a Streamlit dashboard, Docker and GitHub Actions CI

## 2. Architecture

```mermaid
flowchart TD
    A["M5 CSVs: sales, calendar, prices"] --> B["src/data.py"]
    B --> C["ca1.parquet<br/>4,788,267 rows"]
    C --> D["src/features.py<br/>lags of 28+ days, rolling stats, price ratios"]
    D --> E["main.py<br/>train, MLflow tracking, batch predict"]
    E --> F["batch_predictions.parquet<br/>85,372 rows"]
    F --> G["api/app.py<br/>FastAPI"]
    F --> H["dashboard/app.py<br/>Streamlit planner and CSV export"]
```

**API endpoints**

| Endpoint | Purpose |
| --- | --- |
| `/health` | Service health check |
| `/forecast/{store}/{item}` | Forecast for one product |
| `/orders/{store}` | Suggested orders for a store |

## 3. Repository Structure

```text
Demand-Forecasting-Analysis/
├── .github/workflows/ci.yml   # GitHub Actions test pipeline
├── api/app.py                 # FastAPI endpoints for forecasts and orders
├── configs/config.yaml        # Splits, hyperparameters, inventory policy
├── dashboard/app.py           # Streamlit planner dashboard and CSV export
├── notebooks/01_eda.ipynb     # EDA and findings (up to d_1829)
├── src/
│   ├── data.py                # Reshaping, pre-listing filter, Parquet build
│   ├── features.py            # Features with a 28+ day shift on sales
│   ├── metrics.py             # WAPE, Bias, RMSSE
│   ├── baselines.py           # Naive weekly and 28-day moving average
│   ├── train.py               # Rolling-origin validation and final test
│   ├── inventory.py           # Safety stock and order simulation
│   ├── predict.py             # 28-day batch forecasts and order table
│   └── monitor.py             # Weekly replay and champion-challenger gate
├── tests/
│   ├── test_leakage.py        # Future-sales leakage checks
│   ├── test_pipeline.py       # Rounding, non-negativity, uniqueness
│   └── test_api.py            # API routes on synthetic data
├── Dockerfile                 # FastAPI container image
├── main.py                    # One-command training and batch scoring
└── requirements.txt           # Pinned dependencies
```

## 4. EDA Highlights

All findings use `CA_1` data up to `d_1829`.

| Finding | Detail |
| --- | --- |
| **Many zeros** | 55.33% of active product-days have zero sales (`HOBBIES` 66.30%, `HOUSEHOLD` 60.88%, `FOODS` 46.99%). This motivated testing a Tweedie objective. |
| **Sales frequency** | Of 3,048 active products: 232 steady (>80% active days), 2,314 moderate (20%–80%), 502 intermittent (<20%). |
| **Calendar effects** | Weekends are stronger (about 2.08 average units on Saturday–Sunday vs. 1.35 on Wednesday), as are June–August. `FOODS` sales are noticeably higher on `snap_CA = 1` days. |
| **Long zero streaks** | 2,348 of 3,048 products (77%) had at least 30 consecutive zero-sale days (median maximum streak: 87). Stockouts or delisting are possible reasons, but this was not confirmed. |

## 5. Model Evaluation

Models were tuned on three rolling validation windows (`d_1830`–`d_1913`), then evaluated once on the held-out test period (`d_1914`–`d_1941`).

| Model | WAPE | Bias | RMSSE |
| --- | ---: | ---: | ---: |
| Naive weekly (repeat last 7 days) | 0.8680 | +0.0556 | 0.9818 |
| Moving average (last 28 days) | 0.7478 | -0.0453 | 0.7643 |
| **Tweedie LightGBM** (`power=1.2`, `leaves=127`) | **0.7331** | **-0.0503** | **0.7514** |

Compared with the moving average, LightGBM lowers WAPE by about **2.0%** and RMSSE by about **1.7%**. It under-forecasts total sales by about **5.0%**.

### By category

| Category | WAPE | RMSSE |
| --- | ---: | ---: |
| `FOODS` | 0.6605 | 0.7659 |
| `HOUSEHOLD` | 0.8442 | 0.7326 |
| `HOBBIES` | 0.9610 | 0.7494 |

`FOODS` has the lowest WAPE, while `HOUSEHOLD` has the lowest RMSSE.

### By forecast week

| Week | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| WAPE | 0.7274 | 0.7408 | 0.7301 | 0.7340 |

WAPE stays similar across all four weeks of this test period.

## 6. Inventory Simulation

**Ordering rule**

$$\text{Order} = \left\lceil \max\left(0,\ \hat{D} + SS - \text{OnHand} - \text{OnOrder}\right) \right\rceil$$

Here, $\hat{D}$ is forecast demand over the cover window. Safety stock $SS$ is the $c_s / (c_s + c_h)$ quantile of validation forecast errors over that window, where $c_s$ is shortage cost and $c_h$ is holding cost.

| Scenario (shortage : holding, lead time) | Policy | Shortage units | Ending leftover | Total simulated cost | Cost change |
| --- | --- | ---: | ---: | ---: | ---: |
| Balanced (3 : 1, 2 days) | Moving average | 16,036.6 | 25,275.5 | 139,733.41 | |
| | **LightGBM** | **14,460.7** | **23,105.3** | **128,846.54** | **-7.8%** |
| Base case (5 : 1, 2 days) | Moving average | 14,814.2 | 27,103.7 | 171,630.35 | |
| | **LightGBM** | **13,316.1** | **24,902.1** | **157,791.42** | **-8.1%** |
| High stockout penalty (10 : 1) | Moving average | 13,539.8 | 29,338.0 | 240,084.17 | |
| | **LightGBM** | **12,047.8** | **26,928.7** | **218,037.92** | **-9.2%** |
| Longer lead time (5 : 1, 4 days) | Moving average | 14,060.1 | 37,684.7 | 153,266.21 | |
| | **LightGBM** | **13,181.6** | **35,016.5** | **139,860.86** | **-8.7%** |

> **Note:** These are simulated results, not real savings. The simulation ignores spoilage, supplier pack sizes, minimum order quantities and shelf-space limits.

## 7. Quickstart

### Setup

```bash
git clone https://github.com/sayantandutta-18/Demand-Forecasting-Analysis.git
cd Demand-Forecasting-Analysis
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### Run

1. Place `sales_train_evaluation.csv`, `calendar.csv` and `sell_prices.csv` in `data/raw/`.
2. Run the tests:

   ```bash
   pytest -v
   ```

3. Train, log to MLflow and create batch forecasts:

   ```bash
   python main.py
   ```

4. Start the API:

   ```bash
   uvicorn api.app:app --reload
   ```

5. In a second terminal, activate the environment and start the dashboard:

   ```bash
   streamlit run dashboard/app.py
   ```

6. Run the weekly monitoring replay on historical data:

   ```bash
   python src/monitor.py
   ```

### Docker (API)

Run `python main.py` first so that the prediction file exists.

```bash
docker build -t ca1-demand-api .
docker run -p 8000:8000 -v "${PWD}/data:/app/data" ca1-demand-api
```

## 8. Limitations & Roadmap

**Current limitations**

- **Sales are not true demand:** stockouts can appear as zero sales.
- **Single store:** results cover only `CA_1`.
- **Simplified inventory:** starting stock is estimated from earlier sales. Spoilage, case-pack sizes and capacity limits are not modelled.

**Planned for version 2**

- Extend to all 10 M5 stores with hierarchical reconciliation
- Test direct quantile regression (for example, `alpha = 0.83` for the 5 : 1 cost case)
