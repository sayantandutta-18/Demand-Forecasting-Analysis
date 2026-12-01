<div align="center">

# 📦 Retail Demand Forecasting & Inventory Replenishment

### Store `CA_1` · M5 (Walmart) · Tweedie LightGBM · FastAPI · Streamlit

[![CI Tests](https://github.com/sayantandutta-18/Demand-Forecasting-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/sayantandutta-18/Demand-Forecasting-Analysis/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LightGBM](https://img.shields.io/badge/Model-Tweedie%20LightGBM-green)
![FastAPI](https://img.shields.io/badge/API-FastAPI-teal)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)

**🚀 [Launch the Live Dashboard](https://demand-forecasting-analysis-paupugx43fhftrutnvjlmz.streamlit.app/)**

</div>

---

An end-to-end system that forecasts **28 days of daily unit sales** and recommends **weekly restock orders** for a retail store. Built on the **M5 Forecasting** dataset (Walmart) for store `CA_1`: **3,049 products** and **4.78M+ product-day records**.

> 💡 **Try it now:** Open the [live dashboard](https://demand-forecasting-analysis-paupugx43fhftrutnvjlmz.streamlit.app/), pick a product, and review its 28-day forecast and suggested order quantity.

## 📑 Table of Contents

- [Key Results](#-key-results)
- [Live Demo](#-live-demo)
- [Business Problem](#-business-problem)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Model Evaluation](#-model-evaluation)
- [Inventory Simulation](#-inventory-simulation)
- [Getting Started](#-getting-started)
- [API Reference](#-api-reference)
- [Testing](#-testing)
- [Limitations](#-limitations)
- [Roadmap](#-roadmap)
- [Tech Stack](#-tech-stack)
- [Author](#-author)

---

## 🎯 Key Results

| Area | Result (final test: `d_1914`–`d_1941`) |
| --- | --- |
| 🎯 **Forecast accuracy** | WAPE **0.7331**, vs. 0.7478 (28-day moving average) and 0.8680 (naive weekly) |
| 💰 **Simulated ordering cost** | **7.8% – 9.2% lower** than moving-average ordering across four scenarios |
| 🛠️ **Delivery** | MLflow tracking · FastAPI · Streamlit · Docker · GitHub Actions CI |

## 🌐 Live Demo

| Resource | Link |
| --- | --- |
| 📊 **Streamlit Dashboard** | [demand-forecasting-analysis.streamlit.app](https://demand-forecasting-analysis-paupugx43fhftrutnvjlmz.streamlit.app/) |
| 🧪 **CI Pipeline** | [GitHub Actions](https://github.com/sayantandutta-18/Demand-Forecasting-Analysis/actions/workflows/ci.yml) |

**What you can do in the dashboard:**
- 🔍 Select any product and view its 28-day forecast
- 📋 Review suggested restock quantities for the week
- ⬇️ Export the planner table as CSV

## 🧭 Business Problem

**Who uses it:** a store inventory planner managing `FOODS`, `HOUSEHOLD`, and `HOBBIES`.

**Objective:** forecast daily unit sales for 28 days and generate weekly order quantities under:
- **Lead time:** 2 days
- **Review cycle:** 7 days
- **Cover window:** 9 days

**Version 1 includes:**
- One global **Tweedie LightGBM** model, chosen because the data contains many zero-sales days
- Data leakage checks enforced with `pytest`
- Safety stock derived from empirical forecast-error quantiles
- A complete pipeline: MLflow tracking, FastAPI, Streamlit, Docker, and GitHub Actions CI

## 🏗️ Architecture

```mermaid
flowchart TD
    A["📁 M5 CSVs<br/>sales · calendar · prices"] --> B["src/data.py"]
    B --> C["ca1.parquet<br/>4,788,267 rows"]
    C --> D["src/features.py<br/>28+ day lags · rolling stats · price ratios"]
    D --> E["main.py<br/>train · MLflow tracking · batch predict"]
    E --> F["batch_predictions.parquet<br/>85,372 rows"]
    F --> G["⚡ api/app.py<br/>FastAPI"]
    F --> H["📊 dashboard/app.py<br/>Streamlit planner + CSV export"]
```

## 📂 Project Structure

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

## 🔬 Exploratory Data Analysis

All findings use `CA_1` data up to `d_1829`.

| Finding | Detail |
| --- | --- |
| 🟦 **Many zeros** | 55.33% of active product-days have zero sales (`HOBBIES` 66.30%, `HOUSEHOLD` 60.88%, `FOODS` 46.99%). This motivated the Tweedie objective. |
| 📈 **Sales frequency** | Of 3,048 active products: **232** steady (>80% active days), **2,314** moderate (20%–80%), **502** intermittent (<20%). |
| 📅 **Calendar effects** | Weekends are stronger (≈2.08 average units Sat–Sun vs. 1.35 on Wednesday), as are June–August. `FOODS` sales are noticeably higher on `snap_CA = 1` days. |
| ⏸️ **Long zero streaks** | 2,348 of 3,048 products (77%) had at least 30 consecutive zero-sale days (median maximum streak: 87). Stockouts or delisting are possible causes, but this was not confirmed. |

## 📈 Model Evaluation

Models were tuned on three rolling validation windows (`d_1830`–`d_1913`), then evaluated once on the held-out test period (`d_1914`–`d_1941`).

| Model | WAPE ↓ | Bias | RMSSE ↓ |
| --- | ---: | ---: | ---: |
| Naive weekly (repeat last 7 days) | 0.8680 | +0.0556 | 0.9818 |
| Moving average (last 28 days) | 0.7478 | −0.0453 | 0.7643 |
| **Tweedie LightGBM** (`power=1.2`, `leaves=127`) | **0.7331** | **−0.0503** | **0.7514** |

Compared with the moving average, LightGBM reduces **WAPE by ≈2.0%** and **RMSSE by ≈1.7%**. It under-forecasts total sales by about **5.0%**.

### By Category

| Category | WAPE ↓ | RMSSE ↓ |
| --- | ---: | ---: |
| `FOODS` | **0.6605** | 0.7659 |
| `HOUSEHOLD` | 0.8442 | **0.7326** |
| `HOBBIES` | 0.9610 | 0.7494 |

### By Forecast Week

| Week | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| WAPE | 0.7274 | 0.7408 | 0.7301 | 0.7340 |

WAPE stays stable across all four weeks of the test period.

## 📦 Inventory Simulation

**Ordering rule**

$$\text{Order} = \left\lceil \max\left(0,\ \hat{D} + SS - \text{OnHand} - \text{OnOrder}\right) \right\rceil$$

- $\hat{D}$: forecast demand over the cover window
- $SS$: safety stock, the $c_s / (c_s + c_h)$ quantile of validation forecast errors, where $c_s$ is shortage cost and $c_h$ is holding cost

| Scenario (shortage : holding, lead time) | Policy | Shortage units | Ending leftover | Total simulated cost | Cost change |
| --- | --- | ---: | ---: | ---: | ---: |
| Balanced (3 : 1, 2 days) | Moving average | 16,036.6 | 25,275.5 | 139,733.41 | |
| | **LightGBM** | **14,460.7** | **23,105.3** | **128,846.54** | **−7.8%** |
| Base case (5 : 1, 2 days) | Moving average | 14,814.2 | 27,103.7 | 171,630.35 | |
| | **LightGBM** | **13,316.1** | **24,902.1** | **157,791.42** | **−8.1%** |
| High stockout penalty (10 : 1) | Moving average | 13,539.8 | 29,338.0 | 240,084.17 | |
| | **LightGBM** | **12,047.8** | **26,928.7** | **218,037.92** | **−9.2%** |
| Longer lead time (5 : 1, 4 days) | Moving average | 14,060.1 | 37,684.7 | 153,266.21 | |
| | **LightGBM** | **13,181.6** | **35,016.5** | **139,860.86** | **−8.7%** |

> ⚠️ **Note:** These are *simulated* results, not realized savings. The simulation ignores spoilage, supplier pack sizes, minimum order quantities, and shelf-space limits.

## 🚀 Getting Started

### Prerequisites
- Python **3.11+**
- The M5 dataset files: `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`
- *(Optional)* Docker

### 1. Clone and install

```bash
git clone https://github.com/sayantandutta-18/Demand-Forecasting-Analysis.git
cd Demand-Forecasting-Analysis

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Add the data

Place the three M5 files in `data/raw/`.

### 3. Run the pipeline

```bash
# Run the test suite
pytest -v

# Train, log to MLflow, and generate batch forecasts
python main.py
```

### 4. Launch the apps

```bash
# Terminal 1: API
uvicorn api.app:app --reload

# Terminal 2: Dashboard
streamlit run dashboard/app.py
```

- API docs: http://127.0.0.1:8000/docs
- Dashboard: http://localhost:8501

### 5. Run the weekly monitoring replay

```bash
python src/monitor.py
```

### 🐳 Docker (API)

Run `python main.py` first so the prediction file exists.

```bash
docker build -t ca1-demand-api .
docker run -p 8000:8000 -v "${PWD}/data:/app/data" ca1-demand-api
```

## 🔌 API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Service health check |
| `GET` | `/forecast/{store}/{item}` | 28-day forecast for one product |
| `GET` | `/orders/{store}` | Suggested restock orders for a store |

**Example request**

```bash
curl http://127.0.0.1:8000/forecast/CA_1/FOODS_3_090
```

## 🧪 Testing

| Test file | What it checks |
| --- | --- |
| `tests/test_leakage.py` | No future sales leak into features |
| `tests/test_pipeline.py` | Rounding, non-negativity, and key uniqueness |
| `tests/test_api.py` | API routes, using synthetic data |

Tests run automatically on every push via GitHub Actions.

## ⚠️ Limitations

- **Sales are not true demand:** stockouts can appear as zero sales.
- **Single store:** results cover only `CA_1`.
- **Simplified inventory:** starting stock is estimated from past sales. Spoilage, case-pack sizes, and capacity limits are not modeled.

## 🗺️ Roadmap

**Version 2 plans**
- [ ] Extend to all 10 M5 stores with hierarchical reconciliation
- [ ] Test direct quantile regression (e.g., `alpha = 0.83` for the 5 : 1 cost case)
- [ ] Model stockout periods explicitly
- [ ] Add spoilage, pack-size, and MOQ constraints to the simulator

## 🛠️ Tech Stack

**Modeling:** LightGBM · scikit-learn · pandas · NumPy
**Experiment tracking:** MLflow
**Serving:** FastAPI · Uvicorn
**Dashboard:** Streamlit
**DevOps:** Docker · GitHub Actions · pytest

## 👤 Author

**Sayantan Dutta**
- GitHub: [@sayantandutta-18](https://github.com/sayantandutta-18)
- Live app: [Streamlit Dashboard](https://demand-forecasting-analysis-paupugx43fhftrutnvjlmz.streamlit.app/)

---

<div align="center">

If you found this project useful, consider giving it a ⭐

</div>
