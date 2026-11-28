Nicher code block-er top-right **Copy** icon click kore puro `README.md`-ta copy kore VS Code-e `README.md` khule paste (`Ctrl + V`) kore **Save (`Ctrl + S`)** kore dao:

```markdown
# Retail Demand Forecasting & Inventory Replenishment System (Store CA_1)

![CI Tests](https://github.com/sayantandutta-18/Demand-Forecasting-Analysis/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![LightGBM](https://img.shields.io/badge/Model-Tweedie%20LightGBM-green)
![FastAPI](https://img.shields.io/badge/API-FastAPI-teal)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)

An end-to-end, production-ready **28-day unit demand forecasting and weekly inventory replenishment system** built on the **M5 Forecasting (Walmart)** dataset for **Store `CA_1`** (3,049 product time series, 4.78M+ product-day records).

---

## 1. Business Problem & Scope
* **Target User:** Retail store inventory planner managing replenishment across `FOODS`, `HOUSEHOLD`, and `HOBBIES`.
* **Objective:** Predict daily unit demand over a 28-day horizon (`d_1914` – `d_1941`) and generate weekly restock order quantities under a **2-day supplier lead time** and **7-day review cycle** (9-day total cover window).
* **v1 Scope:**
  * Single-store deep dive (`CA_1`) with global **Tweedie LightGBM** modeling to handle 55.33% zero-sales inflation.
  * Leak-free feature engineering verified by automated `pytest` guards.
  * Empirical critical-fractile safety stock estimation and weekly order simulation.
  * Reproducible `main.py` pipeline with **MLflow** experiment tracking, **FastAPI** serving layer, **Streamlit** planner dashboard, **Docker** packaging, and **GitHub Actions** CI.

---

## 2. System Architecture
```text
M5 Raw CSVs (sales, calendar, prices)
        │
        ▼
  src/data.py ──────────▶ data/processed/ca1.parquet (4,788,267 rows)
                                │
                                ▼
                         src/features.py (Leak-free >=28d lags, rolling stats, price ratios)
                                │
                                ▼
                            main.py (Train Tweedie LightGBM + MLflow Tracking + Batch Predict)
                                │
                                ▼
                 data/processed/batch_predictions.parquet (85,372 rows)
                        ├──▶ api/app.py (FastAPI: /health, /forecast/{store}/{item}, /orders/{store})
                        └──▶ dashboard/app.py (Streamlit Inventory Planner UI + CSV Export)

```

---

## 3. Repository Structure

```text
Demand-Forecasting-Analysis/
├── .github/workflows/ci.yml    # Automated GitHub Actions pytest pipeline
├── api/app.py                  # FastAPI endpoints serving batch forecasts & order advice
├── configs/config.yaml         # Centralized splits, model hyperparameters & inventory policy
├── dashboard/app.py            # Interactive Streamlit planner dashboard & CSV exporter
├── notebooks/01_eda.ipynb      # Exploratory Data Analysis & written findings (up to d_1829)
├── src/
│   ├── data.py                 # Raw M5 reshaping, pre-listing filtering & Parquet builder
│   ├── features.py             # Leak-free feature engineering (>=28-day shift guarantee)
│   ├── metrics.py              # WAPE, Bias, and scale-normalized RMSSE evaluators
│   ├── baselines.py            # Naive Weekly & 28-Day Moving Average benchmarks
│   ├── train.py                # Rolling-origin validation tuning & untouched final test
│   ├── inventory.py            # Empirical safety stock & weekly order simulation engine
│   ├── predict.py              # Batch 28-day inference & restock order table generator
│   └── monitor.py              # Weekly production replay & champion-challenger gate
├── tests/
│   ├── test_leakage.py         # Verifies zero future sales leakage across 28-day horizon
│   ├── test_pipeline.py        # Validates simulation rounding, non-negativity & uniqueness
│   └── test_api.py             # Tests FastAPI routes on synthetic Parquet fixtures
├── Dockerfile                  # Containerized FastAPI deployment image
├── main.py                     # One-command end-to-end training & batch scoring pipeline
└── requirements.txt            # Pinned project dependencies

```

---

## 4. Exploratory Data Analysis Highlights (`CA_1` up to `d_1829`)

* **Zero Inflation:** **55.33%** of all active product-days record zero units sold (`HOBBIES`: 66.30%, `HOUSEHOLD`: 60.88%, `FOODS`: 46.99%), motivating a **Tweedie** loss objective.
* **Velocity Segmentation:** Out of 3,048 active SKUs up to `d_1829`, **232** are steady sellers (>80% active days), **2,314** are moderate (20%–80%), and **502** are intermittent (<20%).
* **Calendar & SNAP Effects:** Demand peaks on weekends (Saturday–Sunday ~2.08 avg units vs Wednesday ~1.35) and summer months (June–August); `snap_CA = 1` lifts `FOODS` volume noticeably.
* **Censored Demand / Stockout Streaks:** **77% of products (2,348 / 3,048)** experience a consecutive zero-sale streak of $\ge 30$ days (median max streak: 87 days), reflecting stockouts or seasonal delistings.

---

## 5. Model Evaluation (Untouched Final Test: `d_1914` – `d_1941`)

All models were tuned strictly on 3 rolling validation windows (`d_1830`–`d_1913`) before evaluating **once** on the held-out 28-day test horizon (`d_1914` – `d_1941`):

| Model | WAPE | Bias | RMSSE |
| --- | --- | --- | --- |
| Naive Weekly (Last 7 Days Repeat) | 0.8680 | +0.0556 | 0.9818 |
| Moving Average (Last 28 Days) | 0.7478 | -0.0453 | 0.7643 |
| **Tweedie LightGBM (`power=1.2, leaves=127`)** | **0.7331** | **-0.0503** | **0.7514** |

### Final Test Breakdown by Category & Horizon Week

* **By Category:**
* `FOODS`: **0.6605** WAPE (`0.7659` RMSSE) — strongest due to consistent weekend & SNAP cycles.
* `HOUSEHOLD`: **0.8442** WAPE (`0.7326` RMSSE).
* `HOBBIES`: **0.9610** WAPE (`0.7494` RMSSE) — highest variance due to 66.3% zero-sales days.


* **By Forecast Week:** Week 1 (`0.7274`), Week 2 (`0.7408`), Week 3 (`0.7301`), Week 4 (`0.7340`) — error remains stable across the full 28-day horizon without late-horizon collapse.

---

## 6. Simulated Inventory Order Results (`d_1914` – `d_1941`)

Using a weekly review policy ($\text{Order} = \lceil \max(0, \hat{D}_{9\text{d}} + SS - \text{OnHand} - \text{OnOrder}) \rceil$) with validation-calibrated critical-fractile safety stock ($SS = Q_{\frac{c_s}{c_s + c_h}}(e_{9\text{d}})$):

| Scenario | Policy | Shortage Units | Ending Leftover | Total Simulated Cost |
| --- | --- | --- | --- | --- |
| Balanced (`Shortage=3, Holding=1, LT=2d`) | Moving Avg 28 | 16,036.6 | 25,275.5 | 139,733.41 |
| **Balanced (`Shortage=3, Holding=1, LT=2d`)** | **Tweedie LGBM** | **14,460.7** | **23,105.3** | **128,846.54 (-7.8%)** |
| Base Case (`Shortage=5, Holding=1, LT=2d`) | Moving Avg 28 | 14,814.2 | 27,103.7 | 171,630.35 |
| **Base Case (`Shortage=5, Holding=1, LT=2d`)** | **Tweedie LGBM** | **13,316.1** | **24,902.1** | **157,791.42 (-8.1%)** |
| High Stockout Penalty (`Shortage=10, Holding=1`) | Moving Avg 28 | 13,539.8 | 29,338.0 | 240,084.17 |
| **High Stockout Penalty (`Shortage=10, Holding=1`)** | **Tweedie LGBM** | **12,047.8** | **26,928.7** | **218,037.92 (-9.2%)** |
| Longer Lead Time (`Shortage=5, Holding=1, LT=4d`) | Moving Avg 28 | 14,060.1 | 37,684.7 | 153,266.21 |
| **Longer Lead Time (`Shortage=5, Holding=1, LT=4d`)** | **Tweedie LGBM** | **13,181.6** | **35,016.5** | **139,860.86 (-8.7%)** |

> **Note:** All ordering results are simulated and ignore product perishability/spoilage, supplier pack sizes (MOQs), and shelf space limits.

---

## 7. Quickstart

### Local Setup & One-Command Pipeline

```bash
git clone [https://github.com/sayantandutta-18/Demand-Forecasting-Analysis.git](https://github.com/sayantandutta-18/Demand-Forecasting-Analysis.git)
cd Demand-Forecasting-Analysis
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

```

1. Place M5 CSVs (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) inside `data/raw/`.
2. Run unit & leakage tests:
```bash
pytest -v

```


3. Run the end-to-end training, MLflow logging, and batch forecast pipeline:
```bash
python main.py

```


4. Launch the FastAPI service & Streamlit Planner Dashboard:
```bash
uvicorn api.app:app --reload
streamlit run dashboard/app.py

```


5. Run weekly production monitoring replay:
```bash
python src/monitor.py

```



### Docker Build & Run

```bash
docker build -t ca1-demand-api .
docker run -p 8000:8000 -v ${PWD}/data:/app/data ca1-demand-api

```

---

## 8. Known Limitations & Future Roadmap (v2)

1. **Censored Demand:** M5 captures observed sales rather than true unconstrained demand; stockout periods appear as zero sales.
2. **Inventory Policy Simplifications:** Initial stock-on-hand is approximated from prior sales, and simulation omits spoilage, supplier case-pack multiples, and warehouse capacity constraints.
3. **Multi-Store Scaling (v2):** Extend from `CA_1` to all 10 M5 stores (`CA_1`–`WI_3`) with hierarchical reconciliation and direct quantile regression (`alpha = 0.83`) for asymmetric stockout protection.

```

---

Save korar por VS Code terminal-e ei 5-ta command run kore final push complete kore dao:

```powershell
python src/monitor.py
pytest -v
git add .
git commit -m "Week 10: add weekly monitoring replay, retraining gate, and complete README"
git push

```