# NYC Yellow Taxi — End-to-End Modern Data Stack & ETA Prediction Platform

An end-to-end **Data Engineering + Data Science** platform built on 9.55M rows of
official NYC TLC Yellow Taxi Parquet trip records (2024 Q1), combining **DuckDB + dbt
Core** lakehouse modeling with a **leakage-free LightGBM ETA prediction pipeline**.

## Architecture

```text
NYC TLC Official CDN (Monthly Parquet + Zone CSV)
    └──▶ Python Idempotent Ingest (src/ingest.py: streaming, atomic rename, backfill-ready)
            └──▶ DuckDB External Sources + dbt Core (dbt_project/: 4 models, 15 data tests)
                ├──▶ Staging Views: stg_yellow_trips, stg_taxi_zones (Tier 1 cleaning)
                └──▶ Materialized Marts: mart_trip_features (9.12M rows), mart_hourly_zone_stats
                        ├──▶ Spatiotemporal EDA (notebooks/02_spatiotemporal_eda.ipynb)
                        └──▶ ML ETA Pipeline (src/train_eta.py + notebooks/03_model_error_analysis.ipynb)
```

## Data Engineering & Quality Highlights

- **Zero-Copy Lakehouse Audit (`9.55M` rows)**: Audited 3 monthly Parquet files
(`~153 MB`, `9,554,778` rows) directly via DuckDB predicate pushdown without
full-table Pandas memory loads (see [data_audit.md]docs/data_audit.md).
- **Structural NULL Discovery**: Identified an exact `751,962`-row (`7.87%`) cohort
where `passenger_count`, `RatecodeID`, `congestion_surcharge`, and `Airport_fee` are
simultaneously NULL—matching `payment_type = 0` (2024 Flex Fare / third-party e-hail
schema). Preserved these trips in staging via an explicit flag
(`is_flex_fare_schema`) rather than blindly dropping ~8% of valid traffic.
- **Two-Tier dbt Modeling & Quality Gates**: Built `staging` views (Tier 1: schema
normalization, window/timestamp integrity) and `mart` tables (Tier 2: `9,124,206`
clean rows / `95.49%` retention in a `329 MB` DuckDB warehouse) validated by 15
automated generic & singular dbt data tests executing in ~2 seconds.
- **Memory-Efficient Feature Loading**: Downcast numeric features in DuckDB SQL
(`FLOAT` / `SMALLINT` / `TINYINT`) and mapped Train-only smoothed OD encodings via
composite integer keys (`pu * 1000 + do`), loading `9.12M` rows in **0.37s** using
only **287 MB RAM**.

## Machine Learning: Trip Duration (ETA) Prediction

- **Leakage Prevention**: Strictly excluded post-trip fields (`dropoff_datetime`,
`fare_amount`, `tip_amount`, `total_amount`, `payment_type`); treated `trip_distance`
as a proxy for navigation estimated route distance.
- **Time-Based Split (No Future Leakage)**:
    - **Train**: Jan 1 – Feb 29, 2024 (`5,716,483` trips) — used exclusively to fit
    models and compute Bayesian-smoothed (`m = 20`) historical OD duration & weighted
    speed encodings (`31,006` OD pairs).
    - **Valid**: Mar 1 – Mar 15, 2024 (`1,662,226` trips) — used for early stopping and
    model selection (`valid_mae`).
    - **Test**: Mar 16 – Mar 31, 2024 (`1,745,497` trips) — blind final evaluation.

### Model Benchmark (Full 9.12M Dataset)

| Model | Valid MAE (min) | Test MAE (min) | Test RMSE (min) | Test R² | Train Time |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Ridge Baseline** | — | 4.7742 | 7.2994 | 0.6686 | 0.3s |
| **LightGBM (raw `y`)** *(Selected)* | **2.8974** | **2.9798** | **5.0238** | **0.8430** | 57.7s |
| **LightGBM + `log1p(y)`** | 2.9307 | 2.9819 | 5.1703 | 0.8337 | 69.8s |

- **Key Result**: LightGBM reduced Test MAE by **37.6%** and RMSE by **31.2%** over
the Ridge baseline, achieving **P50 absolute error of 1.83 min** and **P90 of 6.48
min**. Raw `y` outperformed `log1p(y)` on RMSE due to Jensen's inequality bias on
right-skewed long trips.

## Key Analytical & Error Analysis Insights

1. **Divergent Spatiotemporal Traffic Regimes**: Normalizing for weekday vs. weekend
counts reveals weekday commuting peaks at 18:00 (~7,100 trips/hr) and slowest speeds
at 17:00 (**8.78 mph**), vs. weekend midnight surges (~5,200 trips/hr). Airport
pickups run >2x faster (`JFK 24.14 mph`, `LGA 20.53 mph`) than Manhattan streets
(`10.43 mph`).
2. **Feature Drivers & Collinearity**: `trip_distance` (68.70%) plus Train-only OD
encodings `od_hist_mean_min` (15.84%) and `od_hist_speed_mph` (3.08%) account for
**87.6%** of total Gain. Explicit airport flags show low gain because
high-cardinality `pu/do_location_id` and OD encodings absorb the regime signal.
3. **Temporal Concept Drift**: Calibration reveals a `-0.57 min` global
underestimation bias on late-March trips (widening to `-4.9 min` in the 60–80 min
bin), driven by a **+20% March demand surge** (3.58M vs. 2.96M–3.01M in Jan–Feb)
causing heavier spring congestion.
4. **Error Bottlenecks & v2 Roadmap**: Late-night (`MAE 2.11m`) and Manhattan
rush-hour (`MAE 2.67m`) trips are well-calibrated, while **JFK / LGA Airport trips**
(`9.53%` share) show the highest error (`MAE 5.59m`, `RMSE 8.44m`, `Bias -2.73m`).
Next iterations should add **rolling 30–60 min corridor speed lag features**,
**hourly weather/holiday signals**, and **rolling window retraining**.

## Visual Highlights

![dbt Lineage Graph](docs/images/dbt_lineage.png)

### 1. Manhattan 24-Hour Demand & Congestion Speed Regimes
![Manhattan Demand and Speed](docs/images/manhattan_demand_speed.png)

### 2. LightGBM Prediction Calibration & Residual Distribution (1.75M Test Trips)
![LightGBM Calibration and Residuals](docs/images/lgbm_calibration_residuals.png)

### 3. Slice-Based Error Analysis (Duration & Spatiotemporal Scenarios)
![LightGBM Slice Errors](docs/images/lgbm_slice_errors.png)

## Project Structure

```text
nyc-taxi/
├── src/
│   ├── ingest.py                               # Idempotent streaming Parquet & CSV downloader
│   └── train_eta.py                            # Time-split Ridge vs LightGBM training pipeline
├── dbt_project/
│   ├── dbt_project.yml                         # dbt Core project configuration
│   ├── profiles.yml                            # Local DuckDB adapter profile
│   ├── models/
│   │   ├── staging/                            # Tier 1 views (stg_yellow_trips, stg_taxi_zones) + sources/tests
│   │   └── marts/                              # Tier 2 tables (mart_trip_features, mart_hourly_zone_stats) + tests
│   └── tests/
│       └── assert_valid_feature_ranges.sql     # Custom singular data quality gate
├── notebooks/
│   ├── 01_raw_data_audit.ipynb                 # 9.55M-row DuckDB pushdown audit
│   ├── 02_spatiotemporal_eda.ipynb             # Weekday/weekend demand, speed & airport regimes
│   └── 03_model_error_analysis.ipynb           # Feature importance, calibration & slice errors
├── docs/
│   ├── data_audit.md                           # Quantified anomaly audit & two-tier cleaning spec
│   ├── model_metrics.json                      # Reproducible model benchmark metrics
│   └── images/                                 # Exported showcase charts
├── Makefile                                    # One-command pipeline orchestration
├── requirements.txt
└── README.md
```

## How to Reproduce

```bash
# 1. Setup Python 3.13 virtual environment (macOS requires libomp for LightGBM)
brew install libomp
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full end-to-end pipeline (Ingest 2024 Q1 -> dbt build & tests -> Train LightGBM)
make all

# Optional: fast 20% sample dev run, or launch interactive dbt Lineage Docs
make train-dev
make dbt-docs
```