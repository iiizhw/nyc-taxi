
# Raw Data Quality Audit — NYC Yellow Taxi (2024 Q1)

All checks were executed directly on raw Parquet/CSV files via DuckDB pushdown
queries (no full-table Pandas load). See
[01_raw_data_audit.ipynb](../notebooks/01_raw_data_audit.ipynb) for reproducible SQL.

## 1. Dataset Volume & Timestamp Integrity

- **Source Files**: `yellow_tripdata_2024-01.parquet` (2,964,624 rows),
`2024-02.parquet` (3,007,526 rows), `2024-03.parquet` (3,582,628 rows).
- **Total Rows**: **9,554,778**
- **Observed Pickup Range**: `2002-12-31 22:17:10` to `2024-04-01 00:34:55`
- **Out-of-Window Records** (`pickup < 2024-01-01` or `pickup >= 2024-04-01`): **21
rows (0.0002%)** spanning `2002-12`, `2008-12`, `2009-01`, `2023-12`, and `2024-04`.

## 2. Trip Duration Anomalies & Quantiles (Target Variable Audit)

| Condition | Row Count | Share (%) |
| :--- | ---: | ---: |
| `duration_min <= 0` (dropoff <= pickup) | 2,801 | 0.0293% |
| `0 < duration_min < 1` | 106,723 | 1.1170% |
| `duration_min < 1` (total) | 109,524 | 1.1463% |
| `duration_min > 180` (> 3 hours) | 6,103 | 0.0639% |

- **Positive Duration Quantiles** (`duration_min > 0`):
    - `p01`: **0.73 min** | `p50` (median): **12.07 min** | `p90`: **29.90 min** |
    `p99`: **63.75 min** | `p99.9`: **116.07 min**
- **Takeaway**: 90% of valid trips finish within 30 minutes and 99.9% within ~2 hours
(`116.07 min`), supporting a `[1, 120]` min modeling window.

## 3. Distance & Fare Anomalies

| Anomaly Condition | Row Count | Share (%) | Likely Cause |
| :--- | ---: | ---: | :--- |
| `trip_distance <= 0` | 215,764 | 2.2582% | Immediate cancellations, flat-rate
trips, or GPS/odometer failure |
| `trip_distance > 100` miles | 252 | 0.0026% | Odometer spikes / corrupt GPS
telemetry |
| `fare_amount <= 0` | 139,596 | 1.4610% | Refunds, chargebacks, and disputed-ride
reversals |
| `total_amount <= 0` | 117,187 | 1.2265% | Reversal entries |
| `trip_distance = 0 AND fare_amount > 0` | 203,930 | 2.1343% | Mix of short
cancellations and broken odometers (e.g., 24-min trips with $19.80 fare & 0 miles) |

## 4. Payment Types & Tip Recording Bias

| `payment_type` | Label | Trip Count | Share (%) | Avg Fare ($) | Avg Tip ($) |
`tip_amount > 0` (%) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | Credit Card | 7,258,158 | 75.9636% | 18.80 | 4.21 | 94.8609% |
| 2 | Cash | 1,330,105 | 13.9208% | 17.87 | 0.00 | 0.0309% |
| 0 | Unknown / Flex Fare | 751,962 | 7.8700% | 19.01 | 0.92 | 20.3307% |
| 4 | Dispute | 152,587 | 1.5970% | 1.33 | 0.05 | 0.8041% |
| 3 | No Charge | 61,966 | 0.6485% | 6.33 | 0.01 | 0.4632% |

- **Critical DS Caveat**: Cash tips are not logged by NYC taximeters (`0.03%`
positive rate vs. `94.86%` for credit cards). Any downstream tip analysis or tip
prediction model must filter to `payment_type = 1`.

## 5. Missing Values & Zone Foreign Key Integrity

- **Structural NULL Cohort (`751,962` rows / `7.8700%`)**: `passenger_count`,
`RatecodeID`, `congestion_surcharge`, and `Airport_fee` all have the exact same NULL
count (**751,962**), matching `payment_type = 0` (2024 Flex Fare / third-party e-hail
schema). Core spatiotemporal and fare columns remain intact—**do not drop these rows
blindly in staging**.
- **Location Foreign Keys**:
    - `PULocationID` and `DOLocationID` have **0 NULLs** and **0 orphan IDs** against
    `taxi_zone_lookup.csv`.
    - Zone `264` = `Unknown / N/A` (missing GPS); Zone `265` = `Outside of NYC` (valid
    out-of-city trips).
    - Rows with `PULocationID IN (264, 265)`: **36,760 (0.3847%)**; `DOLocationID IN
    (264, 265)`: **84,879 (0.8883%)**; either end in `(264, 265)`: **95,875
    (1.0034%)**.

## 6. Two-Tier Cleaning Rules (Design Spec for dbt)

### Tier 1 — DE Staging Layer (`stg_yellow_trips`: preserve business truth)
1. Standardize all column names to `snake_case` (e.g., `VendorID` -> `vendor_id`,
`PULocationID` -> `pu_location_id`, `Airport_fee` -> `airport_fee`).
2. Keep records within the ingestion window (`2024-01-01 <= pickup_datetime <
2024-04-01`) — drops 21 out-of-range rows.
3. Enforce physical timestamp order (`dropoff_datetime > pickup_datetime`) — drops
2,801 non-positive duration rows.
4. **Retain** `payment_type = 0` (751,962 rows, flag `is_flex_fare_schema`),
negative/zero fares (flag `is_valid_fare`), and Zones `264`/`265` so downstream marts
decide task-specific filtering.

### Tier 2 — DS Feature Mart (`mart_trip_features`: ETA modeling cohort)
1. Valid trip duration: `trip_duration_min BETWEEN 1 AND 120` (removes cancellations
& forgotten meters while retaining >98.7% of valid trips).
2. Valid distance & fare: `trip_distance > 0 AND trip_distance <= 100`, `fare_amount > 0 AND total_amount > 0`.
3. Valid pickup/dropoff zones: exclude GPS-lost `264` (`pu_location_id != 264 AND
do_location_id != 264`), while retaining `265` (`Outside of NYC`).