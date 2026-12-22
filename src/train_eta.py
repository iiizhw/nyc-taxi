"""End-to-end ETA prediction training pipeline (Ridge vs LightGBM vs LightGBM+log1p)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "warehouse" / "nyc_taxi.duckdb"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "lgbm_eta_best.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "docs" / "model_metrics.json"

# Bayesian smoothing prior weights
OD_SMOOTHING_M = 20.0

RIDGE_FEATURES = [
    "trip_distance",
    "hour_sin",
    "hour_cos",
    "is_weekend",
    "is_airport_pu",
    "is_airport_do",
]

LGBM_FEATURES = [
    "trip_distance",
    "pu_location_id",
    "do_location_id",
    "pickup_hour",
    "pickup_dow",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "is_airport_pu",
    "is_airport_do",
    "is_same_zone",
    "od_hist_mean_min",
    "od_hist_speed_mph",
]

CATEGORICAL_FEATURES = ["pu_location_id", "do_location_id"]

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate NYC Taxi ETA models.")
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Fraction of rows to sample in (0, 1], e.g. 0.2 fast dev run (default: 1.0)",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Path to DuckDB warehouse file",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for best joblib artifact",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Output path for model evaluation metrics JSON",
    )
    return parser.parse_args()

def load_data_from_duckdb(db_path: Path, sample_frac: float) -> pd.DataFrame:
    """Push feature extraction, downcasting, time-split tagging, and sampling into DuckDB."""
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB warehouse not found: {db_path}")

    sample_clause = ""
    if sample_frac < 1.0:
        sample_pct = sample_frac * 100.0
        sample_clause = f"USING SAMPLE {sample_pct:.6f} PERCENT (bernoulli, 42)"

    query = f"""
        SELECT
            CAST(trip_duration_min AS FLOAT) AS trip_duration_min,
            CAST(trip_distance AS FLOAT) AS trip_distance,
            CAST(pu_location_id AS INTEGER) AS pu_location_id,
            CAST(do_location_id AS INTEGER) AS do_location_id,
            CAST(pickup_hour AS SMALLINT) AS pickup_hour,
            CAST(pickup_dow AS SMALLINT) AS pickup_dow,
            CAST(is_weekend AS TINYINT) AS is_weekend,
            CAST(SIN(2.0 * PI() * pickup_hour / 24.0) AS FLOAT) AS hour_sin,
            CAST(COS(2.0 * PI() * pickup_hour / 24.0) AS FLOAT) AS hour_cos,
            CAST(CASE WHEN pu_location_id IN (1, 132, 138) THEN 1 ELSE 0 END AS TINYINT) AS is_airport_pu,
            CAST(CASE WHEN do_location_id IN (1, 132, 138) THEN 1 ELSE 0 END AS TINYINT) AS is_airport_do,
            CAST(CASE WHEN pu_location_id = do_location_id THEN 1 ELSE 0 END AS TINYINT) AS is_same_zone,
            CAST(
                CASE
                    WHEN pickup_date < DATE '2024-03-01' THEN 0
                    WHEN pickup_date < DATE '2024-03-16' THEN 1
                    ELSE 2
                END AS TINYINT
            ) AS split_id
        FROM main.mart_trip_features
        {sample_clause}
    """

    t0 = time.perf_counter()
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.sql(query).df()
    finally:
        con.close()

    elapsed = time.perf_counter() - t0
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    print(f"[LOAD] Loaded {len(df):,} rows in {elapsed:.2f}s (DataFrame RAM: {mem_mb:.1f} MB)")
    return df

def compute_train_od_stats(
    train_df: pd.DataFrame,
    smoothing_m: float = OD_SMOOTHING_M,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute smoothed historical OD mean duration and weighted speed using Train split ONLY."""
    global_mean_min = float(train_df["trip_duration_min"].mean())
    total_dist = float(train_df["trip_distance"].sum())
    total_dur_hr = float(train_df["trip_duration_min"].sum()) / 60.0
    global_speed_mph = total_dist / total_dur_hr

    grouped = (
        train_df.groupby(["pu_location_id", "do_location_id"], sort=False)
        .agg(
            od_trip_count=("trip_duration_min", "size"),
            sum_dur_min=("trip_duration_min", "sum"),
            sum_dist_mi=("trip_distance", "sum"),
        )
        .reset_index()
    )

    raw_speed_mph = grouped["sum_dist_mi"] / (grouped["sum_dur_min"] / 60.0)

    grouped["od_hist_mean_min"] = (
        (grouped["sum_dur_min"] + smoothing_m * global_mean_min)
        / (grouped["od_trip_count"] + smoothing_m)
    ).astype(np.float32)
    grouped["od_hist_speed_mph"] = (
        (raw_speed_mph * grouped["od_trip_count"] + smoothing_m * global_speed_mph)
        / (grouped["od_trip_count"] + smoothing_m)
    ).astype(np.float32)

    od_stats = grouped[
        ["pu_location_id", "do_location_id", "od_trip_count", "od_hist_mean_min", "od_hist_speed_mph"]
    ].copy()
    global_priors = {
        "global_mean_min": round(global_mean_min, 4),
        "global_speed_mph": round(global_speed_mph, 4),
    }
    print(
        f"[OD] Built Train-only stats for {len(od_stats):,} OD pairs "
        f"(global_mean={global_mean_min:.2f} min, global_speed={global_speed_mph:.2f} mph)"
    )
    return od_stats, global_priors

def attach_od_features(
    df: pd.DataFrame,
    od_stats: pd.DataFrame,
    global_priors: dict[str, float],
) -> None:
    """In-place map OD historical features via composite integer key to minimize peak memory."""
    od_keys = od_stats["pu_location_id"].to_numpy(dtype=np.int32) * 1000 + od_stats[
        "do_location_id"
    ].to_numpy(dtype=np.int32)
    mean_lookup = pd.Series(od_stats["od_hist_mean_min"].to_numpy(dtype=np.float32), index=od_keys)
    speed_lookup = pd.Series(od_stats["od_hist_speed_mph"].to_numpy(dtype=np.float32), index=od_keys)

    row_keys = pd.Series(
        df["pu_location_id"].to_numpy(dtype=np.int32) * 1000
        + df["do_location_id"].to_numpy(dtype=np.int32),
        index=df.index,
    )
    df["od_hist_mean_min"] = (
        row_keys.map(mean_lookup).fillna(global_priors["global_mean_min"]).astype(np.float32)
    )
    df["od_hist_speed_mph"] = (
        row_keys.map(speed_lookup).fillna(global_priors["global_speed_mph"]).astype(np.float32)
    )

def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 on original minute scale."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }

def train_ridge_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Model 1: Standardized Ridge Regression baseline on basic numerical features."""
    print("\n=== Model 1: Ridge Baseline ===")
    t0 = time.perf_counter()
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0, random_state=42)),
        ]
    )
    model.fit(train_df[RIDGE_FEATURES], train_df["trip_duration_min"])
    preds = np.clip(model.predict(test_df[RIDGE_FEATURES]), 0.0, None)
    elapsed = time.perf_counter() - t0

    metrics = evaluate_predictions(test_df["trip_duration_min"].to_numpy(), preds)
    metrics["train_time_sec"] = round(elapsed, 2)
    print(
        f"[Ridge] Test MAE={metrics['mae']:.4f} | RMSE={metrics['rmse']:.4f} "
        f"| R2={metrics['r2']:.4f} ({elapsed:.1f}s)"
    )
    return {"model": model, "metrics": metrics}

def train_lightgbm_model(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_log1p: bool,
) -> dict[str, Any]:
    """Train LightGBM regressor on raw target y or log1p(y) with Valid early stopping."""
    tag = "LightGBM + log1p(y)" if use_log1p else "LightGBM (raw y)"
    print(f"\n=== Model: {tag} ===")
    t0 = time.perf_counter()

    y_train = train_df["trip_duration_min"].to_numpy()
    y_valid = valid_df["trip_duration_min"].to_numpy()
    y_test = test_df["trip_duration_min"].to_numpy()

    if use_log1p:
        y_train_fit = np.log1p(y_train)
        y_valid_fit = np.log1p(y_valid)
    else:
        y_train_fit = y_train
        y_valid_fit = y_valid

    model = lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=63,
        n_jobs=-1,
        random_state=42,
        verbosity=-1,
    )

    model.fit(
        train_df[LGBM_FEATURES],
        y_train_fit,
        eval_X=(valid_df[LGBM_FEATURES],),
        eval_y=(y_valid_fit,),
        eval_metric="rmse",
        categorical_feature=CATEGORICAL_FEATURES,
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=100),
        ],
    )

    raw_valid_preds = model.predict(valid_df[LGBM_FEATURES])
    valid_preds = np.expm1(raw_valid_preds) if use_log1p else raw_valid_preds
    valid_preds = np.clip(valid_preds, 0.0, None)
    valid_metrics = evaluate_predictions(y_valid, valid_preds)

    raw_test_preds = model.predict(test_df[LGBM_FEATURES])
    test_preds = np.expm1(raw_test_preds) if use_log1p else raw_test_preds
    test_preds = np.clip(test_preds, 0.0, None)
    elapsed = time.perf_counter() - t0

    metrics = evaluate_predictions(y_test, test_preds)
    metrics["valid_mae"] = valid_metrics["mae"]
    metrics["valid_rmse"] = valid_metrics["rmse"]
    metrics["best_iteration"] = int(model.best_iteration_)
    metrics["train_time_sec"] = round(elapsed, 2)
    print(
        f"[{tag}] Valid MAE={metrics['valid_mae']:.4f} | "
        f"Test MAE={metrics['mae']:.4f} | Test RMSE={metrics['rmse']:.4f} "
        f"| R2={metrics['r2']:.4f} | best_iter={metrics['best_iteration']} ({elapsed:.1f}s)"
    )
    return {"model": model, "metrics": metrics}

def print_summary_table(results: dict[str, dict[str, Any]]) -> None:
    print("\n================ Test Set Comparison ================")
    print(f"{'Model':<22} {'MAE (min)':>10} {'RMSE (min)':>11} {'R2':>8} {'Time (s)':>10}")
    print("-" * 65)
    for name, m in results.items():
        print(
            f"{name:<22} {m['mae']:>10.4f} {m['rmse']:>11.4f} "
            f"{m['r2']:>8.4f} {m['train_time_sec']:>10.2f}"           
        )
    print("=====================================================")

def main() -> None:
    args = parse_args()
    if not (0.0 < args.sample_frac <= 1.0):
        raise ValueError(f"--sample-frac must be in (0, 1], got {args.sample_frac}")

    print(f"=== Step 1: Loading features (sample_frac={args.sample_frac}) ===")
    df = load_data_from_duckdb(args.db_path, args.sample_frac)

    train_df = df.loc[df["split_id"] == 0].drop(columns=["split_id"]).copy()
    valid_df = df.loc[df["split_id"] == 1].drop(columns=["split_id"]).copy()
    test_df = df.loc[df["split_id"] == 2].drop(columns=["split_id"]).copy()
    del df
    gc.collect()

    split_counts = {
        "train": int(len(train_df)),
        "valid": int(len(valid_df)),
        "test": int(len(test_df)),
    }
    print(
        f"[SPLIT] Train (Jan-Feb): {split_counts['train']:,} | "
        f"Valid (Mar 1-15): {split_counts['valid']:,} | "
        f"Test (Mar 16-31): {split_counts['test']:,}"
    )

    print("\n=== Step 2: Computing Train-only OD historical encodings ===")
    od_stats, global_priors = compute_train_od_stats(train_df, smoothing_m=OD_SMOOTHING_M)
    for split_df in (train_df, valid_df, test_df):
        attach_od_features(split_df, od_stats, global_priors)

    print("\n=== Step 3: Training & evaluating 3 models ===")
    ridge_res = train_ridge_baseline(train_df, test_df)
    lgbm_raw_res = train_lightgbm_model(train_df, valid_df, test_df, use_log1p=False)
    lgbm_log_res = train_lightgbm_model(train_df, valid_df, test_df, use_log1p=True)

    all_metrics = {
        "ridge_baseline": ridge_res["metrics"],
        "lgbm_raw": lgbm_raw_res["metrics"],
        "lgbm_log1p": lgbm_log_res["metrics"],
    }
    print_summary_table(all_metrics)

    if lgbm_log_res["metrics"]["valid_mae"] <= lgbm_raw_res["metrics"]["valid_mae"]:
        best_name = "lgbm_log1p"
        best_model = lgbm_log_res["model"]
        best_use_log1p = True
    else:
        best_name = "lgbm_raw"
        best_model = lgbm_raw_res["model"]
        best_use_log1p = False

    print(f"\n=== Step 4: Saving artifacts (best model by Valid MAE: {best_name}) ===")
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model_name": best_name,
        "model": best_model,
        "use_log1p_target": best_use_log1p,
        "feature_cols": LGBM_FEATURES,
        "categorical_cols": CATEGORICAL_FEATURES,
        "od_stats": od_stats,
        "global_priors": global_priors,
        "smoothing_m": OD_SMOOTHING_M,
        "sample_frac": args.sample_frac,
    }
    joblib.dump(artifact, args.model_out, compress=3)
    model_size_mb = args.model_out.stat().st_size / (1024 * 1024)
    print(f"[OK] Saved model artifact -> {args.model_out} ({model_size_mb:.2f} MB)")

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sample_frac": args.sample_frac,
        "split_counts": split_counts,
        "selection_metric": "valid_mae",
        "best_model": best_name,
        "od_global_priors": global_priors,
        "models": all_metrics,
    }
    args.metrics_out.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[OK] Saved metrics JSON  -> {args.metrics_out}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[ERROR] Training pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)