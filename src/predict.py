"""Standalone ETA inference module decoupled from UI (pytest-ready)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "lgbm_eta_best.joblib"

# Training feature definition: EWR (#1), JFK (#132), LGA (#138)
AIRPORT_FEATURE_IDS = frozenset({1, 132, 138})
# Ticket #5 slice error analysis: JFK (#132), LGA (#138)
JFK_LGA_IDS = frozenset({132, 138})

def _build_od_lookup(od_stats: pd.DataFrame) -> dict[int, dict[str, int | float]]:
    """Convert Train-only OD stats DataFrame into an O(1) composite-key dict."""
    pu_ids = od_stats["pu_location_id"].to_numpy(dtype=np.int32)
    do_ids = od_stats["do_location_id"].to_numpy(dtype=np.int32)
    keys = (pu_ids * 1000 + do_ids).tolist()
    counts = od_stats["od_trip_count"].to_numpy(dtype=np.int64).tolist()
    means = od_stats["od_hist_mean_min"].to_numpy(dtype=np.float64).tolist()
    speeds = od_stats["od_hist_speed_mph"].to_numpy(dtype=np.float64).tolist()

    return {
        int(k): {
            "od_trip_count": int(c),
            "od_hist_mean_min": float(m),
            "od_hist_speed_mph": float(s),
        }
        for k, c, m, s in zip(keys, counts, means, speeds)
    }

def load_artifact(model_path: Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load joblib model artifact and pre-build O(1) OD lookup table."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    artifact: dict[str, Any] = joblib.load(path)
    if "od_lookup" not in artifact:
        od_stats = artifact.get("od_stats")
        if od_stats is not None and not od_stats.empty:
            artifact["od_lookup"] = _build_od_lookup(od_stats)
        else:
            artifact["od_lookup"] = {}
    return artifact

def _validate_inputs(
    pu_location_id: int,
    do_location_id: int,
    trip_distance: float,
    pickup_hour: int,
    pickup_dow: int,
) -> None:
    if not (1 <= pu_location_id <= 265):
        raise ValueError(f"pu_location_id must be in [1, 265], got {pu_location_id}")
    if not (1 <= do_location_id <= 265):
        raise ValueError(f"do_location_id must be in [1, 265], got {do_location_id}")
    if trip_distance <= 0:
        raise ValueError(f"trip_distance must be > 0, got {trip_distance}")
    if not (0 <= pickup_hour <= 23):
        raise ValueError(f"pickup_hour must be in [0, 23], got {pickup_hour}")
    if not (1 <= pickup_dow <= 7):
        raise ValueError(f"pickup_dow must be in [1, 7] (1=Mon..7=Sun), got {pickup_dow}")

def build_feature_row(
    pu_location_id: int,
    do_location_id: int,
    trip_distance: float,
    pickup_hour: int,
    pickup_dow: int,
    artifact: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build a 1-row feature DataFrame aligned with training schema + OD context."""
    pu_id = int(pu_location_id)
    do_id = int(do_location_id)
    dist = float(trip_distance)
    hour = int(pickup_hour)
    dow = int(pickup_dow)
    _validate_inputs(pu_id, do_id, dist, hour, dow)

    od_lookup = artifact.get("od_lookup")
    if od_lookup is None:
        od_stats = artifact.get("od_stats")
        od_lookup = _build_od_lookup(od_stats) if od_stats is not None else {}

    global_priors = artifact["global_priors"]
    od_key = pu_id * 1000 + do_id
    if od_key in od_lookup:
        rec = od_lookup[od_key]
        od_seen = True
        od_trip_count = int(rec["od_trip_count"])
        od_hist_mean_min = float(rec["od_hist_mean_min"])
        od_hist_speed_mph = float(rec["od_hist_speed_mph"])
    else:
        od_seen = False
        od_trip_count = 0
        od_hist_mean_min = float(global_priors["global_mean_min"])
        od_hist_speed_mph = float(global_priors["global_speed_mph"])

    angle = 2.0 * math.pi * hour / 24.0
    row_data: dict[str, np.ndarray] = {
        "trip_distance": np.array([dist], dtype=np.float32),
        "pu_location_id": np.array([pu_id], dtype=np.int32),
        "do_location_id": np.array([do_id], dtype=np.int32),
        "pickup_hour": np.array([hour], dtype=np.int16),
        "pickup_dow": np.array([dow], dtype=np.int16),
        "is_weekend": np.array([1 if dow in (6, 7) else 0], dtype=np.int8),
        "hour_sin": np.array([math.sin(angle)], dtype=np.float32),
        "hour_cos": np.array([math.cos(angle)], dtype=np.float32),
        "is_airport_pu": np.array([1 if pu_id in AIRPORT_FEATURE_IDS else 0], dtype=np.int8),
        "is_airport_do": np.array([1 if do_id in AIRPORT_FEATURE_IDS else 0], dtype=np.int8),
        "is_same_zone": np.array([1 if pu_id == do_id else 0], dtype=np.int8),
        "od_hist_mean_min": np.array([od_hist_mean_min], dtype=np.float32),
        "od_hist_speed_mph": np.array([od_hist_speed_mph], dtype=np.float32),
    }

    feature_cols: list[str] = artifact["feature_cols"]
    X_row = pd.DataFrame({col: row_data[col] for col in feature_cols})

    context = {
        "od_seen": od_seen,
        "od_trip_count": od_trip_count,
        "od_hist_mean_min": round(od_hist_mean_min, 2),
        "od_hist_speed_mph": round(od_hist_speed_mph, 2),
    }
    return X_row, context

def _resolve_uncertainty_hint(
    pu_location_id: int,
    do_location_id: int,
    pickup_hour: int,
) -> tuple[str, float]:
    """Map trip context to Ticket #5 slice-based MAE uncertainty reference."""
    if pu_location_id in JFK_LGA_IDS or do_location_id in JFK_LGA_IDS:
        return "JFK / LGA Airport", 5.6
    if 0 <= pickup_hour <= 5:
        return "Late Night (0-5h)", 2.1
    if 16 <= pickup_hour <= 19:
        return "Evening Rush (16-19h)", 2.7
    return "Standard Urban", 2.8

def predict_eta(
    pu_location_id: int,
    do_location_id: int,
    trip_distance: float,
    pickup_hour: int,
    pickup_dow: int,
    artifact: dict[str, Any],
) -> dict[str, Any]:
    """Run single-trip ETA prediction with slice-based uncertainty hint."""
    X_row, context = build_feature_row(
        pu_location_id=pu_location_id,
        do_location_id=do_location_id,
        trip_distance=trip_distance,
        pickup_hour=pickup_hour,
        pickup_dow=pickup_dow,
        artifact=artifact,
    )

    raw_pred = float(artifact["model"].predict(X_row)[0])
    pred_min = float(np.expm1(raw_pred)) if artifact.get("use_log1p_target", False) else raw_pred
    pred_min = float(np.clip(pred_min, 0.0, None))

    scenario, expected_mae_min = _resolve_uncertainty_hint(
        pu_location_id=int(pu_location_id),
        do_location_id=int(do_location_id),
        pickup_hour=int(pickup_hour),
    )

    return {
        "predicted_min": round(pred_min, 2),
        "scenario": scenario,
        "expected_mae_min": expected_mae_min,
        **context,
    }

if __name__ == "__main__":
    loaded_artifact = load_artifact()
    print(
        f"Loaded model: {loaded_artifact.get('model_name')} "
        f"(OD pairs cached: {len(loaded_artifact['od_lookup']):,})\n"
    )

    demo_cases = [
        {
            "desc": "JFK (#132) -> Midtown Center (#161), 18.0 mi, Fri 18:00",
            "params": {
                "pu_location_id": 132,
                "do_location_id": 161,
                "trip_distance": 18.0,
                "pickup_hour": 18,
                "pickup_dow": 5,
            },
        },
        {
            "desc": "Upper East Side South (#237) -> North (#236), 1.1 mi, Wed 10:00",
            "params": {
                "pu_location_id": 237,
                "do_location_id": 236,
                "trip_distance": 1.1,
                "pickup_hour": 10,
                "pickup_dow": 3,
            },
        },
    ]

    for case in demo_cases:
        res = predict_eta(**case["params"], artifact=loaded_artifact)
        print(f"Case: {case['desc']}")
        print(
            f"  -> ETA: {res['predicted_min']:.2f} min "
            f"(±{res['expected_mae_min']:.1f} min | {res['scenario']})"
        )
        print(
            f"  -> OD prior: seen={res['od_seen']}, n={res['od_trip_count']:,}, "
            f"mean={res['od_hist_mean_min']:.2f} min, speed={res['od_hist_speed_mph']:.2f} mph\n"
        )