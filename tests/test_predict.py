"""Unit tests for standalone ETA inference module (src/predict.py)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.predict import build_feature_row, load_artifact, predict_eta

FEATURE_COLS = [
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

class _DummyModel:
    """Lightweight stub replacing LightGBM Regressor for fast CI testing."""

    def __init__(self, pred_value: float) -> None:
        self.pred_value = pred_value

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.full(len(x), self.pred_value, dtype=np.float64)

@pytest.fixture
def mock_artifact() -> dict[str, Any]:
    od_stats = pd.DataFrame(
        [
            {
                "pu_location_id": 132,
                "do_location_id": 161,
                "od_trip_count": 12500,
                "od_hist_mean_min": 52.4,
                "od_hist_speed_mph": 20.6,
            },
            {
                "pu_location_id": 237,
                "do_location_id": 236,
                "od_trip_count": 48000,
                "od_hist_mean_min": 7.8,
                "od_hist_speed_mph": 8.5,
            },
        ]
    )
    od_lookup = {
        132 * 1000 + 161: {
            "od_trip_count": 12500,
            "od_hist_mean_min": 52.4,
            "od_hist_speed_mph": 20.6,
        },
        237 * 1000 + 236: {
            "od_trip_count": 48000,
            "od_hist_mean_min": 7.8,
            "od_hist_speed_mph": 8.5,
        },
    }
    return {
        "model_name": "dummy_lgbm",
        "model": _DummyModel(45.0),
        "use_log1p_target": False,
        "feature_cols": FEATURE_COLS,
        "categorical_cols": ["pu_location_id", "do_location_id"],
        "od_stats": od_stats,
        "od_lookup": od_lookup,
        "global_priors": {
            "global_mean_min": 15.2,
            "global_speed_mph": 11.4,
        },
    }

def test_build_feature_row_schema_and_values(mock_artifact: dict[str, Any]) -> None:
    x_row, context = build_feature_row(
        pu_location_id=132,
        do_location_id=161,
        trip_distance=18.0,
        pickup_hour=18,
        pickup_dow=5, #Friday
        artifact=mock_artifact,
    )

    assert list(x_row.columns) == mock_artifact["feature_cols"]
    assert len(x_row) == 1
    assert int(x_row.loc[0, "is_airport_pu"]) == 1
    assert int(x_row.loc[0, "is_airport_do"]) == 0
    assert int(x_row.loc[0, "is_weekend"]) == 0
    assert int(x_row.loc[0, "is_same_zone"]) == 0
    assert float(x_row.loc[0, "od_hist_mean_min"]) == pytest.approx(52.4, abs=1e-5)
    assert float(x_row.loc[0, "od_hist_speed_mph"]) == pytest.approx(20.6, abs=1e-5)

    assert context["od_seen"] is True
    assert context["od_trip_count"] == 12500
    assert context["od_hist_mean_min"] == pytest.approx(52.4, abs=1e-2)
    assert context["od_hist_speed_mph"] == pytest.approx(20.6, abs=1e-2)

def test_unseen_od_falls_back_to_global_priors(mock_artifact: dict[str, Any]) -> None:
    x_row, context = build_feature_row(
        pu_location_id=42,
        do_location_id=42,
        trip_distance=2.5,
        pickup_hour=12,
        pickup_dow=6, # Saturday
        artifact=mock_artifact,
    )

    priors = mock_artifact["global_priors"]
    assert context["od_seen"] is False
    assert context["od_trip_count"] == 0
    assert context["od_hist_mean_min"] == pytest.approx(priors["global_mean_min"], abs=1e-2)
    assert context["od_hist_speed_mph"] == pytest.approx(priors["global_speed_mph"], abs=1e-2)
    assert float(x_row.loc[0, "od_hist_mean_min"]) == pytest.approx(
        priors["global_mean_min"], abs=1e-5
    )
    assert float(x_row.loc[0, "od_hist_speed_mph"]) == pytest.approx(
        priors["global_speed_mph"], abs=1e-5
    )
    assert int(x_row.loc[0, "is_same_zone"]) == 1
    assert int(x_row.loc[0, "is_weekend"]) == 1

def test_hour_cyclical_encoding_continuity(mock_artifact: dict[str, Any]) -> None:
    x_midnight, _ = build_feature_row(
        pu_location_id=237,
        do_location_id=236,
        trip_distance=1.1,
        pickup_hour=0,
        pickup_dow=3,
        artifact=mock_artifact,
    )
    assert float(x_midnight.loc[0, "hour_sin"]) == pytest.approx(0.0, abs=1e-5)
    assert float(x_midnight.loc[0, "hour_cos"]) == pytest.approx(1.0, abs=1e-5)

    x_six_am, _ = build_feature_row(
        pu_location_id=237,
        do_location_id=236,
        trip_distance=1.1,
        pickup_hour=6,
        pickup_dow=3,
        artifact=mock_artifact,
    )
    assert float(x_six_am.loc[0, "hour_sin"]) == pytest.approx(1.0, abs=1e-5)
    assert float(x_six_am.loc[0, "hour_cos"]) == pytest.approx(0.0, abs=1e-5)

def test_predict_eta_raw_and_log1p_modes(mock_artifact: dict[str, Any]) -> None:
    # 1. Raw target mode + JFK airport scenario
    res_airport = predict_eta(
        pu_location_id=132,
        do_location_id=161,
        trip_distance=18.0,
        pickup_hour=18,
        pickup_dow=5,
        artifact=mock_artifact,
    )
    assert res_airport["predicted_min"] == pytest.approx(45.0, abs=1e-2)
    assert res_airport["scenario"] == "JFK / LGA Airport"
    assert res_airport["expected_mae_min"] == pytest.approx(5.6)

    # 2. Raw target mode + Late Night scenario (0-5h)
    res_night = predict_eta(
        pu_location_id=237,
        do_location_id=236,
        trip_distance=1.1,
        pickup_hour=3,
        pickup_dow=2,
        artifact=mock_artifact,
    )
    assert res_night["predicted_min"] == pytest.approx(45.0, abs=1e-2)
    assert res_night["scenario"] == "Late Night (0-5h)"
    assert res_night["expected_mae_min"] == pytest.approx(2.1)

    # 3. log1p target mode -> verify expm1 inverse transform
    mock_artifact["use_log1p_target"] = True
    mock_artifact["model"] = _DummyModel(float(np.log1p(25.0)))
    res_log = predict_eta(
        pu_location_id=237,
        do_location_id=236,
        trip_distance=3.0,
        pickup_hour=10,
        pickup_dow=3,
        artifact=mock_artifact,
    )
    assert res_log["predicted_min"] == pytest.approx(25.0, abs=1e-2)
    assert res_log["scenario"] == "Standard Urban"
    assert res_log["expected_mae_min"] == pytest.approx(2.8)

@pytest.mark.parametrize(
    ("pu_id", "do_id", "dist", "hour", "dow"),
    [
        (132, 161, 0.0, 18, 5),     # trip_distance == 0
        (132, 161, -2.0, 18, 5),    # negative trip_distance
        (132, 161, 5.0, 24, 5),     # pickup_hour out of range (>23)
        (132, 161, 5.0, -1, 5),     # pickup_hour out of range (<0)
        (132, 161, 5.0, 10, 0),     # pickup_dow == 0 (must be 1..7)
        (132, 161, 5.0, 10, 8),     # pickup_dow == 8
        (999, 161, 5.0, 10, 3),     # invalid pu_location_id
        (132, 0, 5.0, 10, 3),       # invalid do_location_id
    ],
)
def test_invalid_inputs_raise_value_error(
    mock_artifact: dict[str, Any],
    pu_id: int,
    do_id: int,
    dist: float,
    hour: int,
    dow: int,
) -> None:
    with pytest.raises(ValueError):
        build_feature_row(
            pu_location_id=pu_id,
            do_location_id=do_id,
            trip_distance=dist,
            pickup_hour=hour,
            pickup_dow=dow,
            artifact=mock_artifact,
        )

def test_load_artifact_missing_file_raises_not_found(tmp_path: Path) -> None:
    missing_path = tmp_path / "non_existent.joblib"
    with pytest.raises(FileNotFoundError):
        load_artifact(missing_path)