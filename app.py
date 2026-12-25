"""Interactive Streamlit demo for NYC Yellow Taxi ETA prediction."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import load_artifact, predict_eta

PROJECT_ROOT = Path(__file__).resolve().parent
ZONE_CSV = PROJECT_ROOT / "data" / "raw" / "taxi_zone_lookup.csv"

DOW_OPTIONS = {
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
    "Sunday": 7,
}


@st.cache_resource
def get_artifact() -> dict:
    return load_artifact()


@st.cache_data
def load_zones() -> pd.DataFrame:
    df = pd.read_csv(ZONE_CSV)
    df = df[df["LocationID"] != 264].copy()
    df["label"] = (
        df["Zone"] + " (" + df["Borough"] + " — #" + df["LocationID"].astype(str) + ")"
    )
    return df.sort_values(["Borough", "Zone"]).reset_index(drop=True)


def main() -> None:
    st.set_page_config(
        page_title="NYC Taxi ETA Predictor",
        page_icon="🚕",
        layout="centered",
    )
    st.title("🚕 NYC Yellow Taxi — Real-Time ETA Predictor")
    st.caption(
        "Powered by **DuckDB + dbt Core + LightGBM** "
        "(trained on 9.12M NYC TLC 2024 Q1 trips | Test MAE: 2.98 min, R²: 0.843)."
    )

    artifact = get_artifact()
    zones_df = load_zones()
    label_to_id = dict(zip(zones_df["label"], zones_df["LocationID"]))
    labels = list(label_to_id.keys())

    # Default showcase route: JFK Airport (#132) -> Midtown Center (#161)
    default_pu = next((i for i, s in enumerate(labels) if "#132)" in s), 0)
    default_do = next((i for i, s in enumerate(labels) if "#161)" in s), 1)

    col1, col2 = st.columns(2)
    with col1:
        pu_label = st.selectbox("Pickup Zone", labels, index=default_pu)
    with col2:
        do_label = st.selectbox("Dropoff Zone", labels, index=default_do)

    pu_id = int(label_to_id[pu_label])
    do_id = int(label_to_id[do_label])

    # Estimate typical route distance from Train-only OD stats as a smart slider default
    od_key = pu_id * 1000 + do_id
    od_lookup = artifact.get("od_lookup", {})
    if od_key in od_lookup:
        rec = od_lookup[od_key]
        suggested_dist = round(
            float(rec["od_hist_speed_mph"]) * float(rec["od_hist_mean_min"]) / 60.0, 1
        )
        suggested_dist = min(max(suggested_dist, 0.5), 50.0)
    else:
        suggested_dist = 3.0

    col3, col4, col5 = st.columns(3)
    with col3:
        trip_distance = st.slider(
            "Estimated Route Distance (mi)", 0.5, 50.0, suggested_dist, 0.1
        )
    with col4:
        dow_name = st.selectbox("Day of Week", list(DOW_OPTIONS.keys()), index=4)
    with col5:
        pickup_hour = st.slider("Pickup Hour (0–23)", 0, 23, 18)

    result = predict_eta(
        pu_location_id=pu_id,
        do_location_id=do_id,
        trip_distance=trip_distance,
        pickup_hour=pickup_hour,
        pickup_dow=DOW_OPTIONS[dow_name],
        artifact=artifact,
    )

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Duration", f"{result['predicted_min']:.1f} min")
    m2.metric(
        "Expected Error Range",
        f"± {result['expected_mae_min']:.1f} min",
        result["scenario"],
    )
    m3.metric("Historical Route Speed", f"{result['od_hist_speed_mph']:.1f} mph")

    if result["od_seen"]:
        st.info(
            f"Historical Train-split OD prior: **{result['od_trip_count']:,} trips**, "
            f"smoothed mean duration **{result['od_hist_mean_min']:.1f} min**."
        )
    else:
        st.warning(
            "Unseen OD pair in Jan–Feb training data — fell back to global Bayesian priors."
        )


if __name__ == "__main__":
    main()