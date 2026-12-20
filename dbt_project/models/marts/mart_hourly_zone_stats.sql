WITH trips AS (
    SELECT * FROM {{ ref('mart_trip_features') }}
)

SELECT
    pu_borough,
    is_weekend,
    pickup_hour,
    COUNT(*) AS trip_count,
    ROUND(AVG(trip_duration_min), 2) AS avg_duration_min,
    ROUND(MEDIAN(trip_duration_min), 2) AS median_duration_min,
    ROUND(AVG(trip_distance), 2) AS avg_distance_mi,
    ROUND(SUM(trip_distance) / (SUM(trip_duration_min) / 60.0), 2) AS avg_speed_mph,
    ROUND(AVG(tip_amount / fare_amount * 100.0) FILTER (WHERE payment_type = 1), 2) AS cc_avg_tip_pct
FROM trips
GROUP BY 
    pu_borough,
    is_weekend,
    pickup_hour
ORDER BY 
    pu_borough,
    is_weekend,
    pickup_hour  