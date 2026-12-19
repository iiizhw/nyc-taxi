WITH trips AS (
    SELECT * FROM {{ ref('stg_yellow_trips') }}   
),

zones AS (
    SELECT * FROM {{ ref('stg_taxi_zones') }}
)

SELECT
    t.vendor_id,
    t.pickup_datetime,
    t.dropoff_datetime,
    t.passenger_count,
    t.trip_distance,
    t.ratecode_id,
    t.store_and_fwd_flag,
    t.pu_location_id,
    t.do_location_id,
    t.payment_type,
    t.fare_amount,
    t.extra,
    t.mta_tax,
    t.tip_amount,
    t.tolls_amount,
    t.improvement_surcharge,
    t.total_amount,
    t.congestion_surcharge,
    t.airport_fee,
    t.trip_duration_min,
    t.is_flex_fare_schema,
    t.is_valid_fare,

    pu_zones.borough AS pu_borough,
    pu_zones.zone_name AS pu_zone,
    pu_zones.service_zone AS pu_service_zone,
    do_zones.borough AS do_borough,
    do_zones.zone_name AS do_zone,
    do_zones.service_zone AS do_service_zone,

    CAST(pickup_datetime AS DATE) AS pickup_date,
    EXTRACT(HOUR FROM pickup_datetime) AS pickup_hour,
    EXTRACT(ISODOW FROM pickup_datetime) AS pickup_dow,
    EXTRACT(ISODOW FROM pickup_datetime) IN (6, 7) AS is_weekend
FROM trips AS t
LEFT JOIN zones AS pu_zones
    ON t.pu_location_id = pu_zones.location_id
LEFT JOIN zones AS do_zones
    ON t.do_location_id = do_zones.location_id
WHERE
    t.trip_duration_min BETWEEN 1 AND 120
    AND t.trip_distance > 0 
    AND t.trip_distance <= 100
    AND t.is_valid_fare = TRUE
    AND t.pu_location_id != 264 
    AND t.do_location_id != 264
