WITH source AS (
    SELECT * FROM {{ source('raw_nyc_taxi', 'yellow_trips') }}
)

SELECT 
    VendorID AS vendor_id,
    tpep_pickup_datetime AS pickup_datetime,
    tpep_dropoff_datetime AS dropoff_datetime,
    passenger_count,
    trip_distance,
    RatecodeID AS ratecode_id,
    store_and_fwd_flag,
    PULocationID AS pu_location_id,
    DOLocationID AS do_location_id,
    payment_type,
    fare_amount,
    extra,
    mta_tax,
    tip_amount,
    tolls_amount,
    improvement_surcharge,
    total_amount,
    congestion_surcharge,
    Airport_fee AS airport_fee,

    DATEDIFF('second', tpep_pickup_datetime, tpep_dropoff_datetime) / 60.0 AS trip_duration_min,
    (payment_type = 0) AS is_flex_fare_schema,
    (fare_amount > 0 AND total_amount > 0) AS is_valid_fare
FROM source

WHERE 
    tpep_pickup_datetime >= TIMESTAMP '2024-01-01'
    AND tpep_pickup_datetime < TIMESTAMP '2024-04-01'
    AND tpep_dropoff_datetime > tpep_pickup_datetime
