SELECT
    pickup_datetime,
    trip_duration_min,
    trip_distance,
    pu_location_id,
    do_location_id
FROM {{ ref('mart_trip_features') }}
WHERE
    trip_duration_min < 1
    OR trip_duration_min > 120
    OR trip_distance <= 0
    OR trip_distance > 100
    OR pu_location_id = 264
    OR do_location_id = 264
