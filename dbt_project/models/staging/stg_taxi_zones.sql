WITH source AS (
    SELECT * FROM {{ source('raw_nyc_taxi', 'taxi_zones') }}
)

SELECT 
    CAST(LocationID AS INTEGER) AS location_id,
    Borough AS borough,
    Zone AS zone_name,
    service_zone
FROM source
