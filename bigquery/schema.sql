-- BigQuery star schema for the Geo-Insights project (dataset: ev)
-- Mirrors the local SQLite warehouse in src/geo_insights/warehouse.py.

CREATE TABLE IF NOT EXISTS ev.dim_zone (
  zone_key INT64 NOT NULL,
  zone_name STRING NOT NULL,
  centre GEOGRAPHY
);

CREATE TABLE IF NOT EXISTS ev.dim_station (
  station_key INT64 NOT NULL,
  station_id STRING NOT NULL,
  name STRING,
  operator STRING,
  location GEOGRAPHY,            -- ST_GEOGPOINT(lon, lat)
  geohash6 STRING,               -- ST_GEOHASH(location, 6)
  zone_key INT64,
  chargers INT64,
  power_kw FLOAT64
)
CLUSTER BY geohash6;

CREATE TABLE IF NOT EXISTS ev.dim_date (
  date_key INT64 NOT NULL, full_date DATE, day_of_week STRING, is_weekend BOOL, month INT64, year INT64
);

CREATE TABLE IF NOT EXISTS ev.fact_charging_session (
  session_id STRING NOT NULL,
  station_key INT64,
  date_key INT64,
  session_date DATE,             -- partition column
  start_ts TIMESTAMP,
  end_ts TIMESTAMP,
  start_hour INT64,
  duration_min FLOAT64,
  energy_kwh FLOAT64,
  amount_inr NUMERIC,
  vehicle_type STRING,
  payment STRING
)
PARTITION BY session_date
CLUSTER BY station_key;

CREATE TABLE IF NOT EXISTS ev.stg_charging_session (
  session_id STRING, station_id STRING, start_ts STRING, end_ts STRING, date_key INT64, start_hour INT64,
  duration_min FLOAT64, energy_kwh FLOAT64, amount_inr FLOAT64, vehicle_type STRING, payment STRING
);

CREATE TABLE IF NOT EXISTS ev.quarantine (
  record_key STRING, reason STRING, record_json STRING,
  loaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP()
);

-- Idempotent load from staging (run after each Dataflow batch)
MERGE ev.fact_charging_session t
USING (
  SELECT s.session_id, d.station_key, s.date_key, DATE(TIMESTAMP(s.start_ts)) AS session_date,
         TIMESTAMP(s.start_ts) AS start_ts, TIMESTAMP(s.end_ts) AS end_ts, s.start_hour, s.duration_min,
         s.energy_kwh, CAST(s.amount_inr AS NUMERIC) AS amount_inr, s.vehicle_type, s.payment
  FROM ev.stg_charging_session s JOIN ev.dim_station d USING (station_id)
) src
ON t.session_id = src.session_id
WHEN MATCHED THEN UPDATE SET station_key = src.station_key, date_key = src.date_key, session_date = src.session_date,
  start_ts = src.start_ts, end_ts = src.end_ts, start_hour = src.start_hour, duration_min = src.duration_min,
  energy_kwh = src.energy_kwh, amount_inr = src.amount_inr, vehicle_type = src.vehicle_type, payment = src.payment
WHEN NOT MATCHED THEN INSERT ROW;
