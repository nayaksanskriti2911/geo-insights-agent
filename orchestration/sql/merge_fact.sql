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
