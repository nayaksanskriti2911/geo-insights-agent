-- Daily per-station demand with lag features for the forecast model
CREATE OR REPLACE TABLE ev.forecast_features AS
WITH daily AS (
  SELECT s.station_id, s.zone_key, s.chargers, s.power_kw, d.full_date,
         EXTRACT(DAYOFWEEK FROM d.full_date) AS dow, COUNT(f.session_id) AS sessions
  FROM ev.dim_station s CROSS JOIN ev.dim_date d
  LEFT JOIN ev.fact_charging_session f ON f.station_key = s.station_key AND f.date_key = d.date_key
  WHERE d.full_date <= CURRENT_DATE()
  GROUP BY 1, 2, 3, 4, 5, 6)
SELECT *,
  LAG(sessions, 1) OVER w AS lag1,
  LAG(sessions, 7) OVER w AS lag7,
  AVG(sessions) OVER (w ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS mean7
FROM daily
WINDOW w AS (PARTITION BY station_id ORDER BY full_date);
