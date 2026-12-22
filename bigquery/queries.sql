-- Example analytical and geospatial queries (BigQuery Standard SQL)

-- 1. Revenue and utilisation by zone, last 30 days (partition pruning on session_date)
WITH per_zone AS (
  SELECT z.zone_name, COUNT(*) AS sessions, SUM(f.amount_inr) AS revenue_inr,
         SUM(f.duration_min) AS busy_min, COUNT(DISTINCT f.session_date) AS n_days
  FROM ev.fact_charging_session f
  JOIN ev.dim_station s USING (station_key)
  JOIN ev.dim_zone z USING (zone_key)
  WHERE f.session_date > DATE_SUB(CURRENT_DATE(), INTERVAL 30 DAY)
  GROUP BY z.zone_name),
capacity AS (
  SELECT z.zone_name, SUM(s.chargers) AS chargers
  FROM ev.dim_station s JOIN ev.dim_zone z USING (zone_key) GROUP BY z.zone_name)
SELECT p.zone_name, p.sessions, p.revenue_inr,
       ROUND(100 * p.busy_min / (c.chargers * 1440 * p.n_days), 1) AS utilisation_pct
FROM per_zone p JOIN capacity c USING (zone_name)
ORDER BY revenue_inr DESC;

-- 2. Fast chargers within 3 km of Manyata Tech Park, nearest first
SELECT station_id, name, power_kw,
       ROUND(ST_DISTANCE(location, ST_GEOGPOINT(77.6210, 13.0475)) / 1000, 2) AS distance_km
FROM ev.dim_station
WHERE power_kw >= 30 AND ST_DWITHIN(location, ST_GEOGPOINT(77.6210, 13.0475), 3000)
ORDER BY distance_km;

-- 3. Coverage gaps: stations whose nearest neighbour is more than 3 km away
SELECT a.station_id, MIN(ST_DISTANCE(a.location, b.location)) / 1000 AS nearest_neighbour_km
FROM ev.dim_station a JOIN ev.dim_station b ON a.station_id != b.station_id
GROUP BY a.station_id
HAVING nearest_neighbour_km > 3
ORDER BY nearest_neighbour_km DESC;

-- 4. Demand heat map by geohash cell (for Looker Studio)
SELECT SUBSTR(s.geohash6, 1, 5) AS cell, ST_CENTROID_AGG(s.location) AS centre, COUNT(*) AS sessions
FROM ev.fact_charging_session f JOIN ev.dim_station s USING (station_key)
GROUP BY cell ORDER BY sessions DESC;
