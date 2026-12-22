"""Local star-schema warehouse (SQLite) that mirrors the BigQuery design in bigquery/schema.sql.

  dim_zone, dim_station, dim_date  ->  fact_charging_session
  plus quarantine (rejected rows with reasons) and etl_file_log (incremental bookkeeping)
"""
import json
import sqlite3
from datetime import date, timedelta

from .config import WAREHOUSE_DB, ZONES

DDL = """
CREATE TABLE IF NOT EXISTS dim_zone (
  zone_key INTEGER PRIMARY KEY, zone_name TEXT UNIQUE NOT NULL, centre_lat REAL, centre_lon REAL);
CREATE TABLE IF NOT EXISTS dim_station (
  station_key INTEGER PRIMARY KEY AUTOINCREMENT, station_id TEXT UNIQUE NOT NULL, name TEXT, operator TEXT,
  lat REAL, lon REAL, geohash6 TEXT, zone_key INTEGER REFERENCES dim_zone(zone_key), chargers INTEGER, power_kw REAL);
CREATE TABLE IF NOT EXISTS dim_date (
  date_key INTEGER PRIMARY KEY, full_date TEXT, day_of_week TEXT, is_weekend INTEGER, month INTEGER, year INTEGER);
CREATE TABLE IF NOT EXISTS fact_charging_session (
  session_id TEXT PRIMARY KEY, station_key INTEGER REFERENCES dim_station(station_key),
  date_key INTEGER REFERENCES dim_date(date_key), start_ts TEXT, end_ts TEXT, start_hour INTEGER,
  duration_min REAL, energy_kwh REAL, amount_inr REAL, vehicle_type TEXT, payment TEXT);
CREATE INDEX IF NOT EXISTS ix_fact_date ON fact_charging_session(date_key);
CREATE INDEX IF NOT EXISTS ix_fact_station ON fact_charging_session(station_key);
CREATE TABLE IF NOT EXISTS quarantine (
  id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, source_file TEXT, record_key TEXT, reason TEXT, record_json TEXT,
  UNIQUE(source, record_key, reason, source_file));
CREATE TABLE IF NOT EXISTS etl_file_log (
  source_file TEXT PRIMARY KEY, rows_read INTEGER, rows_loaded INTEGER, rows_rejected INTEGER, rows_duplicate INTEGER);
"""


def connect(path=WAREHOUSE_DB):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(DDL)
    con.executemany("INSERT OR IGNORE INTO dim_zone(zone_key, zone_name, centre_lat, centre_lon) VALUES (?,?,?,?)",
                    [(i + 1, z, *ZONES[z]) for i, z in enumerate(ZONES)])
    return con


def ensure_dates(con, start: date, end: date):
    rows, d = [], start
    while d <= end:
        rows.append((int(d.strftime("%Y%m%d")), d.isoformat(), d.strftime("%A"), int(d.weekday() >= 5), d.month, d.year))
        d += timedelta(days=1)
    con.executemany("INSERT OR IGNORE INTO dim_date VALUES (?,?,?,?,?,?)", rows)


def upsert_stations(con, stations):
    """Type-1 upsert: station_key stays stable, attributes are overwritten."""
    zone_key = dict(con.execute("SELECT zone_name, zone_key FROM dim_zone"))
    con.executemany(
        """INSERT INTO dim_station(station_id, name, operator, lat, lon, geohash6, zone_key, chargers, power_kw)
           VALUES (:station_id, :name, :operator, :lat, :lon, :geohash6, :zk, :chargers, :power_kw)
           ON CONFLICT(station_id) DO UPDATE SET name=excluded.name, operator=excluded.operator, lat=excluded.lat,
             lon=excluded.lon, geohash6=excluded.geohash6, zone_key=excluded.zone_key,
             chargers=excluded.chargers, power_kw=excluded.power_kw""",
        [{**s, "zk": zone_key[s["zone"]]} for s in stations])


def upsert_sessions(con, sessions):
    """Idempotent MERGE on session_id: replaying a file never creates duplicates."""
    keys = dict(con.execute("SELECT station_id, station_key FROM dim_station"))
    con.executemany(
        """INSERT INTO fact_charging_session(session_id, station_key, date_key, start_ts, end_ts, start_hour,
             duration_min, energy_kwh, amount_inr, vehicle_type, payment)
           VALUES (:session_id, :sk, :date_key, :start_ts, :end_ts, :start_hour, :duration_min, :energy_kwh,
             :amount_inr, :vehicle_type, :payment)
           ON CONFLICT(session_id) DO UPDATE SET station_key=excluded.station_key, date_key=excluded.date_key,
             start_ts=excluded.start_ts, end_ts=excluded.end_ts, start_hour=excluded.start_hour,
             duration_min=excluded.duration_min, energy_kwh=excluded.energy_kwh, amount_inr=excluded.amount_inr,
             vehicle_type=excluded.vehicle_type, payment=excluded.payment""",
        [{**s, "sk": keys[s["station_id"]]} for s in sessions])


def quarantine(con, source, source_file, rejected):
    con.executemany(
        "INSERT OR IGNORE INTO quarantine(source, source_file, record_key, reason, record_json) VALUES (?,?,?,?,?)",
        [(source, source_file, r.get("session_id") or r.get("station_id"), reason, json.dumps(r)) for r, reason in rejected])
