"""Pure validation and cleaning functions.

The same functions are used by the local pipeline (pipeline.py) and by the Apache Beam /
Dataflow pipeline (dataflow/beam_pipeline.py), so the logic is tested once and runs in both places.
Each function returns (record, None) when valid or (None, reason) when the record must be quarantined.
"""
from datetime import datetime

from .config import MAX_ENERGY_KWH, MAX_SESSION_MIN
from .geo import geohash_encode, in_bbox, nearest_zone


def clean_station(raw: dict):
    lat, lon = raw.get("lat"), raw.get("lon")
    if not raw.get("station_id"):
        return None, "missing_station_id"
    if not in_bbox(lat, lon):
        return None, "bad_station_coords"
    return {
        "station_id": raw["station_id"],
        "name": raw.get("name"),
        "operator": raw.get("operator"),
        "lat": float(lat),
        "lon": float(lon),
        "geohash6": geohash_encode(lat, lon, 6),
        "zone": nearest_zone(lat, lon),
        "chargers": int(raw.get("chargers") or 0),
        "power_kw": float(raw.get("power_kw") or 0),
    }, None


def _ts(v):
    try:
        return datetime.fromisoformat(v)
    except (TypeError, ValueError):
        return None


def clean_session(raw: dict, known_stations: set, quarantined_stations: frozenset = frozenset()):
    """Validate one charging session. Checks run in a fixed order so each bad row gets one reason."""
    if not raw.get("session_id"):
        return None, "missing_session_id"
    if raw.get("station_id") in quarantined_stations:
        return None, "station_quarantined"
    if raw.get("station_id") not in known_stations:
        return None, "unknown_station"
    start, end = _ts(raw.get("start_ts")), _ts(raw.get("end_ts"))
    if start is None or end is None:
        return None, "bad_timestamp"
    if end <= start:
        return None, "end_before_start"
    duration = (end - start).total_seconds() / 60
    if duration > MAX_SESSION_MIN:
        return None, "too_long"
    energy = raw.get("energy_kwh")
    if energy is None:
        return None, "null_energy"
    if energy < 0:
        return None, "negative_energy"
    if energy > MAX_ENERGY_KWH:
        return None, "energy_out_of_range"
    return {
        "session_id": raw["session_id"],
        "station_id": raw["station_id"],
        "start_ts": start.isoformat(),
        "end_ts": end.isoformat(),
        "date_key": int(start.strftime("%Y%m%d")),
        "start_hour": start.hour,
        "duration_min": round(duration, 1),
        "energy_kwh": float(energy),
        "amount_inr": float(raw.get("amount_inr") or 0),
        "vehicle_type": raw.get("vehicle_type") or "unknown",
        "payment": raw.get("payment") or "unknown",
    }, None
