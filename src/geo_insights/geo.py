"""Small geospatial helpers: geohash encoding, haversine distance, zone assignment.

Implemented in pure Python so the project runs anywhere. In BigQuery the same logic maps to
ST_GEOGPOINT, ST_DISTANCE, ST_DWITHIN and ST_GEOHASH (see bigquery/queries.sql).
"""
import math

from .config import BBOX, ZONES

_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
EARTH_RADIUS_KM = 6371.0088


def geohash_encode(lat: float, lon: float, precision: int = 6) -> str:
    """Standard geohash (same output as ST_GEOHASH in BigQuery)."""
    lat_rng, lon_rng = [-90.0, 90.0], [-180.0, 180.0]
    bits, bit, ch, even, out = [16, 8, 4, 2, 1], 0, 0, True, []
    while len(out) < precision:
        rng, val = (lon_rng, lon) if even else (lat_rng, lat)
        mid = (rng[0] + rng[1]) / 2
        if val >= mid:
            ch |= bits[bit]
            rng[0] = mid
        else:
            rng[1] = mid
        even = not even
        if bit < 4:
            bit += 1
        else:
            out.append(_BASE32[ch])
            bit, ch = 0, 0
    return "".join(out)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def in_bbox(lat, lon) -> bool:
    if lat is None or lon is None:
        return False
    return BBOX["lat_min"] <= lat <= BBOX["lat_max"] and BBOX["lon_min"] <= lon <= BBOX["lon_max"]


def nearest_zone(lat: float, lon: float) -> str:
    return min(ZONES, key=lambda z: haversine_km(lat, lon, *ZONES[z]))
