from geo_insights.geo import geohash_encode, haversine_km, in_bbox, nearest_zone
from geo_insights.transforms import clean_session, clean_station

KNOWN = {"BLR-0001"}
GOOD = {"session_id": "S1", "station_id": "BLR-0001", "start_ts": "2026-10-01T08:00:00",
        "end_ts": "2026-10-01T08:45:00", "energy_kwh": 20.5, "amount_inr": 430.5,
        "vehicle_type": "car", "payment": "upi"}


def test_geohash_matches_reference():
    # reference value from the geohash spec / Wikipedia example
    assert geohash_encode(57.64911, 10.40744, 11) == "u4pruydqqvj"


def test_haversine_reasonable():
    # MG Road to Forum Mall is roughly 4.6 km in a straight line
    assert 4.0 < haversine_km(12.9756, 77.6050, 12.9346, 77.6113) < 5.2
    assert haversine_km(12.9, 77.6, 12.9, 77.6) == 0


def test_bbox_and_zone():
    assert in_bbox(12.97, 77.6) and not in_bbox(0, 0) and not in_bbox(None, 77.6)
    assert nearest_zone(12.9700, 77.7490) == "Whitefield"


def test_station_validation():
    ok, _ = clean_station({"station_id": "A", "lat": 12.93, "lon": 77.62, "chargers": 4, "power_kw": 60})
    assert ok["zone"] == "Koramangala" and len(ok["geohash6"]) == 6
    assert clean_station({"station_id": "B", "lat": 28.6, "lon": 77.2}) == (None, "bad_station_coords")


def test_good_session_passes():
    rec, reason = clean_session(GOOD, KNOWN)
    assert reason is None and rec["duration_min"] == 45 and rec["date_key"] == 20261001 and rec["start_hour"] == 8


def test_each_bad_session_gets_one_reason():
    cases = {
        "unknown_station": {"station_id": "BLR-9999"},
        "end_before_start": {"end_ts": "2026-10-01T07:00:00"},
        "too_long": {"end_ts": "2026-10-02T08:00:00"},
        "null_energy": {"energy_kwh": None},
        "negative_energy": {"energy_kwh": -3},
        "energy_out_of_range": {"energy_kwh": 900},
        "bad_timestamp": {"start_ts": "yesterday"},
    }
    for reason, patch in cases.items():
        assert clean_session({**GOOD, **patch}, KNOWN) == (None, reason)
    assert clean_session(GOOD, KNOWN, frozenset({"BLR-0001"})) == (None, "station_quarantined")
