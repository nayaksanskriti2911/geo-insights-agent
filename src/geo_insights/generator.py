"""Generate a synthetic EV-charging dataset for Bengaluru.

Outputs (under data/raw/):
  stations.jsonl                       station master data (with a few bad coordinates)
  sessions/dt=YYYY-MM-DD/part-0.jsonl  one file per day of charging sessions, with injected
                                       data issues and late-arriving records

All data is synthetic. Injected issues are recorded in data/raw/_injected.json so tests can
check that the pipeline catches every one of them.
"""
import json
import random
from datetime import datetime, timedelta

import numpy as np

from .config import N_DAYS, RAW, SEED, START_DATE, ZONES

VEHICLES = ["2W", "3W", "car", "car", "car", "fleet_car", "bus"]
PAYMENTS = ["upi", "upi", "card", "wallet", "fleet_account"]
# relative demand by hour of day (0-23): morning and evening peaks
HOUR_W = np.array([1, 1, 1, 1, 1, 2, 4, 7, 9, 8, 6, 5, 5, 5, 5, 6, 7, 9, 10, 9, 7, 5, 3, 2], float)
HOUR_W /= HOUR_W.sum()
ZONE_DEMAND = {"Koramangala": 1.3, "Indiranagar": 1.2, "Whitefield": 1.4, "Electronic City": 1.1,
               "HSR Layout": 1.0, "Hebbal": 0.9, "Jayanagar": 0.8, "Yelahanka": 0.6}


def _stations(rng: random.Random):
    stations, sid = [], 1
    for zone, (lat, lon) in ZONES.items():
        for _ in range(15):
            stations.append({
                "station_id": f"BLR-{sid:04d}",
                "name": f"{zone} Hub {sid}",
                "operator": rng.choice(["VoltGrid", "ChargeKart", "EVolve"]),
                "lat": round(lat + rng.gauss(0, 0.012), 6),
                "lon": round(lon + rng.gauss(0, 0.012), 6),
                "chargers": rng.choice([2, 2, 4, 4, 6, 8]),
                "power_kw": rng.choice([7.4, 22, 30, 60, 60, 120]),
                "zone_hint": zone,
            })
            sid += 1
    bad = []
    # three stations with impossible coordinates (must be quarantined)
    for s, (la, lo) in zip(stations[5:8], [(0.0, 0.0), (28.61, 77.21), (None, 77.6)]):
        s["lat"], s["lon"] = la, lo
        bad.append(s["station_id"])
    return stations, bad


def generate(seed: int = SEED, n_days: int = N_DAYS, out=RAW):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    stations, bad_stations = _stations(rng)
    with open(out / "stations.jsonl", "w") as f:
        for s in stations:
            f.write(json.dumps(s) + "\n")

    good = [s for s in stations if s["station_id"] not in bad_stations]
    start = datetime.fromisoformat(START_DATE)
    injected = {"duplicate": 0, "negative_energy": 0, "end_before_start": 0, "unknown_station": 0,
                "null_energy": 0, "too_long": 0, "bad_station_coords": len(bad_stations), "late_arriving": 0}
    days = {}
    dup_ids = set()
    n = 0
    for d in range(n_days):
        day = start + timedelta(days=d)
        weekend = day.weekday() >= 5
        trend = 1 + 0.004 * d  # adoption grows over time
        rows = []
        for s in stations:
            base = 0.9 * s["chargers"] * ZONE_DEMAND[s["zone_hint"]] * trend * (0.75 if weekend else 1.0)
            for _ in range(nrng.poisson(base)):
                n += 1
                hour = int(nrng.choice(24, p=HOUR_W))
                st = day + timedelta(hours=hour, minutes=rng.randint(0, 59))
                kw = min(s["power_kw"], 60 if rng.random() < 0.7 else s["power_kw"])
                dur = max(10, int(rng.gauss(55 if kw < 30 else 35, 15)))
                energy = round(min(kw * dur / 60 * rng.uniform(0.6, 0.95), 140), 2)
                rows.append({
                    "session_id": f"S{n:07d}", "station_id": s["station_id"],
                    "start_ts": st.isoformat(), "end_ts": (st + timedelta(minutes=dur)).isoformat(),
                    "energy_kwh": energy, "amount_inr": round(energy * (21 if kw >= 30 else 15), 2),
                    "vehicle_type": rng.choice(VEHICLES), "payment": rng.choice(PAYMENTS),
                })
        # inject issues (only into sessions at good stations so each row has exactly one issue)
        clean_idx = [i for i, r in enumerate(rows) if r["station_id"] not in bad_stations]
        rng.shuffle(clean_idx)
        it = iter(clean_idx)

        def take():
            return rows[next(it)]
        for _ in range(2):
            r = take(); r["energy_kwh"] = -abs(r["energy_kwh"]); injected["negative_energy"] += 1
        r = take(); r["end_ts"] = (datetime.fromisoformat(r["start_ts"]) - timedelta(minutes=5)).isoformat()
        injected["end_before_start"] += 1
        r = take(); r["station_id"] = "BLR-9999"; injected["unknown_station"] += 1
        r = take(); r["energy_kwh"] = None; injected["null_energy"] += 1
        if d % 3 == 0:
            r = take(); r["end_ts"] = (datetime.fromisoformat(r["start_ts"]) + timedelta(hours=20)).isoformat()
            injected["too_long"] += 1
        # duplicates: the same record delivered twice
        dups = [dict(rows[next(it)]) for _ in range(3)]
        rows.extend(dups)
        dup_ids.update(r["session_id"] for r in dups)
        injected["duplicate"] += 3
        days[day.date().isoformat()] = rows

    # late-arriving data: move a few sessions of day d into the file of day d+1
    keys = sorted(days)
    for a, b in zip(keys, keys[1:]):
        late = [r for r in days[a] if r["station_id"] not in bad_stations and r["energy_kwh"] is not None
                and r["energy_kwh"] > 0 and r["start_ts"] < r["end_ts"] and r["station_id"] != "BLR-9999"
                and r["session_id"] not in dup_ids
                and (datetime.fromisoformat(r["end_ts"]) - datetime.fromisoformat(r["start_ts"])).total_seconds() < 6 * 3600][:4]
        for r in late:
            days[a].remove(r)
            days[b].append(r)
        injected["late_arriving"] += len(late)

    for k, rows in days.items():
        p = out / "sessions" / f"dt={k}"
        p.mkdir(parents=True, exist_ok=True)
        with open(p / "part-0.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    meta = {"injected": injected, "bad_stations": bad_stations, "days": n_days,
            "rows_written": sum(len(v) for v in days.values())}
    with open(out / "_injected.json", "w") as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == "__main__":
    print(json.dumps(generate(), indent=2))
