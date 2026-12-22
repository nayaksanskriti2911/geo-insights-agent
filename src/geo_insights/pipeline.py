"""Local batch pipeline: raw JSON-lines -> validated -> star schema.

Incremental by file tracking: only files not yet in etl_file_log are processed. Loads are
idempotent (MERGE on session_id), so a re-run or a replayed file gives the same result.

    python -m geo_insights.pipeline              # incremental (default)
    python -m geo_insights.pipeline --full       # rebuild from scratch
    python -m geo_insights.pipeline --max-files 30
"""
import argparse
import json
from datetime import date

from . import warehouse as wh
from .config import RAW, START_DATE, N_DAYS, WAREHOUSE_DB
from .transforms import clean_session, clean_station


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_stations(con, raw_dir=RAW):
    good, bad = [], []
    for r in _read_jsonl(raw_dir / "stations.jsonl"):
        rec, reason = clean_station(r)
        (good.append(rec) if rec else bad.append((r, reason)))
    wh.upsert_stations(con, good)
    wh.quarantine(con, "stations", "stations.jsonl", bad)
    return len(good), len(bad)


def run(full: bool = False, max_files: int | None = None, raw_dir=RAW, db_path=WAREHOUSE_DB):
    if full and db_path.exists():
        db_path.unlink()
    con = wh.connect(db_path)
    start = date.fromisoformat(START_DATE)
    wh.ensure_dates(con, start, date.fromordinal(start.toordinal() + N_DAYS + 1))
    st_ok, st_bad = load_stations(con, raw_dir)
    known = {r[0] for r in con.execute("SELECT station_id FROM dim_station")}
    held = frozenset(r[0] for r in con.execute(
        "SELECT record_key FROM quarantine WHERE source='stations'")) - known

    done = {r[0] for r in con.execute("SELECT source_file FROM etl_file_log")}
    files = sorted(p for p in (raw_dir / "sessions").glob("dt=*/part-*.jsonl"))
    todo = [p for p in files if str(p.relative_to(raw_dir)) not in done]
    if max_files is not None:
        todo = todo[:max_files]

    summary = {"files_processed": 0, "rows_read": 0, "rows_loaded": 0, "rows_rejected": 0, "rows_duplicate": 0,
               "stations_loaded": st_ok, "stations_rejected": st_bad}
    for path in todo:
        rel = str(path.relative_to(raw_dir))
        rows = _read_jsonl(path)
        good, bad, seen, dup = [], [], set(), 0
        for r in rows:
            rec, reason = clean_session(r, known, held)
            if rec is None:
                bad.append((r, reason))
            elif rec["session_id"] in seen:
                dup += 1  # same record delivered twice in one file: keep one copy
            else:
                seen.add(rec["session_id"])
                good.append(rec)
        with con:  # one transaction per file: either the whole file lands or none of it
            wh.upsert_sessions(con, good)
            wh.quarantine(con, "sessions", rel, bad)
            con.execute("INSERT OR REPLACE INTO etl_file_log VALUES (?,?,?,?,?)", (rel, len(rows), len(good), len(bad), dup))
        summary["files_processed"] += 1
        summary["rows_read"] += len(rows)
        summary["rows_loaded"] += len(good)
        summary["rows_rejected"] += len(bad)
        summary["rows_duplicate"] += dup
    con.commit()
    summary["fact_rows_total"] = con.execute("SELECT COUNT(*) FROM fact_charging_session").fetchone()[0]
    con.close()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--max-files", type=int)
    a = ap.parse_args()
    print(json.dumps(run(full=a.full, max_files=a.max_files), indent=2))


if __name__ == "__main__":
    main()
