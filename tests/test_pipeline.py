import sqlite3

from geo_insights import pipeline


def _fact(db):
    con = sqlite3.connect(db)
    rows = con.execute("SELECT * FROM fact_charging_session ORDER BY session_id").fetchall()
    con.close()
    return rows


def test_every_injected_issue_is_caught(built):
    meta, summary = built
    inj = meta["injected"]
    con = sqlite3.connect(pipeline.WAREHOUSE_DB)
    got = dict(con.execute("SELECT reason, COUNT(*) FROM quarantine GROUP BY reason"))
    for reason in ["negative_energy", "end_before_start", "unknown_station", "null_energy", "too_long",
                   "bad_station_coords"]:
        assert got[reason] == inj[reason], reason
    assert summary["rows_duplicate"] == inj["duplicate"]
    # every row is accounted for: loaded + rejected + duplicate == read
    assert summary["rows_loaded"] + summary["rows_rejected"] + summary["rows_duplicate"] == summary["rows_read"]
    # no duplicate keys and no orphan facts
    assert con.execute("SELECT COUNT(*) - COUNT(DISTINCT session_id) FROM fact_charging_session").fetchone()[0] == 0
    assert con.execute("""SELECT COUNT(*) FROM fact_charging_session f LEFT JOIN dim_station s
                          ON s.station_key = f.station_key WHERE s.station_key IS NULL""").fetchone()[0] == 0
    con.close()


def test_late_arriving_rows_land_on_their_event_date(built):
    con = sqlite3.connect(pipeline.WAREHOUSE_DB)
    bad = con.execute("""SELECT COUNT(*) FROM fact_charging_session
                         WHERE date_key != CAST(strftime('%Y%m%d', start_ts) AS INTEGER)""").fetchone()[0]
    con.close()
    assert bad == 0


def test_incremental_equals_full_load(small, tmp_path):
    raw, _ = small
    inc_db, full_db = tmp_path / "inc.db", tmp_path / "full.db"
    pipeline.run(raw_dir=raw, db_path=inc_db, max_files=4)
    pipeline.run(raw_dir=raw, db_path=inc_db, max_files=5)
    s3 = pipeline.run(raw_dir=raw, db_path=inc_db)
    pipeline.run(raw_dir=raw, db_path=full_db, full=True)
    assert s3["files_processed"] == 3
    assert _fact(inc_db) == _fact(full_db)


def test_rerun_is_idempotent(small, tmp_path):
    raw, _ = small
    db = tmp_path / "w.db"
    pipeline.run(raw_dir=raw, db_path=db, full=True)
    before = _fact(db)
    again = pipeline.run(raw_dir=raw, db_path=db)
    assert again["files_processed"] == 0 and _fact(db) == before
    # force a replay of every file: still no change
    con = sqlite3.connect(db)
    con.execute("DELETE FROM etl_file_log")
    con.commit()
    con.close()
    pipeline.run(raw_dir=raw, db_path=db)
    assert _fact(db) == before
