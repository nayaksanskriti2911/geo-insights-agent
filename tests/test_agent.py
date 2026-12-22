import json

import pytest

from geo_insights import agent
from geo_insights.config import ROOT
from geo_insights.rag import Retriever

ROUTING = [
    ("Which zone had the highest revenue in the last 30 days?", "zone_summary", {"metric": "revenue_inr", "days": 30}),
    ("Top 3 stations in Whitefield", "top_stations", {"n": 3, "zone": "Whitefield"}),
    ("Nearest fast chargers to MG Road", "nearest_stations", {"landmark": "mg road", "min_power_kw": 30}),
    ("Stations near 12.97, 77.64", "nearest_stations", {"lat": 12.97, "lon": 77.64}),
    ("Peak hours in Hebbal?", "peak_hours", {"zone": "Hebbal"}),
    ("Predict sessions for BLR-0010 tomorrow", "forecast", {"station_id": "BLR-0010"}),
    ("What is the refund policy?", "search_docs", {}),
]


@pytest.mark.parametrize("q,tool,subset", ROUTING)
def test_offline_planner_routes(q, tool, subset):
    t, args = agent.plan_offline(q)
    assert t == tool
    for k, v in subset.items():
        assert args[k] == v


def test_retriever_cites_the_right_section():
    hits = Retriever().search("how much is the idle fee", k=1)
    assert hits[0][0].citation == "tariff_policy.md > Idle fee"


def test_unknown_landmark_is_reported(built):
    assert "Unknown landmark" in agent.nearest_stations(landmark="Mars")["error"]


def test_zone_summary_totals_match_fact_table(built):
    import sqlite3
    rows = agent.zone_summary("sessions")["rows"]
    con = sqlite3.connect(agent.WAREHOUSE_DB)
    total = con.execute("SELECT COUNT(*) FROM fact_charging_session").fetchone()[0]
    con.close()
    assert sum(r["sessions"] for r in rows) == total


def test_eval_set_passes(built):
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_eval
    summary = run_eval.main()
    assert summary["tool_accuracy"] == 1.0 and summary["answer_accuracy"] == 1.0
    assert len(json.loads((ROOT / "eval" / "questions.json").read_text())) == summary["questions"]


def test_forecast_beats_baseline(built):
    from geo_insights.forecast import train_and_evaluate
    _, m = train_and_evaluate(save=False)
    assert m["mae_model"] < m["mae_baseline_mean7"]
