"""Evaluate the agent: did it pick the right tool, and is the answer correct?

Ground truth for data questions is recomputed independently with pandas from the warehouse
tables (not with the agent's SQL), so a wrong query in a tool would be caught.
"""
import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geo_insights.agent import ask  # noqa: E402
from geo_insights.config import LANDMARKS, RESULTS, ROOT, WAREHOUSE_DB  # noqa: E402
from geo_insights.geo import haversine_km  # noqa: E402


def load():
    con = sqlite3.connect(WAREHOUSE_DB)
    f = pd.read_sql_query("SELECT * FROM fact_charging_session", con)
    s = pd.read_sql_query("SELECT * FROM dim_station", con)
    z = pd.read_sql_query("SELECT * FROM dim_zone", con)
    con.close()
    s = s.merge(z, on="zone_key")
    return f.merge(s, on="station_key"), s


def window(df, days):
    if not days:
        return df
    last = pd.to_datetime(str(df.date_key.max()), format="%Y%m%d")
    cut = int((last - pd.Timedelta(days=int(days))).strftime("%Y%m%d"))
    return df[df.date_key > cut]


def truth(check, df, st):
    kind, *a = check.split(":")
    if kind == "top_zone":
        metric, days = a[0], a[1] or None
        d = window(df, days)
        g = d.groupby("zone_name").agg(sessions=("session_id", "count"), energy_kwh=("energy_kwh", "sum"),
                                       revenue_inr=("amount_inr", "sum"), busy=("duration_min", "sum"),
                                       n_days=("date_key", "nunique"))
        cap = st.groupby("zone_name").chargers.sum()
        g["utilisation_pct"] = g.busy / (cap * 1440 * g.n_days)
        return [g[metric].idxmax()]
    if kind == "top_stations":
        metric, zone, n, days = a[0], a[1] or None, int(a[2]), a[3] or None
        d = window(df, days)
        if zone:
            d = d[d.zone_name == zone]
        g = d.groupby("station_id").agg(sessions=("session_id", "count"), revenue_inr=("amount_inr", "sum"))
        return list(g.sort_values([metric], ascending=False).index[:n])
    if kind == "nearest":
        lat, lon = LANDMARKS[a[0]]
        c = st[st.power_kw >= float(a[1])].copy()
        c["d"] = [haversine_km(lat, lon, x, y) for x, y in zip(c.lat, c.lon)]
        return list(c.sort_values("d").station_id[:1])
    if kind == "peak":
        d = df[df.zone_name == a[0]] if a[0] else df
        return [f"{d.start_hour.value_counts().idxmax():02d}:00"]
    if kind == "forecast":
        return ["sessions"]
    if kind == "doc":
        return [":".join(a)]
    raise ValueError(check)


def main(ask_fn=None, write=True, quiet=False):
    ask_fn = ask_fn or ask
    df, st = load()
    qs = json.loads((ROOT / "eval" / "questions.json").read_text())
    rows = []
    for q in qs:
        r = ask_fn(q["q"])
        expected = truth(q["check"], df, st)
        ok_tool = r["tool"] == q["tool"]
        ok_answer = all(e in r["answer"] for e in expected)
        rows.append({"id": q["id"], "question": q["q"], "expected_tool": q["tool"], "tool": r["tool"],
                     "tool_ok": ok_tool, "expected_in_answer": expected, "answer_ok": ok_answer, "answer": r["answer"]})
    n = len(rows)
    summary = {"questions": n, "tool_accuracy": round(sum(r["tool_ok"] for r in rows) / n, 3),
               "answer_accuracy": round(sum(r["answer_ok"] for r in rows) / n, 3)}
    if not write:
        return summary
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "eval_report.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    lines = ["| # | Question | Tool | Tool OK | Answer OK |", "|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['question']} | {r['tool']} | {'yes' if r['tool_ok'] else 'NO'} | "
              f"{'yes' if r['answer_ok'] else 'NO'} |" for r in rows]
    (RESULTS / "eval_report.md").write_text(
        f"# Agent evaluation\n\nTool accuracy: {summary['tool_accuracy']:.0%}  \n"
        f"Answer accuracy: {summary['answer_accuracy']:.0%}  \nQuestions: {n}\n\n" + "\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    for r in rows:
        if not (r["tool_ok"] and r["answer_ok"]):
            print("FAIL", r["id"], r["tool"], r["expected_in_answer"], "|", r["answer"][:160])
    return summary


if __name__ == "__main__":
    main()
