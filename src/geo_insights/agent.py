"""Geo-Insights Agent: answers questions about the EV-charging network using tools.

Tools
  zone_summary      sessions / energy / revenue / utilisation by zone (SQL on the star schema)
  top_stations      busiest stations, optionally inside one zone
  nearest_stations  stations closest to a landmark or a lat,lon point (geospatial)
  peak_hours        demand by hour of day
  forecast          next-day predicted sessions (ML model)
  search_docs       retrieval over policies and runbooks (RAG), answers with citations

Planner
  Offline (default): a transparent rule-based router, so the project runs without API keys.
  Gemini (optional): set GEMINI_API_KEY and install google-genai; Gemini then chooses the tool via
  function calling using the same tool schemas (TOOL_SPECS). Tool execution stays deterministic,
  and every answer carries its source (SQL table, model, or document section).

    python -m geo_insights.agent "Which zone had the highest revenue in the last 30 days?"
"""
import json
import os
import re
import sqlite3
import sys

from .config import LANDMARKS, WAREHOUSE_DB, ZONES
from .geo import haversine_km
from .rag import Retriever

TOOL_SPECS = [
    {"name": "zone_summary", "description": "Sessions, energy (kWh), revenue (INR) and utilisation per zone.",
     "parameters": {"type": "object", "properties": {
         "metric": {"type": "string", "enum": ["sessions", "energy_kwh", "revenue_inr", "utilisation_pct"]},
         "days": {"type": "integer", "description": "Look-back window in days; omit for all data"}}}},
    {"name": "top_stations", "description": "Top stations by sessions or revenue, optionally in one zone.",
     "parameters": {"type": "object", "properties": {
         "n": {"type": "integer"}, "metric": {"type": "string", "enum": ["sessions", "revenue_inr"]},
         "zone": {"type": "string"}, "days": {"type": "integer"}}}},
    {"name": "nearest_stations", "description": "Closest stations to a landmark or coordinates.",
     "parameters": {"type": "object", "properties": {
         "landmark": {"type": "string"}, "lat": {"type": "number"}, "lon": {"type": "number"},
         "k": {"type": "integer"}, "min_power_kw": {"type": "number"}}}},
    {"name": "peak_hours", "description": "Charging demand by hour of day, optionally for one zone.",
     "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}},
    {"name": "forecast", "description": "Predicted sessions for the next day, for a zone, a station, or the network.",
     "parameters": {"type": "object", "properties": {"zone": {"type": "string"}, "station_id": {"type": "string"}}}},
    {"name": "search_docs", "description": "Search policies, runbooks, FAQ and data definitions.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]

METRIC_WORDS = {"revenue": "revenue_inr", "earn": "revenue_inr", "money": "revenue_inr", "energy": "energy_kwh",
                "kwh": "energy_kwh", "utilisation": "utilisation_pct", "utilization": "utilisation_pct",
                "sessions": "sessions", "busiest": "sessions", "demand": "sessions"}
DOC_WORDS = ["fee", "refund", "policy", "offline", "runbook", "maintenance", "reserve", "reservation", "pay",
             "tariff", "price", "cost per", "fleet", "siting", "new station", "connector", "definition",
             "defined", "what is", "what does", "how do", "how should", "can i", "which vehicles", "quarantine"]


# ----------------------------------------------------------------------------- helpers
def _con(db_path=WAREHOUSE_DB):
    return sqlite3.connect(db_path)


def _date_filter(days):
    if not days:
        return "", ()
    return ("AND f.date_key > CAST(strftime('%Y%m%d', date((SELECT full_date FROM dim_date WHERE date_key = "
            "(SELECT MAX(date_key) FROM fact_charging_session)), ?)) AS INTEGER)", (f"-{int(days)} days",))


def _find_zone(q):
    ql = q.lower()
    return next((z for z in ZONES if z.lower() in ql), None)


def _find_days(q):
    m = re.search(r"(?:last|past)\s+(\d+)\s+days?", q.lower())
    if m:
        return int(m.group(1))
    if re.search(r"(?:last|past) week", q.lower()):
        return 7
    if re.search(r"(?:last|past) month", q.lower()):
        return 30
    return None


def _find_metric(q, default="sessions"):
    ql = q.lower()
    return next((v for k, v in METRIC_WORDS.items() if k in ql), default)


# ----------------------------------------------------------------------------- tools
def zone_summary(metric="sessions", days=None, db_path=WAREHOUSE_DB):
    flt, args = _date_filter(days)
    sql = f"""
      WITH per_zone AS (
        SELECT z.zone_name, COUNT(*) AS sessions, ROUND(SUM(f.energy_kwh), 1) AS energy_kwh,
               ROUND(SUM(f.amount_inr), 0) AS revenue_inr, SUM(f.duration_min) AS busy_min,
               COUNT(DISTINCT f.date_key) AS n_days
        FROM fact_charging_session f
        JOIN dim_station s ON s.station_key = f.station_key
        JOIN dim_zone z ON z.zone_key = s.zone_key
        WHERE 1=1 {flt}
        GROUP BY z.zone_name),
      capacity AS (
        SELECT z.zone_name, SUM(s.chargers) AS chargers
        FROM dim_station s JOIN dim_zone z ON z.zone_key = s.zone_key GROUP BY z.zone_name)
      SELECT p.zone_name, p.sessions, p.energy_kwh, p.revenue_inr,
             ROUND(100.0 * p.busy_min / (c.chargers * 1440.0 * p.n_days), 1) AS utilisation_pct
      FROM per_zone p JOIN capacity c USING (zone_name)
      ORDER BY {metric} DESC"""
    with _con(db_path) as con:
        rows = con.execute(sql, args).fetchall()
    cols = ["zone", "sessions", "energy_kwh", "revenue_inr", "utilisation_pct"]
    return {"rows": [dict(zip(cols, r)) for r in rows], "metric": metric, "days": days,
            "source": "fact_charging_session x dim_station x dim_zone"}


def top_stations(n=5, metric="sessions", zone=None, days=None, db_path=WAREHOUSE_DB):
    flt, args = _date_filter(days)
    zf = "AND z.zone_name = ?" if zone else ""
    order = "revenue_inr" if metric == "revenue_inr" else "sessions"
    sql = f"""
      SELECT s.station_id, s.name, z.zone_name, COUNT(*) AS sessions, ROUND(SUM(f.amount_inr), 0) AS revenue_inr
      FROM fact_charging_session f JOIN dim_station s ON s.station_key = f.station_key
      JOIN dim_zone z ON z.zone_key = s.zone_key
      WHERE 1=1 {flt} {zf}
      GROUP BY s.station_id ORDER BY {order} DESC, s.station_id LIMIT ?"""
    params = args + ((zone,) if zone else ()) + (int(n),)
    with _con(db_path) as con:
        rows = con.execute(sql, params).fetchall()
    cols = ["station_id", "name", "zone", "sessions", "revenue_inr"]
    return {"rows": [dict(zip(cols, r)) for r in rows], "metric": order, "zone": zone, "days": days,
            "source": "fact_charging_session x dim_station"}


def nearest_stations(landmark=None, lat=None, lon=None, k=3, min_power_kw=0, db_path=WAREHOUSE_DB):
    if landmark:
        key = landmark.lower().strip()
        if key not in LANDMARKS:
            return {"error": f"Unknown landmark '{landmark}'. Known: {', '.join(sorted(LANDMARKS))}"}
        lat, lon = LANDMARKS[key]
    with _con(db_path) as con:
        st = con.execute("""SELECT s.station_id, s.name, z.zone_name, s.lat, s.lon, s.power_kw, s.chargers
                            FROM dim_station s JOIN dim_zone z ON z.zone_key = s.zone_key
                            WHERE s.power_kw >= ?""", (min_power_kw,)).fetchall()
    ranked = sorted(((haversine_km(lat, lon, r[3], r[4]), r) for r in st), key=lambda x: x[0])[:k]
    return {"point": {"lat": lat, "lon": lon, "landmark": landmark},
            "rows": [{"station_id": r[0], "name": r[1], "zone": r[2], "distance_km": round(d, 2),
                      "power_kw": r[5], "chargers": r[6]} for d, r in ranked],
            "source": "dim_station (haversine distance; ST_DISTANCE in BigQuery)"}


def peak_hours(zone=None, db_path=WAREHOUSE_DB):
    zf = "WHERE z.zone_name = ?" if zone else ""
    sql = f"""SELECT f.start_hour, COUNT(*) FROM fact_charging_session f
              JOIN dim_station s ON s.station_key = f.station_key JOIN dim_zone z ON z.zone_key = s.zone_key
              {zf} GROUP BY f.start_hour ORDER BY f.start_hour"""
    with _con(db_path) as con:
        rows = con.execute(sql, (zone,) if zone else ()).fetchall()
    total = sum(c for _, c in rows)
    hours = [{"hour": h, "sessions": c, "share_pct": round(100 * c / total, 1)} for h, c in rows]
    top = sorted(hours, key=lambda x: -x["sessions"])[:3]
    return {"zone": zone, "top_hours": top, "hours": hours, "source": "fact_charging_session"}


_MODEL = None


def forecast(zone=None, station_id=None, db_path=WAREHOUSE_DB):
    global _MODEL
    from .forecast import forecast_next_day, train_and_evaluate
    if _MODEL is None:
        _MODEL, _ = train_and_evaluate(db_path, save=False)
    pred = forecast_next_day(_MODEL, db_path)
    with _con(db_path) as con:
        zk = dict(con.execute("SELECT zone_key, zone_name FROM dim_zone"))
    pred["zone"] = pred["zone_key"].map(zk)
    if station_id:
        p = pred[pred.station_id == station_id]
        if p.empty:
            return {"error": f"Unknown station {station_id}"}
        return {"scope": station_id, "predicted_sessions": float(p.predicted_sessions.iloc[0]),
                "source": "GradientBoosting forecast model"}
    if zone:
        p = pred[pred.zone == zone]
        return {"scope": zone, "predicted_sessions": round(float(p.predicted_sessions.sum()), 0),
                "source": "GradientBoosting forecast model"}
    return {"scope": "network", "predicted_sessions": round(float(pred.predicted_sessions.sum()), 0),
            "by_zone": pred.groupby("zone").predicted_sessions.sum().round(0).sort_values(ascending=False).to_dict(),
            "source": "GradientBoosting forecast model"}


_RETRIEVER = None


def search_docs(query):
    global _RETRIEVER
    _RETRIEVER = _RETRIEVER or Retriever()
    hits = _RETRIEVER.search(query, k=2)
    return {"query": query, "hits": [{"citation": c.citation, "text": c.text, "score": round(s, 3)} for c, s in hits],
            "source": "kb/ (retrieval)"}


TOOLS = {"zone_summary": zone_summary, "top_stations": top_stations, "nearest_stations": nearest_stations,
         "peak_hours": peak_hours, "forecast": forecast, "search_docs": search_docs}


# ----------------------------------------------------------------------------- planners
def plan_offline(q: str):
    """Rule-based planner. Returns (tool_name, args). Order matters: most specific intents first."""
    ql = q.lower()
    zone, days = _find_zone(q), _find_days(q)
    station = re.search(r"BLR-\d{4}", q.upper())
    if re.search(r"forecast|predict|tomorrow|next day|expect", ql):
        if station:
            return "forecast", {"station_id": station.group(0)}
        return "forecast", {"zone": zone} if zone else {}
    if re.search(r"\bnear|nearest|closest|close to|around\b", ql):
        lm = next((l for l in LANDMARKS if l in ql), None)
        m = re.search(r"(-?\d{1,2}\.\d+)\s*,\s*(-?\d{2,3}\.\d+)", q)
        fast = 30 if "fast" in ql else 0
        if lm:
            return "nearest_stations", {"landmark": lm, "min_power_kw": fast}
        if m:
            return "nearest_stations", {"lat": float(m.group(1)), "lon": float(m.group(2)), "min_power_kw": fast}
    if re.search(r"peak|what time|which hour|busiest hour|rush", ql):
        return "peak_hours", {"zone": zone} if zone else {}
    if re.search(r"\btop\b|best|busiest station|highest.*station|stations? with the most|which station", ql):
        n = re.search(r"top\s+(\d+)", ql)
        args = {"n": int(n.group(1)) if n else 5, "metric": "revenue_inr" if "revenue" in ql else "sessions"}
        if zone:
            args["zone"] = zone
        if days:
            args["days"] = days
        return "top_stations", args
    if re.search(r"which zone|by zone|each zone|per zone|zones|compare", ql) or (
            zone and any(w in ql for w in METRIC_WORDS)):
        args = {"metric": _find_metric(q)}
        if days:
            args["days"] = days
        return "zone_summary", args
    if any(w in ql for w in DOC_WORDS):
        return "search_docs", {"query": q}
    return "search_docs", {"query": q}


def plan_gemini(q: str):  # pragma: no cover - needs an API key and network
    """Let Gemini pick the tool with function calling. Falls back to the offline planner on any error."""
    try:
        from google import genai
        from google.genai import types
        # Reads GEMINI_API_KEY (Gemini API) or GOOGLE_GENAI_USE_VERTEXAI=true + GOOGLE_CLOUD_PROJECT
        # + GOOGLE_CLOUD_LOCATION (Vertex AI) from the environment.
        client = genai.Client()
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"], parameters=t["parameters"])
                 for t in TOOL_SPECS]
        resp = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            contents=f"Pick exactly one tool to answer this question about an EV charging network in Bengaluru "
                     f"(zones: {', '.join(ZONES)}; landmarks: {', '.join(LANDMARKS)}): {q}",
            config=types.GenerateContentConfig(tools=[types.Tool(function_declarations=decls)]))
        call = resp.candidates[0].content.parts[0].function_call
        return call.name, dict(call.args)
    except Exception:
        return plan_offline(q)


def plan(q: str):
    use_llm = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI")
    return plan_gemini(q) if use_llm else plan_offline(q)


# ----------------------------------------------------------------------------- answer
def _fmt_inr(x):
    return f"Rs {x:,.0f}"


def compose(tool, args, res):
    if "error" in res:
        return res["error"]
    if tool == "zone_summary":
        m, top = res["metric"], res["rows"][0]
        window = f" in the last {res['days']} days" if res["days"] else ""
        label = {"sessions": "sessions", "energy_kwh": "energy delivered", "revenue_inr": "revenue",
                 "utilisation_pct": "utilisation"}[m]
        val = {"sessions": f"{top['sessions']:,} sessions", "energy_kwh": f"{top['energy_kwh']:,.0f} kWh",
               "revenue_inr": _fmt_inr(top["revenue_inr"]), "utilisation_pct": f"{top['utilisation_pct']}%"}[m]
        runner = res["rows"][1]["zone"]
        return f"{top['zone']} has the highest {label}{window}: {val} (next: {runner})."
    if tool == "top_stations":
        items = "; ".join(f"{r['station_id']} ({r['zone']}, {r['sessions']:,} sessions, {_fmt_inr(r['revenue_inr'])})"
                          for r in res["rows"])
        scope = f" in {res['zone']}" if res["zone"] else ""
        return f"Top {len(res['rows'])} stations{scope} by {res['metric'].replace('_inr', '')}: {items}."
    if tool == "nearest_stations":
        where = res["point"]["landmark"].title() if res["point"]["landmark"] else f"({res['point']['lat']}, {res['point']['lon']})"
        items = "; ".join(f"{r['station_id']} {r['distance_km']} km away ({r['zone']}, {r['power_kw']} kW, "
                          f"{r['chargers']} chargers)" for r in res["rows"])
        return f"Nearest stations to {where}: {items}."
    if tool == "peak_hours":
        hrs = ", ".join(f"{h['hour']:02d}:00 ({h['share_pct']}%)" for h in res["top_hours"])
        scope = f" in {res['zone']}" if res["zone"] else ""
        return f"Peak charging hours{scope}: {hrs}."
    if tool == "forecast":
        return f"Forecast for tomorrow ({res['scope']}): about {res['predicted_sessions']:.0f} sessions."
    if tool == "search_docs":
        if not res["hits"]:
            return "I could not find this in the knowledge base."
        best = res["hits"][0]
        return f"{best['text']} [source: {best['citation']}]"
    return json.dumps(res)


def ask(q: str, planner=None):
    tool, args = (planner or plan)(q)
    res = TOOLS[tool](**args)
    return {"question": q, "tool": tool, "args": args, "answer": compose(tool, args, res), "source": res.get("source")}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Which zone had the highest revenue in the last 30 days?"
    print(json.dumps(ask(question), indent=2))
