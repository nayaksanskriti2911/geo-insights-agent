"""MCP server exposing the Geo-Insights tools, so any MCP-capable agent or IDE can use them.

Built with the official MCP Python SDK (v2, `MCPServer`). Tools return JSON-serialisable dicts.

    # stdio (for Claude Desktop, IDEs, or scripts/mcp_client_demo.py)
    python -m geo_insights.mcp_server
    # HTTP (for remote agents)
    python -m geo_insights.mcp_server --http --port 8000
"""
import argparse

from mcp.server.mcpserver import MCPServer

from . import agent, graph

server = MCPServer(
    name="geo-insights",
    instructions=("Analytics over a synthetic EV-charging network in Bengaluru: zone metrics, top stations, "
                  "nearest stations to a landmark, peak hours, next-day forecasts, and policy search with "
                  "citations. Answers come from data, not guesses."),
)


@server.tool()
def zone_summary(metric: str = "sessions", days: int | None = None) -> dict:
    """Sessions, energy_kwh, revenue_inr or utilisation_pct by zone, optionally for the last N days."""
    if metric not in ("sessions", "energy_kwh", "revenue_inr", "utilisation_pct"):
        return {"error": f"unknown metric {metric}"}
    return agent.zone_summary(metric, days)


@server.tool()
def top_stations(n: int = 5, metric: str = "sessions", zone: str | None = None, days: int | None = None) -> dict:
    """Top N stations by sessions or revenue_inr, optionally within one zone."""
    return agent.top_stations(n, metric, zone, days)


@server.tool()
def nearest_stations(landmark: str | None = None, lat: float | None = None, lon: float | None = None,
                     k: int = 3, min_power_kw: float = 0) -> dict:
    """Closest stations to a known landmark (e.g. 'mg road') or to lat/lon coordinates."""
    if landmark is None and (lat is None or lon is None):
        return {"error": "give a landmark or both lat and lon"}
    return agent.nearest_stations(landmark, lat, lon, k, min_power_kw)


@server.tool()
def peak_hours(zone: str | None = None) -> dict:
    """Charging demand by hour of day, optionally for one zone."""
    return agent.peak_hours(zone)


@server.tool()
def forecast(zone: str | None = None, station_id: str | None = None) -> dict:
    """Predicted sessions for the next day for a zone, a station, or the whole network."""
    return agent.forecast(zone, station_id)


@server.tool()
def search_docs(query: str) -> dict:
    """Hybrid search (BM25 + dense, reranked) over policies and runbooks; PII-masked, injection-screened."""
    return graph.search_docs_v2(query)


@server.tool()
def ask(question: str) -> dict:
    """Ask the full agent (guardrails, routing, grounding). Returns the answer, the tool used and the source."""
    return graph.ask(question)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--http", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    if a.http:  # pragma: no cover
        server.run("streamable-http", port=a.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
