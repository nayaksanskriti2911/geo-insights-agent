"""Orchestrate a multi-step workflow against the deployed MCP server (launched over stdio).

Workflow: find the busiest zone -> its peak hours -> its top stations -> tomorrow's forecast,
then print a short briefing. Any MCP server URL can be used instead of stdio (see --url).

    python scripts/mcp_client_demo.py
    python scripts/mcp_client_demo.py --url http://localhost:8000/mcp
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]


def data(result):
    return json.loads(result.content[0].text)


async def workflow(target):
    async with Client(target) as c:
        names = [t.name for t in (await c.list_tools()).tools]
        zones = data(await c.call_tool("zone_summary", {"metric": "revenue_inr", "days": 30}))
        zone = zones["rows"][0]["zone"]
        peaks = data(await c.call_tool("peak_hours", {"zone": zone}))
        top = data(await c.call_tool("top_stations", {"n": 3, "zone": zone, "days": 30}))
        fc = data(await c.call_tool("forecast", {"zone": zone}))
        policy = data(await c.call_tool("ask", {"question": "What should operations do if a charger is offline?"}))
    hours = ", ".join(f"{h['hour']:02d}:00" for h in peaks["top_hours"])
    stations = ", ".join(r["station_id"] for r in top["rows"])
    print(f"MCP tools available: {', '.join(names)}")
    print(f"Busiest zone by revenue (30 days): {zone}")
    print(f"Peak hours: {hours}")
    print(f"Top stations: {stations}")
    print(f"Forecast for tomorrow: about {fc['predicted_sessions']:.0f} sessions")
    print(f"Runbook: {policy['answer'][:160]}...")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    a = ap.parse_args()
    target = a.url or StdioServerParameters(
        command=sys.executable, args=["-m", "geo_insights.mcp_server"],
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")}, cwd=str(ROOT))
    asyncio.run(workflow(target))


if __name__ == "__main__":
    main()
