"""Build the charts and results summary used in the README."""
import json
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geo_insights.agent import zone_summary  # noqa: E402
from geo_insights.config import IMAGES, RESULTS, WAREHOUSE_DB, ZONES  # noqa: E402

BLUE, GREY, INK = "#2B6CB0", "#A0AEC0", "#1A202C"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.6})


def main():
    IMAGES.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(WAREHOUSE_DB)

    # 1. revenue by zone
    z = pd.DataFrame(zone_summary("revenue_inr")["rows"]).sort_values("revenue_inr")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(z.zone, z.revenue_inr / 1e5, color=BLUE, height=0.6)
    for y, (v, u) in enumerate(zip(z.revenue_inr / 1e5, z.utilisation_pct)):
        ax.text(v + 0.3, y, f"{v:.1f} L  ({u}% util.)", va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("Revenue, Rs lakh (90 days)")
    ax.set_title("Revenue and utilisation by zone", loc="left", fontweight="bold")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, z.revenue_inr.max() / 1e5 * 1.35)
    fig.tight_layout(); fig.savefig(IMAGES / "zone_revenue.png", dpi=150); plt.close(fig)

    # 2. station map
    st = pd.read_sql_query("""SELECT s.lat, s.lon, COUNT(f.session_id) AS sessions FROM dim_station s
                              LEFT JOIN fact_charging_session f ON f.station_key = s.station_key GROUP BY s.station_id""", con)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(st.lon, st.lat, s=st.sessions / 6, color=BLUE, alpha=0.55, edgecolor="white", linewidth=0.6)
    for name, (la, lo) in ZONES.items():
        ax.annotate(name, (lo, la), xytext=(6, 6), textcoords="offset points", fontsize=8.5, color=INK)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.set_title("Stations sized by sessions (Bengaluru, synthetic)", loc="left", fontweight="bold")
    ax.set_aspect("equal")
    fig.tight_layout(); fig.savefig(IMAGES / "station_map.png", dpi=150); plt.close(fig)

    # 3. hourly demand
    h = pd.read_sql_query("SELECT start_hour, COUNT(*) AS n FROM fact_charging_session GROUP BY 1", con)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(h.start_hour, h.n, color=BLUE, linewidth=2)
    ax.fill_between(h.start_hour, h.n, color=BLUE, alpha=0.08)
    ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("Hour of day"); ax.set_ylabel("Sessions")
    ax.set_title("Charging demand by hour", loc="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(IMAGES / "hourly_demand.png", dpi=150); plt.close(fig)

    # 4. forecast vs actual (network total, held-out days)
    p = pd.read_csv(RESULTS / "forecast_test_predictions.csv", parse_dates=["full_date"])
    d = p.groupby("full_date")[["sessions", "predicted"]].sum()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(d.index, d.sessions, color=INK, linewidth=2, label="Actual")
    ax.plot(d.index, d.predicted, color=BLUE, linewidth=2, linestyle="--", label="Forecast")
    ax.legend(frameon=False); ax.set_ylabel("Sessions / day")
    ax.set_title("Next-day forecast on 14 held-out days (network total)", loc="left", fontweight="bold")
    fig.autofmt_xdate()
    fig.tight_layout(); fig.savefig(IMAGES / "forecast.png", dpi=150); plt.close(fig)
    con.close()
    print("charts written to", IMAGES)


if __name__ == "__main__":
    main()
