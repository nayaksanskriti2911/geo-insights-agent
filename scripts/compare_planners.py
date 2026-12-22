"""Regression gate for planner / model upgrades.

Runs the same 18-question evaluation with a baseline planner and a candidate planner and fails
(exit code 1) if the candidate is worse than the baseline by more than the tolerance. Use it before
switching LLMs, e.g. from one Gemini version to a newer one:

    python scripts/compare_planners.py --baseline offline --candidate gemini:gemini-2.5-flash
    python scripts/compare_planners.py --baseline offline --candidate keyword     # demo regression
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_insights import agent  # noqa: E402
import run_eval  # noqa: E402


def keyword_planner(q):
    """Deliberately naive planner, used to show the gate catching a regression."""
    ql = q.lower()
    for pat, tool in [(r"near|close", "nearest_stations"), (r"forecast|tomorrow", "forecast"),
                      (r"hour|time", "peak_hours"), (r"station", "top_stations"), (r"zone", "zone_summary")]:
        if re.search(pat, ql):
            if tool == "nearest_stations":
                lm = next((l for l in agent.LANDMARKS if l in ql), None)
                return (tool, {"landmark": lm}) if lm else ("search_docs", {"query": q})
            return tool, {}
    return "search_docs", {"query": q}


def gemini_planner(model):  # pragma: no cover - needs a key
    def plan(q):
        os.environ["GEMINI_MODEL"] = model
        return agent.plan_gemini(q)
    return plan


def get(name):
    if name == "offline":
        return agent.plan_offline
    if name == "keyword":
        return keyword_planner
    if name.startswith("gemini:"):
        return gemini_planner(name.split(":", 1)[1])
    raise SystemExit(f"unknown planner {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="offline")
    ap.add_argument("--candidate", default="keyword")
    ap.add_argument("--tolerance", type=float, default=0.0)
    a = ap.parse_args()
    res = {}
    for role, name in [("baseline", a.baseline), ("candidate", a.candidate)]:
        p = get(name)
        res[role] = {"planner": name, **run_eval.main(lambda q, p=p: agent.ask(q, planner=p), write=False)}
    drop = res["baseline"]["answer_accuracy"] - res["candidate"]["answer_accuracy"]
    res["verdict"] = "PASS" if drop <= a.tolerance else "FAIL: candidate regresses"
    print(json.dumps(res, indent=2))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
