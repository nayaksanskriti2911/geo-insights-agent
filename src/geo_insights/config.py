"""Shared settings for the Geo-Insights Agent project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
WAREHOUSE_DB = DATA / "warehouse.db"
KB_DIR = ROOT / "kb"
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "images"

SEED = 42
START_DATE = "2026-09-01"
N_DAYS = 90

# Bengaluru bounding box (used to reject impossible coordinates)
BBOX = {"lat_min": 12.70, "lat_max": 13.25, "lon_min": 77.35, "lon_max": 77.85}

# Zone centres (approximate) used by the generator and zone assignment
ZONES = {
    "Koramangala": (12.9352, 77.6245),
    "Indiranagar": (12.9719, 77.6412),
    "Whitefield": (12.9698, 77.7500),
    "Electronic City": (12.8452, 77.6602),
    "HSR Layout": (12.9116, 77.6474),
    "Hebbal": (13.0358, 77.5970),
    "Jayanagar": (12.9250, 77.5938),
    "Yelahanka": (13.1007, 77.5963),
}

# Landmarks the agent understands for "near X" questions
LANDMARKS = {
    "mg road": (12.9756, 77.6050),
    "manyata tech park": (13.0475, 77.6210),
    "itpl": (12.9866, 77.7370),
    "forum mall": (12.9346, 77.6113),
    "silk board": (12.9177, 77.6233),
    "airport": (13.1986, 77.7066),
    "infosys electronic city": (12.8508, 77.6649),
    "lalbagh": (12.9507, 77.5848),
}

# Data quality thresholds
MAX_SESSION_MIN = 12 * 60
MAX_ENERGY_KWH = 150.0
