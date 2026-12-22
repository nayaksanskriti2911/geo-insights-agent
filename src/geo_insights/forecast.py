"""Next-day demand forecast per station (number of charging sessions).

Model: scikit-learn GradientBoostingRegressor on calendar + station + lag features,
compared with a simple baseline (mean of the previous 7 days). Time-based split: the last
14 days are held out, so the model never sees the future.
"""
import json
import sqlite3

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from .config import RESULTS, SEED, WAREHOUSE_DB

FEATURES = ["dow", "is_weekend", "zone_key", "chargers", "power_kw", "lag1", "lag7", "mean7", "day_idx"]
TEST_DAYS = 14


def daily_frame(db_path=WAREHOUSE_DB) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    df = pd.read_sql_query(
        """SELECT s.station_id, s.zone_key, s.chargers, s.power_kw, d.full_date, d.is_weekend,
                  COUNT(f.session_id) AS sessions
           FROM dim_station s CROSS JOIN dim_date d
           LEFT JOIN fact_charging_session f ON f.station_key = s.station_key AND f.date_key = d.date_key
           WHERE d.date_key <= (SELECT MAX(date_key) FROM fact_charging_session)
           GROUP BY s.station_id, d.date_key ORDER BY s.station_id, d.date_key""", con)
    con.close()
    df["full_date"] = pd.to_datetime(df["full_date"])
    df["dow"] = df["full_date"].dt.dayofweek
    df["day_idx"] = (df["full_date"] - df["full_date"].min()).dt.days
    g = df.groupby("station_id")["sessions"]
    df["lag1"] = g.shift(1)
    df["lag7"] = g.shift(7)
    df["mean7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    return df.dropna().reset_index(drop=True)


def train_and_evaluate(db_path=WAREHOUSE_DB, save=True):
    df = daily_frame(db_path)
    cutoff = df["day_idx"].max() - TEST_DAYS
    train, test = df[df.day_idx <= cutoff], df[df.day_idx > cutoff]
    model = GradientBoostingRegressor(random_state=SEED, n_estimators=200, max_depth=3, learning_rate=0.05)
    model.fit(train[FEATURES], train["sessions"])
    pred = model.predict(test[FEATURES])
    mae_model = mean_absolute_error(test["sessions"], pred)
    mae_base = mean_absolute_error(test["sessions"], test["mean7"])
    metrics = {"train_rows": int(len(train)), "test_rows": int(len(test)), "test_days": TEST_DAYS,
               "mae_model": round(float(mae_model), 3), "mae_baseline_mean7": round(float(mae_base), 3),
               "improvement_pct": round(float(100 * (mae_base - mae_model) / mae_base), 1)}
    if save:
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "forecast_metrics.json").write_text(json.dumps(metrics, indent=2))
        out = test[["station_id", "full_date", "sessions"]].copy()
        out["predicted"] = np.round(pred, 2)
        out.to_csv(RESULTS / "forecast_test_predictions.csv", index=False)
    return model, metrics


def forecast_next_day(model, db_path=WAREHOUSE_DB) -> pd.DataFrame:
    """Predict sessions for the day after the last loaded day, for every station."""
    df = daily_frame(db_path)
    last = df[df.day_idx == df.day_idx.max()].copy()
    hist = df.pivot(index="day_idx", columns="station_id", values="sessions")
    nxt = last.copy()
    nxt["day_idx"] += 1
    nxt["dow"] = (nxt["dow"] + 1) % 7
    nxt["is_weekend"] = (nxt["dow"] >= 5).astype(int)
    nxt["lag1"] = last["sessions"].values
    nxt["lag7"] = [hist[s].iloc[-7] for s in nxt.station_id]
    nxt["mean7"] = [hist[s].iloc[-7:].mean() for s in nxt.station_id]
    nxt["predicted_sessions"] = model.predict(nxt[FEATURES]).round(1)
    return nxt[["station_id", "zone_key", "predicted_sessions"]]


if __name__ == "__main__":
    _, m = train_and_evaluate()
    print(json.dumps(m, indent=2))
