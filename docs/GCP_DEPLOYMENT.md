# Running on Google Cloud

Everything in this repo runs locally with `python scripts/run_all.py`. This guide shows how each
local piece maps to Google Cloud, and how to try it with the **BigQuery sandbox** (free, no credit card).

| Local (runs in CI) | Google Cloud |
|---|---|
| `data/raw/*.jsonl` | Cloud Storage bucket `gs://<bucket>/raw/` |
| `pipeline.py` + `transforms.py` | Dataflow job `dataflow/beam_pipeline.py` (same `transforms.py`) |
| SQLite star schema | BigQuery dataset `ev` (`bigquery/schema.sql`), partitioned + clustered |
| `MERGE` on `session_id` (SQLite upsert) | BigQuery `MERGE` (`orchestration/sql/merge_fact.sql`) |
| Haversine distance, geohash | `ST_GEOGPOINT`, `ST_DISTANCE`, `ST_DWITHIN`, `ST_GEOHASH` (`bigquery/queries.sql`) |
| `forecast.py` (scikit-learn) | Same model on Vertex AI, or BigQuery ML `ARIMA_PLUS` / boosted trees |
| TF-IDF retriever (`rag.py`) | Vertex AI text embeddings + vector search |
| Rule-based planner | Gemini function calling (`agent.plan_gemini`, set `GEMINI_API_KEY`) |
| `scripts/run_all.py` | Cloud Composer DAG `orchestration/composer_dag.py` |
| matplotlib charts | Looker Studio dashboard on the BigQuery tables |

## 1. Try BigQuery (sandbox, free)

1. Open the BigQuery console with a Google account and create a project (the sandbox needs no billing).
2. Create a dataset `ev` (location: `asia-south1`).
3. Run the `CREATE TABLE` statements in `bigquery/schema.sql`.
4. Export the local tables to CSV and load them:
   ```bash
   python - <<'PY'
   import sqlite3, pandas as pd
   con = sqlite3.connect("data/warehouse.db")
   for t in ["dim_zone", "dim_station", "dim_date", "fact_charging_session"]:
       pd.read_sql_query(f"SELECT * FROM {t}", con).to_csv(f"data/{t}.csv", index=False)
   PY
   ```
   Upload each CSV through the console (Create table > Upload). For `dim_station`, add the geography column afterwards:
   `UPDATE ev.dim_station SET location = ST_GEOGPOINT(lon, lat) WHERE TRUE` (load lat/lon as columns first).
5. Run the queries in `bigquery/queries.sql` and compare with the local agent's answers.

## 2. Gemini planner

```bash
pip install -r requirements-gcp.txt
export GEMINI_API_KEY=...            # from Google AI Studio
python -m geo_insights.agent "Which zone had the highest revenue in the last 30 days?"
```
Gemini chooses the tool and its arguments from `TOOL_SPECS`; the tool itself still runs the SQL,
geospatial or model code, so numbers always come from the data. On any error the agent falls back
to the offline planner. Re-run `scripts/run_eval.py` to compare planners on the same 18 questions.

## 3. Dataflow (needs billing)

```bash
python dataflow/beam_pipeline.py --runner DataflowRunner --project $PROJECT --region asia-south1 \
  --temp_location gs://$BUCKET/tmp --input "gs://$BUCKET/raw/sessions/dt=2026-11-29/*.jsonl" \
  --stations_table $PROJECT:ev.dim_station --output_table $PROJECT:ev.stg_charging_session \
  --deadletter_table $PROJECT:ev.quarantine
```
You can test with `--runner DirectRunner` and a local `--input` path (it still reads `dim_station` from BigQuery).
