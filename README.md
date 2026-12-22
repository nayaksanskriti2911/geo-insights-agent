# Geo-Insights Agent: EV Charging Analytics with a GenAI Agent, RAG and MCP

[![CI](https://github.com/nayaksanskriti2911/geo-insights-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/nayaksanskriti2911/geo-insights-agent/actions)

An end-to-end data project for a (synthetic) network of **120 EV charging stations in Bengaluru**:

**ETL pipeline -> dimensional warehouse -> geospatial analytics -> ML forecast -> GenAI agent with tools + RAG -> dashboard**

Ask it questions in plain English:

```text
$ python -m geo_insights.agent "Find the nearest fast chargers to Manyata Tech Park"
Nearest stations to Manyata Tech Park: BLR-0090 1.74 km away (Hebbal, 30.0 kW, 8 chargers); ...

$ python -m geo_insights.agent "Which zone had the highest revenue in the last 30 days?"
HSR Layout has the highest revenue in the last 30 days: Rs 1,123,181 (next: Indiranagar).

$ python -m geo_insights.agent "What should I do if a charger is offline?"
If a charger reports offline for more than 10 minutes: 1) check the network status ... [source: maintenance_runbook.md > Charger offline]
```

The whole project runs locally and in GitHub Actions with no cloud account. The Google Cloud versions
(Dataflow, BigQuery with GEOGRAPHY, Cloud Composer, Gemini) are included as code with a deployment
guide: see [docs/GCP_DEPLOYMENT.md](docs/GCP_DEPLOYMENT.md).


## v2: production-style GenAI layer

| Capability | Where | What it does |
|---|---|---|
| **Hybrid search** | `retrieval.py` | BM25 keyword search + dense vector search, fused with Reciprocal Rank Fusion |
| **Reranking** | `retrieval.py` | Re-scores the top 10 candidates (heading match, query-term coverage); weights tuned on a dev split |
| **Context-window management** | `retrieval.py` `pack_context` | Packs chunks into a token budget, skips near-duplicates, truncates the last chunk, keeps citations |
| **Guardrails** | `guardrails.py` | Masks PII (email, phone, Aadhaar, PAN, Luhn-valid cards) in questions, context and answers; drops retrieved text with prompt-injection attempts |
| **Grounding** | `graph.py` | Answers policy questions only when retrieval supports them; otherwise abstains instead of guessing |
| **Agent graph** | `graph.py` | `guard_input -> route -> run_tool -> ground -> guard_output`, written with the LangGraph API (uses LangGraph when installed; a compatible built-in runner otherwise) |
| **MCP server** | `mcp_server.py` | Exposes all 7 tools over the Model Context Protocol (official Python SDK v2), stdio or HTTP |
| **MCP client workflow** | `scripts/mcp_client_demo.py` | Connects to the server and orchestrates a multi-step workflow (busiest zone -> peak hours -> top stations -> forecast -> runbook) |
| **Web research** | `graph.py` `web_search` | Tavily search tool, enabled with `TAVILY_API_KEY` |
| **Cloud LLMs** | `agent.plan_gemini` | Gemini API or **Vertex AI** (`GOOGLE_GENAI_USE_VERTEXAI=true`) as the planner, via function calling |
| **Model-upgrade gate** | `scripts/compare_planners.py` | Runs the same evaluation for a baseline and a candidate planner/model and fails if the candidate regresses |

### Retrieval results (test split, 20 answerable + 3 unanswerable questions)

| Retriever | Recall@1 | Recall@3 | MRR@5 |
|---|---|---|---|
| BM25 (keyword) | 0.70 | 0.95 | 0.82 |
| Dense (LSA embeddings) | 0.80 | 0.95 | 0.86 |
| Hybrid (RRF) | 0.80 | 0.95 | 0.86 |
| **Hybrid + rerank** | **0.80** | **0.95** | **0.87** |

Abstention (grounding guardrail) is correct on **91%** of test questions. Rerank weights and the abstain
threshold were tuned on the dev split only (odd question ids); numbers above are on the held-out test split.
Known gap: "I was billed two times" does not retrieve "Charged twice" (no shared words); a neural
embedder (`GEO_EMBEDDER=st`, or Vertex AI embeddings) is the fix, and a test keeps this visible.

### MCP

```bash
PYTHONPATH=src python -m geo_insights.mcp_server            # stdio server
PYTHONPATH=src python scripts/mcp_client_demo.py            # client orchestrating a workflow
```
Example output of the client workflow:
```text
MCP tools available: zone_summary, top_stations, nearest_stations, peak_hours, forecast, search_docs, ask
Busiest zone by revenue (30 days): HSR Layout
Peak hours: 18:00, 17:00, 08:00
Top stations: BLR-0014, BLR-0070, BLR-0071
Forecast for tomorrow: about 100 sessions
```

### What runs where
Everything above runs offline in CI (37 tests). LangGraph, sentence-transformers, Chroma, Tavily and
Gemini/Vertex AI are optional (`requirements-genai.txt`); the code switches to them when installed or
configured. A second CI job runs the agent tests with real LangGraph installed.

## Architecture

```mermaid
flowchart LR
  A[Raw JSON-lines<br/>stations + daily sessions] --> B[Validate & clean<br/>transforms.py]
  B -->|bad rows + reason| Q[(quarantine)]
  B --> C[Incremental, idempotent load<br/>MERGE on session_id]
  C --> W[(Star schema<br/>fact_charging_session<br/>dim_station / dim_zone / dim_date)]
  W --> F[Forecast model<br/>scikit-learn]
  W --> T[Agent tools<br/>SQL + geospatial]
  K[Knowledge base<br/>policies, runbooks] --> R[Retriever - RAG]
  F --> AG[Agent<br/>planner: rules or Gemini]
  T --> AG
  R --> AG
  AG --> U[Answer + source]
  W --> D[Charts / Looker Studio]
```

| Layer | Local (runs in CI) | Google Cloud equivalent |
|---|---|---|
| Ingestion + validation | `pipeline.py`, `transforms.py` | Dataflow (`dataflow/beam_pipeline.py`, same transforms) |
| Warehouse | SQLite star schema | BigQuery, partitioned by date, clustered, `GEOGRAPHY` column |
| Geospatial | geohash + haversine | `ST_GEOGPOINT`, `ST_DWITHIN`, `ST_DISTANCE`, `ST_GEOHASH` |
| ML | GradientBoosting forecast | Vertex AI / BigQuery ML |
| RAG | TF-IDF retriever | Vertex AI embeddings + vector search |
| Agent planner | rule-based router | Gemini function calling |
| Orchestration | `scripts/run_all.py` | Cloud Composer DAG (`orchestration/composer_dag.py`) |

## Results (from `python scripts/run_all.py`)

**Data pipeline:** 48,925 raw rows over 90 daily files -> **46,795 loaded**, 1,860 quarantined with a reason,
270 duplicates removed. Every injected issue was caught with the exact count:

| Issue injected by the generator | Injected | Caught |
|---|---|---|
| Negative energy | 180 | 180 |
| End time before start time | 90 | 90 |
| Unknown station ID | 90 | 90 |
| Missing energy value | 90 | 90 |
| Session longer than 12 h | 30 | 30 |
| Duplicate records | 270 | 270 |
| Stations with impossible coordinates | 3 | 3 (their 1,380 sessions held as `station_quarantined`) |
| Late-arriving rows (in the next day's file) | 356 | all placed on their correct event date |

Tests also check that **an incremental run (file by file) produces exactly the same table as a full load**,
and that **replaying every file changes nothing** (idempotent MERGE).

**Forecast:** next-day sessions per station, 14 held-out days: MAE **1.80** vs **1.93** for a
7-day-average baseline (**7.1% better**).

**Agent:** 18 evaluation questions across 6 tools: right tool **18/18**, correct answer **18/18**.
Numeric answers are checked against values recomputed independently with pandas, and policy answers
must cite the right document section. See [results/eval_report.md](results/eval_report.md).

![Revenue by zone](docs/images/zone_revenue.png)
![Station map](docs/images/station_map.png)
![Hourly demand](docs/images/hourly_demand.png)
![Forecast](docs/images/forecast.png)

## Data model

```
dim_zone (zone_key, zone_name, centre)            dim_date (date_key, full_date, day_of_week, is_weekend, ...)
      \                                                  /
dim_station (station_key, station_id, location, geohash6, zone_key, chargers, power_kw)
      \                                                /
       fact_charging_session (session_id, station_key, date_key, start_ts, end_ts, start_hour,
                              duration_min, energy_kwh, amount_inr, vehicle_type, payment)
grain: one row per charging session
```

## Run it

```bash
pip install -r requirements.txt
python scripts/run_all.py            # generate -> pipeline -> forecast -> eval -> charts
python -m pytest -q                  # 37 tests
PYTHONPATH=src python -m geo_insights.agent "Peak hours in Koramangala?"
PYTHONPATH=src python -m geo_insights.pipeline            # incremental: only new files
```

## Project layout

```
src/geo_insights/   config, geo, generator, transforms, warehouse, pipeline, forecast, rag, agent,
                    retrieval, guardrails, graph (v2 agent), mcp_server
dataflow/           Apache Beam pipeline for Dataflow
bigquery/           BigQuery DDL (partitioned, clustered, GEOGRAPHY) + MERGE + geospatial queries
orchestration/      Cloud Composer (Airflow) DAG + SQL
kb/                 knowledge base for retrieval (synthetic policies and runbooks)
eval/               agent evaluation questions
scripts/            run_all, run_eval, make_report
results/            metrics and evaluation reports
tests/              pytest
```

## Design notes

- **One set of validation rules** (`transforms.py`) is used by both the local pipeline and the Beam pipeline,
  so the logic is tested once.
- **Incremental by file tracking + idempotent MERGE**: safe to re-run or replay any day.
- **Each bad row gets exactly one reason** (checks run in a fixed order), so quarantine counts are exact.
- **The agent never makes up numbers**: the planner only chooses a tool and arguments; SQL, geospatial
  code or the model produce the values, and every answer carries its source.
- **Limitations**: the data is synthetic; the rule-based planner is tuned to these question types
  (the Gemini planner is the general version); utilisation is low because demand was simulated
  conservatively; the GCP code paths have not been run in CI.

All data in this repository is synthetic and generated by `src/geo_insights/generator.py`.
