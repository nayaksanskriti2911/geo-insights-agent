"""Cloud Composer (Airflow) DAG: daily batch on Google Cloud. Not executed in CI.

GCS file lands -> Dataflow validates and stages -> BigQuery MERGE (idempotent) -> data quality gate
-> retrain forecast. Uses providers from apache-airflow-providers-google.
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.google.cloud.operators.bigquery import BigQueryCheckOperator, BigQueryInsertJobOperator
from airflow.providers.google.cloud.operators.dataflow import DataflowStartFlexTemplateOperator
from airflow.providers.google.cloud.sensors.gcs import GCSObjectsWithPrefixExistenceSensor

PROJECT, REGION, BUCKET = "{{ var.value.gcp_project }}", "asia-south1", "{{ var.value.ev_bucket }}"
DS = "{{ ds }}"

with DAG(
    dag_id="ev_geo_insights_daily",
    start_date=datetime(2026, 9, 1),
    schedule="30 2 * * *",           # 08:00 IST
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=10)},
    tags=["ev", "geo", "genai"],
) as dag:
    wait_for_file = GCSObjectsWithPrefixExistenceSensor(
        task_id="wait_for_raw_file", bucket=BUCKET, prefix=f"raw/sessions/dt={DS}/",
        mode="reschedule", timeout=6 * 3600)

    validate_and_stage = DataflowStartFlexTemplateOperator(
        task_id="dataflow_validate_and_stage", project_id=PROJECT, location=REGION,
        body={"launchParameter": {
            "jobName": "ev-sessions-{{ ds_nodash }}",
            "containerSpecGcsPath": f"gs://{BUCKET}/templates/ev_sessions.json",
            "parameters": {"input": f"gs://{BUCKET}/raw/sessions/dt={DS}/*.jsonl",
                           "stations_table": f"{PROJECT}:ev.dim_station",
                           "output_table": f"{PROJECT}:ev.stg_charging_session",
                           "deadletter_table": f"{PROJECT}:ev.quarantine"}}})

    merge_fact = BigQueryInsertJobOperator(
        task_id="merge_into_fact", project_id=PROJECT, location=REGION,
        configuration={"query": {"query": "{% include 'sql/merge_fact.sql' %}", "useLegacySql": False}})

    dq_gate = BigQueryCheckOperator(
        task_id="dq_gate", use_legacy_sql=False, location=REGION,
        sql=f"""SELECT COUNTIF(energy_kwh < 0) = 0 AND COUNTIF(end_ts <= start_ts) = 0
                       AND COUNT(*) = COUNT(DISTINCT session_id)
                FROM `{PROJECT}.ev.fact_charging_session` WHERE session_date >= DATE_SUB('{DS}', INTERVAL 2 DAY)""")

    retrain = BigQueryInsertJobOperator(
        task_id="refresh_forecast_features", project_id=PROJECT, location=REGION,
        configuration={"query": {"query": "{% include 'sql/forecast_features.sql' %}", "useLegacySql": False}})

    wait_for_file >> validate_and_stage >> merge_fact >> dq_gate >> retrain
