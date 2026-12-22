"""Apache Beam pipeline: GCS JSON-lines -> validate -> BigQuery (with a dead-letter table).

Runs on Dataflow (or locally with the DirectRunner). It reuses the exact validation functions in
src/geo_insights/transforms.py, which are unit-tested in tests/. Not executed in CI (needs
apache-beam[gcp] and a GCP project); see docs/GCP_DEPLOYMENT.md.

Example (Dataflow):
  python dataflow/beam_pipeline.py \
    --runner DataflowRunner --project $PROJECT --region asia-south1 \
    --temp_location gs://$BUCKET/tmp \
    --input "gs://$BUCKET/raw/sessions/dt=2026-11-29/*.jsonl" \
    --stations_table $PROJECT:ev.dim_station \
    --output_table $PROJECT:ev.stg_charging_session \
    --deadletter_table $PROJECT:ev.quarantine
"""
import argparse
import json
import sys
from pathlib import Path

import apache_beam as beam
from apache_beam.options.pipeline_options import PipelineOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from geo_insights.transforms import clean_session  # noqa: E402

DEADLETTER = "deadletter"


class ValidateSession(beam.DoFn):
    def process(self, line, known_stations):
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            yield beam.pvalue.TaggedOutput(DEADLETTER, {"record_key": None, "reason": "bad_json", "record_json": line})
            return
        rec, reason = clean_session(raw, set(known_stations))
        if rec is None:
            yield beam.pvalue.TaggedOutput(DEADLETTER, {"record_key": raw.get("session_id"), "reason": reason,
                                                        "record_json": json.dumps(raw)})
        else:
            yield rec


def run(argv=None):
    p_args = argparse.ArgumentParser()
    p_args.add_argument("--input", required=True)
    p_args.add_argument("--stations_table", required=True)
    p_args.add_argument("--output_table", required=True)
    p_args.add_argument("--deadletter_table", required=True)
    args, beam_args = p_args.parse_known_args(argv)

    with beam.Pipeline(options=PipelineOptions(beam_args)) as p:
        stations = (p | "ReadStations" >> beam.io.ReadFromBigQuery(
                        query=f"SELECT station_id FROM `{args.stations_table.replace(':', '.')}`",
                        use_standard_sql=True)
                      | "StationIds" >> beam.Map(lambda r: r["station_id"]))
        results = (p | "ReadRaw" >> beam.io.ReadFromText(args.input)
                     | "Validate" >> beam.ParDo(ValidateSession(), beam.pvalue.AsList(stations))
                       .with_outputs(DEADLETTER, main="valid"))
        # Dedupe within the batch on session_id (the BigQuery MERGE handles re-runs across batches)
        (results.valid
         | "KeyById" >> beam.Map(lambda r: (r["session_id"], r))
         | "OnePerId" >> beam.CombinePerKey(lambda rs: next(iter(rs)))
         | "Values" >> beam.Values()
         | "WriteStaging" >> beam.io.WriteToBigQuery(
               args.output_table, write_disposition=beam.io.BigQueryDisposition.WRITE_TRUNCATE,
               create_disposition=beam.io.BigQueryDisposition.CREATE_NEVER))
        (results[DEADLETTER]
         | "WriteDeadletter" >> beam.io.WriteToBigQuery(
               args.deadletter_table, write_disposition=beam.io.BigQueryDisposition.WRITE_APPEND,
               create_disposition=beam.io.BigQueryDisposition.CREATE_NEVER))


if __name__ == "__main__":
    run()
