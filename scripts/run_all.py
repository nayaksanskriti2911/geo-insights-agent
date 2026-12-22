"""One command: generate data -> run pipeline -> train forecast -> evaluate agent -> charts."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_insights import forecast, generator, pipeline  # noqa: E402
from geo_insights.config import RESULTS  # noqa: E402
import make_report  # noqa: E402
import run_eval  # noqa: E402
import run_retrieval_eval  # noqa: E402

if __name__ == "__main__":
    meta = generator.generate()
    etl = pipeline.run(full=True)
    _, fm = forecast.train_and_evaluate()
    ev = run_eval.main()
    rev = run_retrieval_eval.main()
    make_report.main()
    RESULTS.mkdir(exist_ok=True)
    summary = {"generator": meta, "pipeline": etl, "forecast": fm, "agent_eval": ev, "retrieval_eval": rev}
    (RESULTS / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
