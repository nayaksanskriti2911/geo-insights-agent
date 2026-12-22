import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from geo_insights import generator, pipeline  # noqa: E402
from geo_insights.config import RAW, WAREHOUSE_DB  # noqa: E402


@pytest.fixture(scope="session")
def built():
    """Generate the default dataset and warehouse once per test session."""
    meta = generator.generate()
    summary = pipeline.run(full=True)
    return meta, summary


@pytest.fixture
def small(tmp_path):
    """A small private dataset for incremental / idempotency tests."""
    raw = tmp_path / "raw"
    meta = generator.generate(seed=7, n_days=12, out=raw)
    return raw, meta
