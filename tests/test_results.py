"""Timing statistics, result records, the results schema and the figure."""

import json
import statistics
import subprocess
import sys
from dataclasses import asdict, astuple
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from decode_attention_benchmark.benchmark import build_record
from decode_attention_benchmark.machine import Ceilings
from decode_attention_benchmark.model import AttentionShape, MemoryLevel, predict
from decode_attention_benchmark.plotting import plot_results
from decode_attention_benchmark.schema import SCHEMA_VERSION, validate_results
from decode_attention_benchmark.timing import measure, summarize

LEVELS = [MemoryLevel("L2", 2 * 1024**2, 1e11), MemoryLevel("DRAM", None, 2e10)]


def test_timing_matches_statistics_module() -> None:
    samples = [0.9, 1.3, 1.0, 5.0, 1.1, 1.2, 0.95]
    summary = summarize(samples)
    low, median, high = statistics.quantiles(samples, n=4, method="inclusive")
    assert (summary.p25_s, summary.median_s, summary.p75_s) == pytest.approx((low, median, high))
    assert (summary.min_s, summary.max_s, summary.repeats) == (0.9, 5.0, 7)
    assert summary.relative_iqr == pytest.approx((high - low) / median)
    assert measure(lambda: None, 2, 5, 5, seconds=0).repeats == 5
    assert measure(lambda: None, 0, 2, 9, seconds=1e6).repeats == 9


def record(length: int, factor: float) -> dict[str, Any]:
    """Record whose median time is ``factor`` times the predicted time."""
    shape = AttentionShape(1, 8, 64, length)
    prediction = predict(shape, LEVELS, 1e11)
    timing = summarize([prediction.predicted_s * f * factor for f in (0.9, 1.0, 1.1)])
    row = build_record("plain", 1, shape, prediction, timing)
    return row | {"max_abs_error": 1e-7, "within_tolerance": True}


def document() -> dict[str, Any]:
    fixed = {"working_set_bytes": 1024, "read_method": "compiled", "read_relative_iqr": 0.0}
    fixed |= {"read_by_method": {}, "copy_bytes_per_s": 1e9}
    keys = ("level", "capacity_bytes", "read_bytes_per_s")
    bandwidth = [fixed | dict(zip(keys, astuple(level), strict=True)) for level in LEVELS]
    machine = {"processor": "test", "logical_cpus": 2, "physical_cores": 1, "caches": []}
    machine |= {"processors_used": [0], "load_average_at_start": [0.0, 0.0, 0.0]}
    machine["ceilings"] = [asdict(Ceilings(1, 1e11, 0.0, 1.0, bandwidth))]
    machine["call_overhead"] = [record(1, 1.0)]
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": "2026-01-01T00:00:00+00:00",
        "run_seconds": 1.0,
        "environment": {},
        "settings": {},
        "machine": machine,
        "configurations": [record(128, 2.0), record(8192, 1.5)],
        "checks": {"passed": True, "violations": []},
    }


def test_record_ratio_and_ceiling() -> None:
    row = record(128, 3.0)
    assert row["ratio"] == pytest.approx(3.0)
    assert row["achieved_bytes_per_s"] == pytest.approx(row["bytes"] / row["measured"]["median_s"])
    assert (row["memory_level"], row["ceiling_exceeded"]) == ("L2", False)
    assert record(128, 0.5)["ceiling_exceeded"] is True


@pytest.mark.parametrize("field", ["ratio", "predicted_s", "within_tolerance", "measured"])
def test_schema_accepts_complete_and_rejects_incomplete_records(field: str) -> None:
    complete = document()
    validate_results(complete)
    del complete["configurations"][0][field]
    with pytest.raises(jsonschema.ValidationError):
        validate_results(complete)


RESULTS = Path(__file__).resolve().parents[1] / "results" / "results.json"


@pytest.mark.skipif(not RESULTS.exists(), reason="no stored results")
def test_stored_results_follow_schema() -> None:
    stored = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert stored["schema_version"] == SCHEMA_VERSION, "stored results are out of date"
    validate_results(stored)
    rows = stored["configurations"]
    assert len({(r["implementation"], r["threads"], r["cache_length"]) for r in rows}) == len(rows)
    lengths = sorted({r["cache_length"] for r in rows})
    assert lengths == [128 * 2**k for k in range(9)]
    assert len(rows) == len(lengths) * 2 * len(stored["machine"]["ceilings"])
    assert stored["checks"]["passed"]
    for row in rows:
        assert row["within_tolerance"]
        assert row["ratio"] == pytest.approx(row["measured"]["median_s"] / row["predicted_s"])
        assert row["predicted_s"] == max(row["memory_time_s"], row["compute_time_s"])


def test_figure_is_written(tmp_path: Path) -> None:
    plot_results(document(), tmp_path / "figure.png")
    assert (tmp_path / "figure.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.slow
def test_quick_run_writes_valid_results(tmp_path: Path) -> None:
    """The one command of the acceptance test, shortened, writing into a temporary directory.

    It measures every ceiling and allocates about 270 MB, so plain ``pytest`` deselects it.
    """
    script = Path(__file__).resolve().parents[1] / "run.py"
    command = [sys.executable, str(script), "--quick", "--threads", "1", "--output", str(tmp_path)]
    subprocess.run(command, check=True, capture_output=True, timeout=600)
    stored = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    validate_results(stored)
    lengths = [r["cache_length"] for r in stored["configurations"]]
    assert lengths == [128, 128, 1024, 1024, 8192, 8192]
    assert (tmp_path / "roofline.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
