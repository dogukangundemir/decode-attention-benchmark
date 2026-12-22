"""JSON Schema of ``results/results.json``: listed fields are required, typed ones checked.

Times are in seconds, rates in bytes or operations per second. Main fields of a configuration:

- ``operations``, ``bytes``, ``arithmetic_intensity``: model counts for one call and their quotient
- ``memory_level``, ``ceiling_working_set_bytes``: level the model assumes, and the working set
  on which the bandwidth used for the prediction was measured
- ``memory_time_s``, ``compute_time_s``, ``predicted_s``: model times; the larger one is predicted
- ``measured``: median, quartiles and extremes; ``relative_iqr`` is (p75 - p25) / median
- ``ratio``: measured median divided by predicted time
- ``ceiling_exceeded``: the median rate is above the ceiling used by the model
- ``max_abs_error``, ``within_tolerance``: comparison with the double-precision reference

In ``machine.ceilings``, ``effective_threads`` is processor time divided by wall time during the
matrix product, and ``read_method`` names the fastest of the read methods.
"""

from typing import Any

import jsonschema

SCHEMA_VERSION = "0.2"

_NUMBER = {"type": "number", "minimum": 0}
_POSITIVE = {"type": "number", "exclusiveMinimum": 0}
_COUNT = {"type": "integer", "minimum": 1}
_BOOLEAN = {"type": "boolean"}


def _object(*names: str, **typed: Any) -> dict[str, Any]:
    return {"type": "object", "required": [*names, *typed], "properties": typed}


def _array(items: dict[str, Any]) -> dict[str, Any]:
    return {"type": "array", "minItems": 1, "items": items}


# fmt: off
_TIMING = _object(
    "min_s", "max_s", "repeats",
    median_s=_POSITIVE, p25_s=_POSITIVE, p75_s=_POSITIVE, relative_iqr=_NUMBER,
)
_BANDWIDTH = _object(
    "level", "capacity_bytes", "working_set_bytes", "read_method", "read_by_method",
    read_bytes_per_s=_POSITIVE, read_relative_iqr=_NUMBER, copy_bytes_per_s=_POSITIVE,
)
_CEILINGS = _object(
    threads=_COUNT, peak_operations_per_s=_POSITIVE, peak_relative_iqr=_NUMBER,
    effective_threads=_NUMBER, bandwidth=_array(_BANDWIDTH),
)
_CONFIGURATION = _object(
    "implementation", "batch", "heads", "head_dim", "cache_length", "element_bytes",
    "operations",
    "bytes", "arithmetic_intensity", "memory_level", "ceiling_working_set_bytes",
    "bandwidth_bytes_per_s",
    "peak_operations_per_s", "memory_time_s", "compute_time_s", "achieved_bytes_per_s",
    "achieved_operations_per_s", "max_abs_error", "within_tolerance",
    threads=_COUNT, ceiling_exceeded=_BOOLEAN,
    predicted_s=_POSITIVE, measured=_TIMING, ratio=_POSITIVE,
)
_CHECKS = _object(passed=_BOOLEAN, violations={"type": "array", "items": {"type": "string"}})
_MACHINE = _object(
    "processor", "logical_cpus", "physical_cores", "processors_used", "load_average_at_start",
    "caches", ceilings=_array(_CEILINGS), call_overhead=_array(_CONFIGURATION),
)
RESULTS_SCHEMA = _object(
    "created_utc", "run_seconds", "environment", "settings", checks=_CHECKS,
    schema_version={"const": SCHEMA_VERSION}, machine=_MACHINE,
    configurations=_array(_CONFIGURATION),
)
# fmt: on


def validate_results(document: dict[str, Any]) -> None:
    """Raise ``jsonschema.ValidationError`` if ``document`` does not follow the schema."""
    jsonschema.validate(document, RESULTS_SCHEMA)
