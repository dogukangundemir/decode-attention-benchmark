"""End-to-end experiment: ceilings, model, timed calls, checks and the results document."""

import datetime as dt
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any

import numba
import numpy as np
import psutil
import torch

from decode_attention_benchmark import attention, machine
from decode_attention_benchmark.model import AttentionShape, Prediction, predict
from decode_attention_benchmark.schema import SCHEMA_VERSION, validate_results
from decode_attention_benchmark.timing import TimingSummary, measure


@dataclass
class Settings:
    """Parameters of one run; empty ``thread_counts`` means one thread and one per core."""

    batch: int = 1
    heads: int = 32
    head_dim: int = 128
    cache_lengths: tuple[int, ...] = tuple(2**power for power in range(7, 16))
    thread_counts: tuple[int, ...] = ()
    warmup: int = 3
    min_repeats: int = 7
    max_repeats: int = 200
    target_seconds: float = 0.5
    ceiling_samples: int = 7
    matrix_size: int = 2048


def build_record(
    name: str, threads: int, shape: AttentionShape, prediction: Prediction, timing: TimingSummary
) -> dict[str, Any]:
    """Prediction and measurement of one call; ``ceiling_exceeded``: faster than the ceiling."""
    achieved_bytes = prediction.bytes / timing.median_s
    achieved_operations = prediction.operations / timing.median_s
    exceeded = achieved_bytes > prediction.bandwidth_bytes_per_s
    exceeded |= achieved_operations > prediction.peak_operations_per_s
    return (
        {"implementation": name, "threads": threads}
        | asdict(shape)
        | asdict(prediction)
        | {
            "measured": asdict(timing),
            "ratio": timing.median_s / prediction.predicted_s,
            "achieved_bytes_per_s": achieved_bytes,
            "achieved_operations_per_s": achieved_operations,
            "ceiling_exceeded": exceeded,
        }
    )


def measure_length(
    settings: Settings, length: int, ceilings: list[machine.Ceilings], reverse: bool = False
) -> list[dict[str, Any]]:
    """Checked and timed records of every thread count and implementation for one length.

    ``reverse`` times the implementations in reverse order, so that alternating it
    between lengths keeps a fixed order from favouring one implementation.
    """
    shape = AttentionShape(settings.batch, settings.heads, settings.head_dim, length)
    inputs = attention.make_inputs(shape, seed=length)
    reference = attention.attention_reference(*(tensor.numpy() for tensor in inputs))
    policy = (settings.warmup, settings.min_repeats, settings.max_repeats, settings.target_seconds)
    records = []
    for ceiling in ceilings:
        machine.set_threads(ceiling.threads)
        prediction = predict(shape, ceiling.memory_levels(), ceiling.peak_operations_per_s)
        order = list(attention.IMPLEMENTATIONS.items())
        for name, function in reversed(order) if reverse else order:
            with torch.inference_mode():
                output = function(*inputs).numpy()
                timing = measure(lambda f=function: f(*inputs), *policy)
            record = build_record(name, ceiling.threads, shape, prediction, timing)
            record["max_abs_error"] = float(np.max(np.abs(output - reference)))
            record["within_tolerance"] = attention.within_tolerance(output, reference)
            records.append(record)
            label = f"length {length}, {machine.thread_label(ceiling.threads)}, {name}"
            print(f"{label}: ratio {record['ratio']:.2f}", file=sys.stderr)
    return records


def run_benchmark(settings: Settings) -> dict[str, Any]:
    """Run the experiment; ``call_overhead`` holds calls with a cache of length one."""
    started, load_average = time.perf_counter(), list(psutil.getloadavg())
    processors = machine.pin_to_physical_cores()
    topology = machine.detect_topology()
    cores = min(topology.physical_cores, len(processors))
    ceilings = [
        machine.measure_ceilings(topology, threads, settings.ceiling_samples, settings.matrix_size)
        for threads in settings.thread_counts or sorted({1, cores})
    ]
    overhead = measure_length(settings, 1, ceilings)
    configurations = []
    for index, length in enumerate(settings.cache_lengths):
        configurations += measure_length(settings, length, ceilings, reverse=index % 2 == 1)
    rows = [asdict(ceiling) for ceiling in ceilings]
    violations = machine.hierarchy_violations(rows) + [
        f"{r['implementation']}, {machine.thread_label(r['threads'])}, length "
        f"{r['cache_length']}: faster than the {r['memory_level']} ceiling the model used"
        for r in configurations
        if r["ceiling_exceeded"]
    ]
    with open("/proc/cpuinfo", encoding="utf-8") as handle:
        names = [line.split(":", 1)[1].strip() for line in handle if line.startswith("model name")]
    versions = {module.__name__: module.__version__ for module in (np, torch, numba)}
    document = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "run_seconds": time.perf_counter() - started,
        "environment": versions | {"python": platform.python_version(), "os": platform.platform()},
        "settings": asdict(settings) | {"thread_counts": [c.threads for c in ceilings]},
        "machine": {
            "processor": names[0] if names else platform.processor(),
            "logical_cpus": topology.logical_cpus,
            "physical_cores": topology.physical_cores,
            "processors_used": processors,
            "load_average_at_start": load_average,
            "caches": [cache._asdict() for cache in topology.caches],
            "ceilings": rows,
            "call_overhead": overhead,
        },
        "configurations": configurations,
        "checks": {"passed": not violations, "violations": violations},
    }
    validate_results(json.loads(json.dumps(document)))
    return document
