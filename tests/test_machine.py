"""Bandwidth kernel, cache description and the order of the measured bandwidths."""

import json
from pathlib import Path

import numpy as np
import pytest

from decode_attention_benchmark.machine import (
    Ceilings,
    hierarchy_violations,
    read_caches,
    read_kernel,
    set_threads,
    sum_repeated,
)
from decode_attention_benchmark.model import AttentionShape, predict
from decode_attention_benchmark.schema import SCHEMA_VERSION

RESULTS = Path(__file__).resolve().parents[1] / "results" / "results.json"


@pytest.mark.parametrize("chunks", [1, 2, 3, 2000])
def test_read_kernel_sum_is_exact(chunks: int) -> None:
    set_threads(min(chunks, 3))
    data = (np.arange(1001) % 7).astype(np.float32)
    assert read_kernel(data, 3, chunks) == 3 * int(data.sum())


def test_read_loop_sums_uneven_streams() -> None:
    data = np.arange(1, 11, dtype=np.float32)
    assert sum_repeated(data, 2) == 110.0


def test_each_ceiling_applies_up_to_its_working_set() -> None:
    """A call of 8.4 MB in a 12 MiB L3 uses the ceiling measured at 9 MiB, not at 6 MiB."""
    mib = 1024**2
    sets = [("L3", 12 * mib, 3 * mib, 50e9), ("L3", 12 * mib, 6 * mib, 40e9)]
    sets += [("L3", 12 * mib, 9 * mib, 20e9), ("DRAM", None, 256 * mib, 19e9)]
    keys = ("level", "capacity_bytes", "working_set_bytes", "read_bytes_per_s")
    bandwidth = [dict(zip(keys, values, strict=True)) for values in reversed(sets)]
    levels = Ceilings(1, 1e12, 0.0, 1.0, bandwidth).memory_levels()
    assert [x.capacity_bytes for x in levels] == [3 * mib, 6 * mib, 9 * mib, None]
    expected = {128: 40e9, 256: 20e9, 300: 19e9}
    for length, rate in expected.items():
        prediction = predict(AttentionShape(1, 32, 128, length), levels, 1e12)
        assert prediction.bandwidth_bytes_per_s == rate


def test_read_caches_skips_instruction_cache(tmp_path: Path) -> None:
    entries = [("Data", 1, "48K", "0,6"), ("Instruction", 1, "32K", "0,6")]
    entries += [("Unified", 3, "12M", "0-11"), ("Unified", 2, "512K", "0,6")]
    for index, values in enumerate(entries):
        (tmp_path / f"index{index}").mkdir()
        for name, text in zip(("type", "level", "size", "shared_cpu_list"), values, strict=True):
            (tmp_path / f"index{index}" / name).write_text(f"{text}\n")
    found = [(c.level, c.size_bytes, c.cpus_sharing) for c in read_caches(tmp_path)]
    assert found == [(1, 48 * 1024, 2), (2, 512 * 1024, 2), (3, 12 * 1024**2, 12)]


@pytest.mark.parametrize(
    ("threads", "reads", "expected"),
    [
        (1, (100e9, 109e9, 50e9, 15e9), []),
        (
            6,
            (100e9, 100e9, 100e9, 120e9),
            ["6 threads: DRAM at 256 MiB read bandwidth exceeds L3 at 6 MiB by 20"],
        ),
        (
            1,
            (100e9, 115e9, 50e9, 15e9),
            ["1 thread: L2 at 0.25 MiB read bandwidth exceeds L1 at 0.0234 MiB by 15"],
        ),
    ],
)
def test_bandwidth_order_allows_ten_percent_noise(
    threads: int, reads: tuple[float, ...], expected: list[str]
) -> None:
    names = ("L1", "L2", "L3", "DRAM")
    sizes = (24 * 1024, 256 * 1024, 6 * 1024**2, 256 * 1024**2)
    levels = [
        {"level": n, "working_set_bytes": s, "read_bytes_per_s": r}
        for n, s, r in zip(names, sizes, reads, strict=True)
    ]
    messages = hierarchy_violations([{"threads": threads, "bandwidth": list(reversed(levels))}])
    assert messages == [f"{text} percent" for text in expected]


@pytest.mark.skipif(not RESULTS.exists(), reason="no stored results")
def test_stored_bandwidths_are_ordered() -> None:
    """Stored read bandwidth falls from L1 to DRAM, allowing 10 percent between neighbours."""
    document = json.loads(RESULTS.read_text(encoding="utf-8"))
    assert document["schema_version"] == SCHEMA_VERSION, "stored results are out of date"
    assert hierarchy_violations(document["machine"]["ceilings"]) == []
