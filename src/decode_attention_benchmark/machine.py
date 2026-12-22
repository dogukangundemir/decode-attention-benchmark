"""Cache sizes, bandwidth and arithmetic ceilings of the processor, and their order check.

A ceiling is an upper bound, so each one is the rate of the fastest sample.
"""

import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numba
import numpy as np
import psutil
import torch

from decode_attention_benchmark.model import MAIN_MEMORY, MemoryLevel
from decode_attention_benchmark.timing import measure

numba.config.THREADING_LAYER = "workqueue"
CPU_DIR = Path("/sys/devices/system/cpu")
COLUMNS = 128
CACHE_FRACTIONS = (0.25, 0.5, 0.75)


class CacheLevel(NamedTuple):
    """One data cache level and the number of logical processors sharing it."""

    level: int
    size_bytes: int
    cpus_sharing: int


def thread_label(threads: int) -> str:
    """Thread count such as ``1 thread`` or ``6 threads``."""
    return f"{threads} thread" if threads == 1 else f"{threads} threads"


@dataclass(frozen=True)
class Topology:
    """Logical processors, physical cores and data caches."""

    logical_cpus: int
    physical_cores: int
    caches: tuple[CacheLevel, ...]

    def capacities(self, threads: int) -> list[tuple[str, int | None]]:
        """Capacity of each cache level reachable by threads on distinct cores, then DRAM."""
        per_core = max(1, self.logical_cpus // self.physical_cores)
        levels: list[tuple[str, int | None]] = []
        for cache in self.caches:
            instances = max(1, self.logical_cpus // cache.cpus_sharing)
            used = min(instances, math.ceil(threads / max(1, cache.cpus_sharing // per_core)))
            levels.append((f"L{cache.level}", cache.size_bytes * used))
        return levels + [(MAIN_MEMORY, None)]


def read_caches(cache_dir: Path) -> tuple[CacheLevel, ...]:
    """Data and unified cache levels described in a sysfs ``cache`` directory."""
    levels = {}
    for index in sorted(cache_dir.glob("index*")):
        if (index / "type").read_text().strip() in ("Data", "Unified"):
            size = (index / "size").read_text().strip().upper().removesuffix("B")
            scale = {"K": 1024, "M": 1024**2, "G": 1024**3}.get(size[-1], 1)
            ranges = [p.partition("-") for p in (index / "shared_cpu_list").read_text().split(",")]
            sharing = sum(int(high or low) - int(low) + 1 for low, _, high in ranges)
            level = int((index / "level").read_text())
            levels[level] = CacheLevel(level, int(size.rstrip("KMG")) * scale, sharing)
    return tuple(levels[key] for key in sorted(levels))


def detect_topology(cpu_dir: Path = CPU_DIR) -> Topology:
    """Core counts and data caches; fails without cache sizes, which the model needs."""
    caches = read_caches(cpu_dir / "cpu0" / "cache")
    if not caches:
        raise RuntimeError(f"no data cache description found under {cpu_dir}")
    logical = os.cpu_count() or 1
    return Topology(logical, psutil.cpu_count(logical=False) or logical, caches)


def pin_to_physical_cores(cpu_dir: Path = CPU_DIR) -> list[int]:
    """Restrict the process, and threads created later, to one logical processor per core."""
    chosen: dict[str, int] = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        path = cpu_dir / f"cpu{cpu}" / "topology" / "thread_siblings_list"
        chosen.setdefault(path.read_text().strip() if path.exists() else str(cpu), cpu)
    os.sched_setaffinity(0, chosen.values())
    return sorted(os.sched_getaffinity(0))


@numba.njit(fastmath=True)
def sum_repeated(chunk: np.ndarray, repeats: int) -> float:
    """Sum ``chunk`` ``repeats`` times as four streams with independent accumulators.

    Four independent chains of additions overlap better than one, but the loop
    may still be slower than L1 and L2, so the rates there are lower bounds.
    """
    part = chunk.size // 4
    a, b = chunk[:part], chunk[part : 2 * part]
    c, d = chunk[2 * part : 3 * part], chunk[3 * part :]
    first = second = third = fourth = np.float32(0.0)
    for _ in range(repeats):
        for index in range(part):
            first += a[index]
            second += b[index]
            third += c[index]
            fourth += d[index]
        for index in range(part, d.size):
            fourth += d[index]
    return first + second + third + fourth


@numba.njit(parallel=True, fastmath=True)
def read_kernel(data: np.ndarray, repeats: int, chunks: int) -> float:
    """Sum ``data`` ``repeats`` times, one contiguous chunk per thread."""
    step = (data.size + chunks - 1) // chunks
    partial = np.zeros(chunks)
    for chunk in numba.prange(chunks):
        low = min(data.size, chunk * step)
        partial[chunk] = sum_repeated(data[low : min(data.size, low + step)], repeats)
    return partial.sum()


def set_threads(threads: int) -> None:
    """Use ``threads`` threads in PyTorch and in the compiled kernel."""
    torch.set_num_threads(threads)
    numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))


def fastest(function: Callable[[], object], repeats: int, samples: int) -> tuple[float, float]:
    """Shortest time of ``repeats`` calls over ``samples`` samples, and the relative spread."""

    def run() -> None:
        for _ in range(repeats):
            function()

    summary = measure(run, 1, min_repeats=samples, max_repeats=samples, seconds=0)
    return summary.min_s, summary.relative_iqr


def measure_bandwidth(
    level: str, capacity: int | None, size: int, threads: int, samples: int
) -> dict[str, Any]:
    """Read and copy bandwidth of a working set of about ``size`` bytes.

    Read bandwidth is the highest of a compiled loop in which every thread sums
    its own chunk, repeated ``torch.sum``, and repeated ``torch.mv`` of the array
    as a matrix of ``COLUMNS`` columns, the access pattern of ``q K^T``.
    """
    set_threads(threads)
    count = max(1, size // 4 // (threads * COLUMNS)) * threads * COLUMNS
    data = np.ones(count, dtype=np.float32)
    tensor = torch.from_numpy(data)
    matrix, vector = tensor.view(-1, COLUMNS), torch.ones(COLUMNS)
    out = torch.empty(count // COLUMNS)
    source, target = tensor[: count // 2], torch.zeros(count // 2)
    repeats = math.ceil(512 * 1024**2 / (4 * count))
    with torch.inference_mode():
        reads = {
            "compiled": fastest(lambda: read_kernel(data, repeats, threads), 1, samples),
            "library": fastest(lambda: torch.sum(tensor), repeats, samples),
            "matrix_vector": fastest(lambda: torch.mv(matrix, vector, out=out), repeats, samples),
        }
        copy_seconds, _ = fastest(lambda: target.copy_(source), repeats, samples)
    rates = {name: 4 * count * repeats / seconds for name, (seconds, _) in reads.items()}
    method = max(rates, key=rates.__getitem__)
    return {
        "level": level,
        "capacity_bytes": capacity,
        "working_set_bytes": 4 * count,
        "read_bytes_per_s": rates[method],
        "read_method": method,
        "read_relative_iqr": reads[method][1],
        "read_by_method": rates,
        "copy_bytes_per_s": 4 * count * repeats / copy_seconds,
    }


@dataclass(frozen=True)
class Ceilings:
    """Peak rate, processor time over wall time while measuring it, and bandwidth per level."""

    threads: int
    peak_operations_per_s: float
    peak_relative_iqr: float
    effective_threads: float
    bandwidth: list[dict[str, Any]]

    def memory_levels(self) -> list[MemoryLevel]:
        """Read bandwidths ordered by working set; each applies up to the set it was measured on.

        A call larger than every cache working set measured falls through to DRAM.
        """
        levels = [
            MemoryLevel(
                item["level"],
                None if item["capacity_bytes"] is None else item["working_set_bytes"],
                item["read_bytes_per_s"],
            )
            for item in self.bandwidth
        ]
        return sorted(levels, key=lambda x: (x.capacity_bytes is None, x.capacity_bytes or 0))


def measure_ceilings(topology: Topology, threads: int, samples: int, matrix_size: int) -> Ceilings:
    """Peak rate, and bandwidth at 25, 50 and 75 percent of each cache and on DRAM."""
    dram = min(1024**3, max(256 * 1024**2, 4 * max(c.size_bytes for c in topology.caches)))
    bandwidth = []
    for name, size in topology.capacities(threads):
        sets = [dram] if size is None else [int(size * f) for f in CACHE_FRACTIONS]
        bandwidth += [measure_bandwidth(name, size, s, threads, samples) for s in sets]
    left, right, out = (torch.rand(matrix_size, matrix_size) for _ in range(3))
    process = psutil.Process()
    with torch.inference_mode():
        busy, wall = sum(process.cpu_times()[:2]), time.perf_counter()
        seconds, spread = fastest(lambda: torch.mm(left, right, out=out), 1, samples)
        busy, wall = sum(process.cpu_times()[:2]) - busy, time.perf_counter() - wall
    return Ceilings(threads, 2.0 * matrix_size**3 / seconds, spread, busy / wall, bandwidth)


def describe(item: dict[str, Any]) -> str:
    """Level and working set of one bandwidth measurement, such as ``L3 at 6 MiB``."""
    return f"{item['level']} at {item['working_set_bytes'] / 1024**2:.3g} MiB"


def hierarchy_violations(ceilings: list[dict[str, Any]], tolerance: float = 0.1) -> list[str]:
    """Working sets reading faster than the next smaller one by more than noise (10 percent)."""
    messages = []
    for ceiling in ceilings:
        levels = sorted(ceiling["bandwidth"], key=lambda item: item["working_set_bytes"])
        for faster, slower in zip(levels, levels[1:], strict=False):
            excess = slower["read_bytes_per_s"] / faster["read_bytes_per_s"] - 1.0
            if excess > tolerance:
                messages.append(
                    f"{thread_label(ceiling['threads'])}: {describe(slower)} read bandwidth "
                    f"exceeds {describe(faster)} by {100 * excess:.0f} percent"
                )
    return messages
