"""Operation, byte and time model against hand-computed cases."""

import pytest

from decode_attention_benchmark.machine import CacheLevel, Topology
from decode_attention_benchmark.model import (
    AttentionShape,
    MemoryLevel,
    byte_count,
    operation_count,
    predict,
)

KIB = 1024
CACHES = (CacheLevel(1, 48 * KIB, 2), CacheLevel(2, 512 * KIB, 2), CacheLevel(3, 12288 * KIB, 12))
SIX_CORES = Topology(logical_cpus=12, physical_cores=6, caches=CACHES)


def test_counts_hand_cases() -> None:
    # scores 3 x (2 multiplications + 2 additions) = 12, output 3 x 2 x 2 = 12, softmax 3 x 6 = 18
    assert operation_count(AttentionShape(1, 1, 2, 3)) == 42
    # query 2 + keys 6 + values 6 + output 2 = 16 elements of 4 bytes
    assert byte_count(AttentionShape(1, 1, 2, 3)) == 64
    # 30 scores of 8 + 8 + 6 operations; keys 120 + values 120 + query 24 + output 24 elements
    assert operation_count(AttentionShape(2, 3, 4, 5)) == 30 * 22
    assert byte_count(AttentionShape(2, 3, 4, 5, element_bytes=2)) == 288 * 2
    shape = AttentionShape(batch=1, heads=32, head_dim=128, cache_length=4096)
    assert byte_count(shape) == 2 * 32 * 4096 * 128 * 4 + 2 * 32 * 128 * 4
    assert operation_count(shape) == 4 * 32 * 4096 * 128 + 6 * 32 * 4096


@pytest.mark.parametrize(
    ("shape", "level", "predicted"),
    [
        (AttentionShape(1, 1, 2, 3), "L1", 42 / 1e9),  # bytes 6.4 ns, operations 42 ns
        (AttentionShape(1, 1, 8, 4), "L2", 152 / 1e9),  # 320 bytes 64 ns, operations 152 ns
        (AttentionShape(2, 3, 4, 5), "DRAM", 1152 / 1e9),  # bytes 1152 ns, operations 660 ns
    ],
)
def test_predict_hand_cases(shape: AttentionShape, level: str, predicted: float) -> None:
    levels = [MemoryLevel("L1", 100, 1e10), MemoryLevel("L2", 1000, 5e9)]
    prediction = predict(shape, levels + [MemoryLevel("DRAM", None, 1e9)], peak=1e9)
    assert (prediction.memory_level, prediction.predicted_s) == (level, pytest.approx(predicted))


@pytest.mark.parametrize(
    ("cache_length", "threads", "level"),
    [
        (64, 1, "L3"),  # 4 x 32 x 128 x (2 x 64 + 2) = 2 129 920 bytes: above one L2 of 524 288
        (64, 6, "L2"),  # but within six L2 caches, 3 145 728 bytes
        (128, 6, "L3"),  # 4 227 072 bytes: above six L2 caches
        (1024, 6, "DRAM"),  # 33 587 200 bytes: above L3, 12 582 912 bytes
    ],
)
def test_predict_with_reachable_capacities(cache_length: int, threads: int, level: str) -> None:
    bandwidth = {"L1": 4e11, "L2": 2e11, "L3": 1e11, "DRAM": 2e10}
    levels = [MemoryLevel(n, c, bandwidth[n]) for n, c in SIX_CORES.capacities(threads)]
    shape = AttentionShape(batch=1, heads=32, head_dim=128, cache_length=cache_length)
    prediction = predict(shape, levels, peak=1e12)
    assert prediction.memory_level == level
    assert prediction.predicted_s == pytest.approx(byte_count(shape) / bandwidth[level])
