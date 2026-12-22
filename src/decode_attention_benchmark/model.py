"""Operation, byte and time model of single-token decode attention.

Per (batch, head) pair: scores ``q K^T`` and output ``p V`` take ``2 L D`` operations
each, the softmax six per score (scale, maximum, subtraction, exponential, sum,
division). Bytes are the query, keys, values and output, each moved once.
"""

from collections.abc import Sequence
from dataclasses import dataclass

SOFTMAX_OPS_PER_SCORE = 6
MAIN_MEMORY = "DRAM"


@dataclass(frozen=True)
class AttentionShape:
    """Shape of one decode attention call."""

    batch: int
    heads: int
    head_dim: int
    cache_length: int
    element_bytes: int = 4


@dataclass(frozen=True)
class MemoryLevel:
    """A measured read bandwidth and the largest working set it applies to (``None`` for DRAM)."""

    name: str
    capacity_bytes: int | None
    bandwidth_bytes_per_s: float


@dataclass(frozen=True)
class Prediction:
    """Predicted cost of one call under the roofline model."""

    operations: int
    bytes: int
    arithmetic_intensity: float
    memory_level: str
    ceiling_working_set_bytes: int | None
    bandwidth_bytes_per_s: float
    peak_operations_per_s: float
    memory_time_s: float
    compute_time_s: float
    predicted_s: float


def operation_count(shape: AttentionShape) -> int:
    """Floating-point operations of one call."""
    scores = shape.batch * shape.heads * shape.cache_length
    return 4 * scores * shape.head_dim + SOFTMAX_OPS_PER_SCORE * scores


def byte_count(shape: AttentionShape) -> int:
    """Compulsory bytes of one call: query, keys, values and output."""
    vectors = shape.batch * shape.heads * shape.head_dim
    return shape.element_bytes * vectors * (2 * shape.cache_length + 2)


def predict(shape: AttentionShape, levels: Sequence[MemoryLevel], peak: float) -> Prediction:
    """Predicted time max(bytes / bandwidth, operations / peak rate).

    The bandwidth is that of the first entry in ``levels``, ordered by
    capacity, whose capacity holds the bytes of the call.
    """
    operations, moved = operation_count(shape), byte_count(shape)
    level = next(x for x in levels if x.capacity_bytes is None or moved <= x.capacity_bytes)
    memory_time = moved / level.bandwidth_bytes_per_s
    return Prediction(
        operations=operations,
        bytes=moved,
        arithmetic_intensity=operations / moved,
        memory_level=level.name,
        ceiling_working_set_bytes=level.capacity_bytes,
        bandwidth_bytes_per_s=level.bandwidth_bytes_per_s,
        peak_operations_per_s=peak,
        memory_time_s=memory_time,
        compute_time_s=operations / peak,
        predicted_s=max(memory_time, operations / peak),
    )
