"""Both implementations against the float64 reference, and the reference against plain loops."""

import math

import numpy as np
import pytest
import torch

from decode_attention_benchmark.attention import (
    IMPLEMENTATIONS,
    attention_reference,
    make_inputs,
    within_tolerance,
)
from decode_attention_benchmark.model import AttentionShape

SHAPES = [(1, 1, 8, 1), (1, 4, 64, 128), (2, 8, 128, 1000), (1, 32, 128, 4096)]


def test_reference_matches_scalar_loops() -> None:
    query, key, value = (t.numpy() for t in make_inputs(AttentionShape(2, 3, 5, 7), seed=1))
    expected = np.zeros((2, 3, 1, 5))
    for b, h in np.ndindex(2, 3):
        q = [float(x) for x in query[b, h, 0]]
        scores = [math.fsum(x * float(k) for x, k in zip(q, row, strict=True)) for row in key[b, h]]
        weights = [math.exp((s - max(scores)) / math.sqrt(5)) for s in scores]
        for d in range(5):
            column = [w * float(v) for w, v in zip(weights, value[b, h, :, d], strict=True)]
            expected[b, h, 0, d] = math.fsum(column) / math.fsum(weights)
    actual = attention_reference(query, key, value)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def output_and_reference(
    name: str, shape: AttentionShape, seed: int, scale: float = 1.0
) -> tuple[np.ndarray, ...]:
    """Output of one implementation and of the reference for the same inputs."""
    query, key, value = make_inputs(shape, seed)
    with torch.inference_mode():
        output = IMPLEMENTATIONS[name](query * scale, key, value).numpy()
    return output, attention_reference((query * scale).numpy(), key.numpy(), value.numpy())


@pytest.mark.parametrize("name", sorted(IMPLEMENTATIONS))
@pytest.mark.parametrize("shape", SHAPES)
def test_implementation_matches_reference(name: str, shape: tuple[int, int, int, int]) -> None:
    output, reference = output_and_reference(name, AttentionShape(*shape), seed=shape[-1])
    assert output.shape == reference.shape
    assert within_tolerance(output, reference)
    assert not within_tolerance(output + 1e-4, reference)


@pytest.mark.parametrize("name", sorted(IMPLEMENTATIONS))
def test_implementation_is_stable_for_large_scores(name: str) -> None:
    """Scores spread by about 40 overflow a softmax that does not subtract the maximum.

    Rounding grows with the exponential, so the bound here is 1e-4 + 1e-4 |reference|.
    """
    shape = AttentionShape(1, 2, 32, 256)
    output, reference = output_and_reference(name, shape, seed=7, scale=40.0)
    assert np.all(np.isfinite(output))
    np.testing.assert_allclose(output, reference, rtol=1e-4, atol=1e-4)
