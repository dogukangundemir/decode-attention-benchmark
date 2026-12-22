"""Two single-precision implementations of decode attention and a float64 reference.

Tensors have shape ``(batch, heads, length, head_dim)``; the query has length one.
"""

import math
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as functional

from decode_attention_benchmark.model import AttentionShape

ABSOLUTE_TOLERANCE = 1e-6
RELATIVE_TOLERANCE = 1e-5

AttentionFunction = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def attention_plain(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Attention written out as matrix products and an explicit softmax."""
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    weights = torch.exp(scores - scores.amax(dim=-1, keepdim=True))
    return torch.matmul(weights / weights.sum(dim=-1, keepdim=True), value)


def attention_sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Attention through PyTorch's built-in scaled dot-product attention."""
    return functional.scaled_dot_product_attention(query, key, value)


IMPLEMENTATIONS: dict[str, AttentionFunction] = {"plain": attention_plain, "sdpa": attention_sdpa}


def make_inputs(shape: AttentionShape, seed: int) -> tuple[torch.Tensor, ...]:
    """Standard normal query, key cache and value cache in single precision."""
    generator = torch.Generator().manual_seed(seed)
    batch, heads, dim = shape.batch, shape.heads, shape.head_dim
    query = torch.randn(batch, heads, 1, dim, generator=generator)
    key = torch.randn(batch, heads, shape.cache_length, dim, generator=generator)
    value = torch.randn(batch, heads, shape.cache_length, dim, generator=generator)
    return query, key, value


def attention_reference(query: np.ndarray, key: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Attention in float64 with NumPy, one (batch, head) pair at a time."""
    batch, heads, _, head_dim = query.shape
    output = np.empty(query.shape, dtype=np.float64)
    for b in range(batch):
        for h in range(heads):
            scores = query[b, h].astype(np.float64) @ key[b, h].astype(np.float64).T
            weights = np.exp((scores - scores.max(axis=-1, keepdims=True)) / math.sqrt(head_dim))
            output[b, h] = weights @ value[b, h].astype(np.float64) / weights.sum(-1, keepdims=True)
    return output


def within_tolerance(candidate: np.ndarray, reference: np.ndarray) -> bool:
    """True if ``|candidate - reference| <= 1e-6 + 1e-5 |reference|`` everywhere."""
    bound = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(reference)
    return bool(np.all(np.abs(candidate.astype(np.float64) - reference) <= bound))
