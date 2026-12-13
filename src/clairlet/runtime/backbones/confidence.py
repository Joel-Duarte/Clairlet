"""Shared token-probability summaries independent of model family."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ConfidenceSummary:
    mean_probability: float | None
    minimum_probability: float | None
    token_count: int


def summarize_token_logprobs(logprobs: Sequence[float]) -> ConfidenceSummary:
    """Return geometric-mean and minimum probabilities from selected-token logprobs."""
    if not logprobs:
        return ConfidenceSummary(None, None, 0)
    mean_logprob = sum(logprobs) / len(logprobs)
    return ConfidenceSummary(
        mean_probability=round(float(math.exp(mean_logprob)), 6),
        minimum_probability=round(float(math.exp(min(logprobs))), 6),
        token_count=len(logprobs),
    )
