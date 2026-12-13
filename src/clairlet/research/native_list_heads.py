"""CPU-friendly native list heads over frozen token and candidate activations.

This module defines model components only. It does not load a backbone, tokenize,
fit parameters, or make claims about extraction quality. All heads accept the same
frozen query state and source/candidate representations so comparisons can share
one prefill and one candidate inventory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

try:
    import torch
    from torch import Tensor, nn
except ImportError:  # pragma: no cover - depends on optional ML extra
    torch = None
    nn = None
    Tensor = object

_ModuleBase = nn.Module if nn is not None else object


def _require_torch() -> None:
    if nn is None:
        raise ImportError("head models require Clairlet's optional 'ml' dependencies")


class CandidateOnlyHead(_ModuleBase):
    """Linear per-occurrence scorer using candidate activations only."""

    def __init__(self, candidate_dim: int):
        _require_torch()
        super().__init__()
        self.score = nn.Linear(candidate_dim, 1)

    def forward(self, candidate_states: Tensor) -> Tensor:
        return self.score(candidate_states).squeeze(-1)


class LinearMembershipHead(_ModuleBase):
    """Token-level O/B/I classifier over frozen query-conditioned states."""

    def __init__(self, hidden_dim: int, labels: int = 3):
        _require_torch()
        super().__init__()
        if labels != 3:
            raise ValueError("BIO membership requires exactly O, B and I labels")
        self.classifier = nn.Linear(hidden_dim, labels)

    def forward(self, token_states: Tensor) -> Tensor:
        return self.classifier(token_states)


class ActivationSpanHead(_ModuleBase):
    """Linear span scorer from pooled source activations and boundary states."""

    def __init__(self, hidden_dim: int):
        _require_torch()
        super().__init__()
        self.score = nn.Linear(hidden_dim * 3, 1)

    def forward(self, token_states: Tensor, span_indices: Tensor) -> Tensor:
        """Score [start, end) spans; ``span_indices`` has shape ``[N, 2]``."""
        if span_indices.ndim != 2 or span_indices.shape[-1] != 2:
            raise ValueError("span_indices must have shape [N, 2]")
        starts, ends = span_indices.unbind(dim=-1)
        if torch.any(ends <= starts):
            raise ValueError("spans must be non-empty half-open intervals")
        left = token_states[starts]
        right = token_states[ends - 1]
        pooled = torch.stack(
            [token_states[a:b].mean(dim=0) for a, b in zip(starts.tolist(), ends.tolist())]
        )
        return self.score(torch.cat((left, right, pooled), dim=-1)).squeeze(-1)


class Rank64QuerySpanHead(_ModuleBase):
    """Rank-64 query-conditioned scorer over candidate/span activations."""

    def __init__(self, hidden_dim: int, rank: int = 64):
        _require_torch()
        super().__init__()
        self.query = nn.Linear(hidden_dim, rank, bias=False)
        self.candidate = nn.Linear(hidden_dim, rank, bias=False)
        self.bias = nn.Linear(hidden_dim, 1)
        self.scale = rank**-0.5

    def forward(self, query_state: Tensor, candidate_states: Tensor) -> Tensor:
        query = self.query(query_state)
        candidate = self.candidate(candidate_states)
        if query.ndim == 1:
            interaction = (candidate * query).sum(dim=-1)
        elif query.ndim == 2 and query.shape[0] == candidate_states.shape[0]:
            interaction = (candidate * query).sum(dim=-1)
        elif query.ndim == 2 and query.shape[0] == 1:
            interaction = (candidate * query[0]).sum(dim=-1)
        else:
            raise ValueError("query_state must be [D], [1, D], or one state per candidate")
        return interaction * self.scale + self.bias(candidate_states).squeeze(-1)


class CardinalityHead(_ModuleBase):
    """Predict list size from one frozen query state (classes 0 through max_size)."""

    def __init__(self, hidden_dim: int, max_size: int = 16):
        _require_torch()
        super().__init__()
        if max_size < 0:
            raise ValueError("max_size must be non-negative")
        self.max_size = max_size
        self.classifier = nn.Linear(hidden_dim, max_size + 1)

    def forward(self, query_state: Tensor) -> Tensor:
        return self.classifier(query_state)


class ListStatusHead(_ModuleBase):
    """Classify a list field as present, missing, ambiguous or unsupported."""

    LABELS = ("present", "missing", "ambiguous", "unsupported")

    def __init__(self, hidden_dim: int):
        _require_torch()
        super().__init__()
        self.classifier = nn.Linear(hidden_dim, len(self.LABELS))

    def forward(self, query_state: Tensor) -> Tensor:
        return self.classifier(query_state)


@dataclass(frozen=True)
class SpanCandidate:
    """A stable occurrence identity and half-open character span."""

    candidate_id: str
    start: int
    end: int
    value: str


@dataclass(frozen=True)
class ListObservability:
    """Counts that locate failures in reach, pruning, ranking or cardinality."""

    candidate_count: int
    reachable_gold_count: int
    post_prune_count: int
    retained_gold_count: int
    selected_count: int
    selected_gold_count: int
    selected_candidate_ids: tuple[str, ...]
    predicted_cardinality: int
    gold_cardinality: int
    emitted_values: tuple[str, ...]
    exact_value: bool


def evaluate_list_stages(
    candidates: Sequence[SpanCandidate],
    gold_candidate_ids: set[str],
    scores: Sequence[float],
    *,
    keep_candidate_ids: set[str] | None = None,
    predicted_cardinality: int | None = None,
) -> ListObservability:
    """Evaluate stage boundaries with an explicit candidate and score fixture.

    The candidate sequence is the full reachable inventory. ``keep_candidate_ids``
    models pruning; scores rank only retained candidates. Selected spans are
    assembled deterministically in document order, with candidate ID as a tie
    breaker. Gold order is supplied separately through ``gold_candidate_ids``
    only as a set, so this helper evaluates set-valued lists.
    """
    if len(candidates) != len(scores):
        raise ValueError("one score is required for every candidate")
    ids = [candidate.candidate_id for candidate in candidates]
    if len(ids) != len(set(ids)):
        raise ValueError("candidate IDs must be unique occurrences")
    unknown_gold = gold_candidate_ids.difference(ids)
    reachable = gold_candidate_ids.intersection(ids)
    kept = [
        (candidate, float(score))
        for candidate, score in zip(candidates, scores)
        if keep_candidate_ids is None or candidate.candidate_id in keep_candidate_ids
    ]
    retained_gold = sum(candidate.candidate_id in gold_candidate_ids for candidate, _ in kept)
    cardinality = len(gold_candidate_ids) if predicted_cardinality is None else predicted_cardinality
    if cardinality < 0:
        raise ValueError("predicted_cardinality must be non-negative")
    ranked = sorted(kept, key=lambda pair: (-pair[1], pair[0].start, pair[0].end, pair[0].candidate_id))
    selected = [candidate for candidate, _ in ranked[:cardinality]]
    selected_gold = sum(candidate.candidate_id in gold_candidate_ids for candidate in selected)
    assembled = tuple(
        candidate.value
        for candidate in sorted(selected, key=lambda item: (item.start, item.end, item.candidate_id))
    )
    assembled_ids = tuple(
        candidate.candidate_id
        for candidate in sorted(selected, key=lambda item: (item.start, item.end, item.candidate_id))
    )
    expected = tuple(
        candidate.value
        for candidate in sorted(
            (candidate for candidate in candidates if candidate.candidate_id in gold_candidate_ids),
            key=lambda item: (item.start, item.end, item.candidate_id),
        )
    )
    return ListObservability(
        candidate_count=len(candidates),
        reachable_gold_count=len(reachable),
        post_prune_count=len(kept),
        retained_gold_count=retained_gold,
        selected_count=len(selected),
        selected_gold_count=selected_gold,
        selected_candidate_ids=assembled_ids,
        predicted_cardinality=cardinality,
        gold_cardinality=len(gold_candidate_ids),
        emitted_values=assembled,
        exact_value=(
            not unknown_gold
            and cardinality == len(gold_candidate_ids)
            and selected_gold == len(gold_candidate_ids)
            and assembled == expected
        ),
    )


def deterministic_assembly(candidates: Sequence[SpanCandidate]) -> tuple[str, ...]:
    """Assemble selected occurrences in source order without collapsing repeats."""
    return tuple(
        candidate.value
        for candidate in sorted(candidates, key=lambda item: (item.start, item.end, item.candidate_id))
    )
