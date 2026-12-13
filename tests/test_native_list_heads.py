from __future__ import annotations

import pytest

import clairlet.research.native_list_heads as head_module
from clairlet.research.native_list_heads import (
    SpanCandidate,
    deterministic_assembly,
    evaluate_list_stages,
)


def _inventory() -> list[SpanCandidate]:
    return [
        SpanCandidate("first", 0, 5, "alpha"),
        SpanCandidate("distractor", 12, 16, "beta"),
        SpanCandidate("second", 21, 25, "beta"),
    ]


def test_observability_distinguishes_unreachable_gold() -> None:
    candidates = _inventory()
    result = evaluate_list_stages(candidates, {"first", "second", "missing"}, [3, 0, 2])

    assert result.candidate_count == 3
    assert result.reachable_gold_count == 2
    assert result.retained_gold_count == 2
    assert result.selected_gold_count == 2
    assert result.exact_value is False


def test_observability_distinguishes_pruning_from_reach() -> None:
    candidates = _inventory()
    result = evaluate_list_stages(
        candidates,
        {"first", "second"},
        [3, 2, 1],
        keep_candidate_ids={"first", "distractor"},
        predicted_cardinality=2,
    )

    assert result.reachable_gold_count == 2
    assert result.post_prune_count == 2
    assert result.retained_gold_count == 1
    assert result.selected_gold_count == 1
    assert result.selected_candidate_ids == ("first", "distractor")
    assert result.emitted_values == ("alpha", "beta")
    assert result.exact_value is False


def test_observability_distinguishes_ranking_from_cardinality() -> None:
    candidates = _inventory()
    wrong_rank = evaluate_list_stages(
        candidates, {"first"}, [0, 4, 1], predicted_cardinality=1
    )
    wrong_count = evaluate_list_stages(
        candidates, {"first"}, [4, 3, 0], predicted_cardinality=2
    )

    assert wrong_rank.reachable_gold_count == wrong_rank.retained_gold_count == 1
    assert wrong_rank.predicted_cardinality == wrong_rank.gold_cardinality == 1
    assert wrong_rank.selected_gold_count == 0
    assert wrong_count.selected_gold_count == 1
    assert wrong_count.selected_count == 2
    assert wrong_count.exact_value is False


def test_deterministic_assembly_preserves_repeats_and_source_order() -> None:
    candidates = [
        SpanCandidate("late", 20, 23, "same"),
        SpanCandidate("early", 1, 4, "same"),
        SpanCandidate("middle", 10, 15, "other"),
    ]

    assert deterministic_assembly(candidates) == ("same", "other", "same")


def test_bad_candidate_inputs_are_rejected() -> None:
    candidates = _inventory()
    with pytest.raises(ValueError, match="one score"):
        evaluate_list_stages(candidates, {"first"}, [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_list_stages(candidates, {"first"}, [1.0] * 3, predicted_cardinality=-1)


def test_torch_heads_share_frozen_activation_shapes() -> None:
    torch = pytest.importorskip("torch")
    from clairlet.research.native_list_heads import (  # noqa: PLC0415
        ActivationSpanHead,
        CandidateOnlyHead,
        CardinalityHead,
        LinearMembershipHead,
        ListStatusHead,
        Rank64QuerySpanHead,
    )

    token_states = torch.randn(8, 12)
    span_indices = torch.tensor([[0, 2], [3, 5], [6, 8]])
    candidate_states = torch.randn(3, 12)
    query_state = torch.randn(12)

    assert CandidateOnlyHead(12)(candidate_states).shape == (3,)
    assert LinearMembershipHead(12)(token_states).shape == (8, 3)
    assert ActivationSpanHead(12)(token_states, span_indices).shape == (3,)
    assert Rank64QuerySpanHead(12)(query_state, candidate_states).shape == (3,)
    assert CardinalityHead(12, max_size=4)(query_state).shape == (5,)
    assert ListStatusHead(12)(query_state).shape == (4,)


def test_heads_explain_missing_optional_torch_dependency() -> None:
    if head_module.torch is None:
        with pytest.raises(ImportError, match="optional 'ml' dependencies"):
            head_module.CandidateOnlyHead(8)
