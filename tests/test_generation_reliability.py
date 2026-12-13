"""CPU-only tests for optional Flash decode reliability tracking."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import torch

from clairlet.runtime.generation_reliability import (
    JsonPrefixTracker,
    completed_json_diagnostics,
    install_generation_reliability_hook,
)


def _list_metrics(row: dict[str, object], prediction: dict[str, object] | None) -> dict[str, object]:
    gold = row["expected_value"]
    predicted = prediction.get("value") if prediction else None
    valid = bool(prediction and prediction.get("valid"))
    if not isinstance(gold, list):
        return {
            "gold_member_count": None,
            "predicted_member_count": len(predicted) if isinstance(predicted, list) else None,
            "exact_member_matches_unordered": None,
            "member_precision_exact_surface": None,
            "member_recall_exact_surface": None,
            "exact_ordered_list_surface": False,
            "exact_grouping_and_semantics": False,
            "semantic_exact": False,
        }
    if not isinstance(predicted, list):
        predicted = []
    matches = sum((Counter(gold) & Counter(predicted)).values())
    precision = matches / len(predicted) if predicted else (1.0 if not gold else 0.0)
    recall = matches / len(gold) if gold else (1.0 if not predicted else 0.0)
    exact = valid and predicted == gold
    return {
        "gold_member_count": len(gold),
        "predicted_member_count": len(predicted),
        "exact_member_matches_unordered": matches,
        "member_precision_exact_surface": precision,
        "member_recall_exact_surface": recall,
        "exact_ordered_list_surface": exact,
        "exact_grouping_and_semantics": exact,
        "semantic_exact": exact,
    }


class _Tokenizer:
    pieces = {0: " ", 1: "\n", 2: "invalid", 3: "value", 4: "}"}

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool,
        clean_up_tokenization_spaces: bool,
    ) -> str:
        assert not skip_special_tokens
        assert not clean_up_tokenization_spaces
        return "".join(self.pieces[token] for token in token_ids)


def test_tracker_distinguishes_external_stall_from_string_content() -> None:
    tracker = JsonPrefixTracker()
    for token in [10, 11, 12]:
        tracker.feed(token, " ")
    assert tracker.external_whitespace_streak == 3
    assert tracker.would_suppress(" ", threshold=3)

    tracker.feed(13, '"')
    tracker.feed(14, " ")
    assert tracker.in_string
    assert tracker.external_whitespace_streak == 0
    assert tracker.string_content_chars == 1
    assert not tracker.would_suppress(" ", threshold=1)


def test_cap_summary_reports_incomplete_without_closing_or_repairing() -> None:
    tracker = JsonPrefixTracker()
    for token, piece in enumerate('{"items":[{"name":'.split()):
        tracker.feed(token, piece)
    summary = tracker.summary(finish="cap", cap=10)
    assert summary["incomplete"] is True
    assert summary["cap_hit"] is True
    assert summary["remaining_tokens"] == 10 - tracker.token_count
    assert summary["awaiting_value_after_colon"] is True
    assert summary["open_brackets_at_end"] == ["{", "[", "{"]


def test_completed_json_diagnostics_count_duplicate_properties_and_members() -> None:
    output = completed_json_diagnostics('[{"x":1,"x":2},{"x":1,"x":2}]')
    assert output == {
        "complete_json_observable": True,
        "duplicate_property_count": 2,
        "duplicate_member_count": 1,
        "member_count": 2,
    }


def test_incomplete_json_reports_duplicate_counts_as_unmeasured() -> None:
    output = completed_json_diagnostics('[{"x":1,')
    assert output == {
        "complete_json_observable": False,
        "duplicate_property_count": None,
        "duplicate_member_count": None,
        "member_count": None,
    }


def test_missing_null_is_not_an_exact_empty_list_match() -> None:
    row = {
        "record_id": "test-record",
        "field_name": "items",
        "field_type": "list",
        "field_spec": {"items": "text", "ordered": True},
        "expected_value": None,
    }
    metrics = _list_metrics(row, {"value": [], "valid": True})
    assert metrics["gold_member_count"] is None
    assert metrics["predicted_member_count"] == 0
    assert metrics["exact_member_matches_unordered"] is None
    assert metrics["member_precision_exact_surface"] is None
    assert metrics["member_recall_exact_surface"] is None
    assert metrics["exact_ordered_list_surface"] is False
    assert metrics["exact_grouping_and_semantics"] is False
    assert metrics["semantic_exact"] is False


def test_valid_empty_list_matches_only_an_empty_list_gold() -> None:
    row = {
        "record_id": "test-record",
        "field_name": "items",
        "field_type": "list",
        "field_spec": {"items": "text", "ordered": True},
        "expected_value": [],
    }
    metrics = _list_metrics(row, {"value": [], "valid": True})
    assert metrics["exact_member_matches_unordered"] == 0
    assert metrics["member_precision_exact_surface"] == 1.0
    assert metrics["member_recall_exact_surface"] == 1.0
    assert metrics["exact_ordered_list_surface"] is True
    assert metrics["exact_grouping_and_semantics"] is True
    assert metrics["semantic_exact"] is True


def test_invalid_empty_list_never_counts_exact() -> None:
    row = {
        "record_id": "test-record",
        "field_name": "items",
        "field_type": "list",
        "field_spec": {"items": "text", "ordered": True},
        "expected_value": [],
    }
    metrics = _list_metrics(row, {"value": [], "valid": False})
    assert metrics["exact_ordered_list_surface"] is False
    assert metrics["exact_grouping_and_semantics"] is False
    assert metrics["semantic_exact"] is False


def test_installed_hook_changes_only_stalled_whitespace_and_restores_methods() -> None:
    class FakeBackend:
        def __init__(self) -> None:
            self.step = 0

        def project_logits(self, hidden: object) -> torch.Tensor:
            assert hidden is None
            return torch.tensor([[10.0, 9.0, 8.0, 7.0, 6.0]])

        def forward(self, input_ids: torch.Tensor) -> None:
            self.step += 1

        def reorder_cache(self, cache: object, indices: torch.Tensor) -> object:
            return cache

    class FakeConstraintEngine:
        def apply_token_bitmask(
            self,
            scores: torch.Tensor,
            bitmask: object,
            rows: list[int],
        ) -> None:
            # Candidate 2 is grammar-invalid; mask it before the intervention.
            for row in rows:
                scores[row, 2] = float("-inf")

    class FakeExtractor:
        def __init__(self) -> None:
            self.backend = FakeBackend()
            self.tokenizer = _Tokenizer()
            self.eos_ids = [99]
            self.constraint_engine = FakeConstraintEngine()

        def generate(self, lanes: list[object], work: object, **kwargs: object) -> dict[str, object]:
            scores = self.backend.project_logits(None)
            self.constraint_engine.apply_token_bitmask(scores, None, [0])
            token = int(scores.argmax(-1)[0].item())
            self.backend.forward(torch.tensor([[token]]))
            scores = self.backend.project_logits(None)
            self.constraint_engine.apply_token_bitmask(scores, None, [0])
            token2 = int(scores.argmax(-1)[0].item())
            return {
                "field": {
                    "ids": [token, token2],
                    "finish": "cap",
                    "raw": self.tokenizer.decode([token, token2], skip_special_tokens=False,
                                                   clean_up_tokenization_spaces=False),
                }
            }

    lane = SimpleNamespace(name="field", cap=2)
    work = object()

    baseline = FakeExtractor()
    restore = install_generation_reliability_hook(baseline, telemetry=True)
    try:
        baseline_row = baseline.generate([lane], work)["field"]
    finally:
        restore()

    treated = FakeExtractor()
    restore = install_generation_reliability_hook(
        treated,
        telemetry=True,
        external_whitespace_stall_limit=1,
    )
    try:
        treated_row = treated.generate([lane], work)["field"]
    finally:
        restore()

    assert baseline_row["ids"] == [0, 0]
    assert treated_row["ids"] == [0, 3]
    assert treated_row["finish"] == "cap"  # Existing cap remains the terminal policy.
    assert treated_row["reliability"]["grammar_allowed_whitespace_candidates_masked"] == 2
    assert "generate" not in baseline.__dict__
    assert "project_logits" not in baseline.backend.__dict__
    assert "apply_token_bitmask" not in baseline.constraint_engine.__dict__


def test_nonwhitespace_long_string_content_is_never_stall_masked() -> None:
    tracker = JsonPrefixTracker()
    tracker.feed(1, '"')
    for token in range(10):
        tracker.feed(token, " ")
    assert tracker.in_string
    assert tracker.string_content_chars == 10
    assert not tracker.would_suppress(" ", threshold=1)
