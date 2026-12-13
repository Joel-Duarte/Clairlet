from datetime import datetime, time, timezone

import pytest

from clairlet.runtime.duration_extractor import extract_duration_candidates
from clairlet.runtime.duration_selection import (
    DurationChoice,
    DurationChoiceKind,
    DurationOperand,
    DurationOperandRole,
    DurationSelection,
    DurationSelectionStatus,
    SourceUnit,
    evaluate_duration_selection,
    rank_duration_choices,
)
from clairlet.schemas.canonical import FieldSpec, FieldType


def _field(*, unit: str = "hours", integer: bool = True) -> FieldSpec:
    return FieldSpec(name="duration", type=FieldType.DURATION, unit=unit, integer=integer)


class _Ranker:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def score(self, choice: DurationChoice, *, query: str, field: FieldSpec) -> float:
        assert query == "How long?"
        assert field.name == "duration"
        return self.scores[choice.choice_id]


def test_direct_quantity_selection_and_formatting_are_separate() -> None:
    raw = "3 days"
    parsed = extract_duration_candidates(raw)[0]
    unit = SourceUnit(unit="days", char_start=2, char_end=6, raw_text="days")
    choice = DurationChoice(
        choice_id="direct-0",
        kind=DurationChoiceKind.DIRECT,
        status=DurationSelectionStatus.PRESENT,
        direct_quantity=parsed,
        source_unit=unit,
    )
    selected = rank_duration_choices(
        [choice], scorer=_Ranker({"direct-0": 0.9}), query="How long?", field=_field(unit="hours")
    )

    diagnostic = evaluate_duration_selection(selected, _field(unit="days"))

    assert selected.choice == choice
    assert diagnostic.output_status is DurationSelectionStatus.PRESENT
    assert diagnostic.value == 3
    assert diagnostic.evidence_spans == ((0, 6),)
    assert diagnostic.arithmetic_replayed


def test_margin_and_threshold_abstain_as_ambiguous() -> None:
    choices = [
        DurationChoice(
            choice_id=f"missing-{i}",
            kind=DurationChoiceKind.STATUS,
            status=DurationSelectionStatus.MISSING,
        )
        for i in range(2)
    ]

    selected = rank_duration_choices(
        choices,
        scorer=_Ranker({"missing-0": 0.7, "missing-1": 0.69}),
        query="How long?",
        field=_field(),
        min_score=0.5,
        min_margin=0.05,
    )

    assert selected.status is DurationSelectionStatus.AMBIGUOUS
    assert selected.choice is None
    assert selected.reason == "insufficient_margin"


def test_interval_roles_and_clock_rollover_are_explicit() -> None:
    start = DurationOperand(
        candidate_id="clock-a",
        role=DurationOperandRole.START,
        value=time(23, 30),
        char_start=8,
        char_end=13,
        raw_text="23:30",
    )
    end = DurationOperand(
        candidate_id="clock-b",
        role=DurationOperandRole.END,
        value=time(1, 30),
        char_start=22,
        char_end=27,
        raw_text="01:30",
    )
    choice = DurationChoice(
        choice_id="interval-1",
        kind=DurationChoiceKind.INTERVAL,
        status=DurationSelectionStatus.PRESENT,
        start=start,
        end=end,
    )
    selected = DurationSelection(status=DurationSelectionStatus.PRESENT, choice=choice)

    no_rollover = evaluate_duration_selection(selected, _field(), interval_convention="elapsed_clocks")
    next_day = evaluate_duration_selection(
        selected, _field(), interval_convention="elapsed_clocks", clock_rollover="next_day"
    )

    assert no_rollover.output_status is DurationSelectionStatus.AMBIGUOUS
    assert not no_rollover.arithmetic_replayed
    assert next_day.output_status is DurationSelectionStatus.PRESENT
    assert next_day.value == 2
    assert next_day.evidence_spans == ((8, 13), (22, 27))


def test_timestamp_interval_requires_timezone_and_supports_calendar_policy() -> None:
    start = DurationOperand(
        candidate_id="date-a",
        role=DurationOperandRole.START,
        value=datetime(2025, 1, 1, tzinfo=timezone.utc),
        char_start=0,
        char_end=10,
        raw_text="2025-01-01",
    )
    end = DurationOperand(
        candidate_id="date-b",
        role=DurationOperandRole.END,
        value=datetime(2025, 1, 3, tzinfo=timezone.utc),
        char_start=14,
        char_end=24,
        raw_text="2025-01-03",
    )
    choice = DurationChoice(
        choice_id="interval-date",
        kind=DurationChoiceKind.INTERVAL,
        status=DurationSelectionStatus.PRESENT,
        start=start,
        end=end,
    )
    selected = DurationSelection(status=DurationSelectionStatus.PRESENT, choice=choice)

    result = evaluate_duration_selection(
        selected, _field(unit="days"), interval_convention="calendar_days_inclusive"
    )

    assert result.output_status is DurationSelectionStatus.PRESENT
    assert result.value == 3


def test_status_options_do_not_create_empty_as_missing_evidence() -> None:
    choice = DurationChoice(
        choice_id="unsupported",
        kind=DurationChoiceKind.STATUS,
        status=DurationSelectionStatus.UNSUPPORTED,
        reason="calendar_to_elapsed_without_anchor",
    )

    result = evaluate_duration_selection(
        DurationSelection(status=choice.status, choice=choice), _field()
    )

    assert result.output_status is DurationSelectionStatus.UNSUPPORTED
    assert result.value is None
    assert result.evidence_spans == ()
    assert result.reason == "calendar_to_elapsed_without_anchor"


def test_operand_and_unit_spans_are_validated() -> None:
    with pytest.raises(ValueError, match="half-open"):
        SourceUnit(unit="days", char_start=0, char_end=3, raw_text="days")
    with pytest.raises(ValueError, match="start or end"):
        DurationOperand(
            candidate_id="bad-clock",
            role=DurationOperandRole.DIRECT_QUANTITY,
            value=time(12, 0),
            char_start=0,
            char_end=5,
            raw_text="12:00",
        )
