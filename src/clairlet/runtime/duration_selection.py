"""Typed source-operand selection for duration fields.

This module keeps candidate generation and learned ranking separate from duration
arithmetic. A ranker chooses a direct quantity, an ordered start/end pair, or an
explicit status candidate. Deterministic policy then validates and formats the
selected evidence under the field's duration contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
from typing import Protocol

from clairlet.runtime.duration_extractor import (
    DurationCandidate as ParsedDurationCandidate,
)
from clairlet.runtime.duration_extractor import (
    NormalizedDuration,
    format_duration_for_spec,
)
from clairlet.schemas.canonical import FieldSpec


class DurationSelectionStatus(StrEnum):
    PRESENT = "present"
    MISSING = "missing"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"


class DurationOperandRole(StrEnum):
    DIRECT_QUANTITY = "direct_quantity"
    START = "start"
    END = "end"


class DurationChoiceKind(StrEnum):
    DIRECT = "direct"
    INTERVAL = "interval"
    STATUS = "status"


@dataclass(frozen=True)
class SourceUnit:
    """A source-located unit assertion, kept separate from quantity evidence."""

    unit: str
    char_start: int
    char_end: int
    raw_text: str
    anchor_id: str | None = None

    def __post_init__(self) -> None:
        _validate_span(self.char_start, self.char_end, self.raw_text)
        if not self.unit.strip():
            raise ValueError("unit must be non-empty")


@dataclass(frozen=True)
class DurationOperand:
    """One typed source operand with a stable mention identity and explicit role."""

    candidate_id: str
    role: DurationOperandRole
    value: date | datetime | time
    char_start: int
    char_end: int
    raw_text: str
    anchor_id: str | None = None
    unit: SourceUnit | None = None

    def __post_init__(self) -> None:
        _validate_span(self.char_start, self.char_end, self.raw_text)
        if not self.candidate_id:
            raise ValueError("candidate_id must be non-empty")
        if self.role is DurationOperandRole.START and isinstance(self.value, time):
            return
        if self.role is DurationOperandRole.END and isinstance(self.value, time):
            return
        if isinstance(self.value, time):
            raise ValueError("clock operands must have start or end role")


@dataclass(frozen=True)
class DurationChoice:
    """A rankable hypothesis. Direct candidates wrap the established quantity parser."""

    choice_id: str
    kind: DurationChoiceKind
    status: DurationSelectionStatus
    direct_quantity: ParsedDurationCandidate | None = None
    source_unit: SourceUnit | None = None
    start: DurationOperand | None = None
    end: DurationOperand | None = None
    anchor_id: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if not self.choice_id:
            raise ValueError("choice_id must be non-empty")
        if self.kind is DurationChoiceKind.DIRECT:
            if self.status is not DurationSelectionStatus.PRESENT or self.direct_quantity is None:
                raise ValueError("direct choice requires a present parsed quantity")
            if self.start is not None or self.end is not None:
                raise ValueError("direct choice cannot carry interval operands")
        elif self.kind is DurationChoiceKind.INTERVAL:
            if self.status is not DurationSelectionStatus.PRESENT or self.start is None or self.end is None:
                raise ValueError("interval choice requires present start and end operands")
            if self.start.role is not DurationOperandRole.START or self.end.role is not DurationOperandRole.END:
                raise ValueError("interval operands must have start/end roles")
            if self.start.candidate_id == self.end.candidate_id:
                raise ValueError("start and end must identify distinct mentions")
        elif self.kind is DurationChoiceKind.STATUS:
            if self.status is DurationSelectionStatus.PRESENT:
                raise ValueError("status choice must represent missing/ambiguous/unsupported")
            if any((self.direct_quantity, self.start, self.end, self.source_unit)):
                raise ValueError("status choice cannot carry value operands")


class DurationChoiceScorer(Protocol):
    """Learned-score boundary; implementation may use activation or query features."""

    def score(self, choice: DurationChoice, *, query: str, field: FieldSpec) -> float: ...


@dataclass(frozen=True)
class RankedDurationChoice:
    choice: DurationChoice
    score: float


@dataclass(frozen=True)
class DurationSelection:
    status: DurationSelectionStatus
    choice: DurationChoice | None
    score: float | None = None
    runner_up_score: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class DurationOracleDiagnostic:
    """Arithmetic result after operands are supplied; it does not score selection."""

    input_status: DurationSelectionStatus
    output_status: DurationSelectionStatus
    value: str | int | float | None
    evidence_spans: tuple[tuple[int, int], ...]
    arithmetic_replayed: bool
    reason: str | None = None


def rank_duration_choices(
    choices: list[DurationChoice],
    *,
    scorer: DurationChoiceScorer,
    query: str,
    field: FieldSpec,
    min_score: float = float("-inf"),
    min_margin: float = 0.0,
) -> DurationSelection:
    """Rank options and abstain as ambiguous on a low score or insufficient margin."""
    if min_margin < 0:
        raise ValueError("min_margin must be non-negative")
    if not choices:
        return DurationSelection(
            status=DurationSelectionStatus.UNSUPPORTED,
            choice=None,
            reason="no_candidates",
        )
    ranked = sorted(
        (RankedDurationChoice(choice, float(scorer.score(choice, query=query, field=field))) for choice in choices),
        key=lambda item: (-item.score, item.choice.choice_id),
    )
    best = ranked[0]
    runner_up = ranked[1].score if len(ranked) > 1 else float("-inf")
    margin = best.score - runner_up
    if best.score < min_score or margin < min_margin:
        return DurationSelection(
            status=DurationSelectionStatus.AMBIGUOUS,
            choice=None,
            score=best.score,
            runner_up_score=runner_up,
            reason="score_below_threshold" if best.score < min_score else "insufficient_margin",
        )
    return DurationSelection(
        status=best.choice.status,
        choice=best.choice,
        score=best.score,
        runner_up_score=runner_up,
    )


def evaluate_duration_selection(
    selection: DurationSelection,
    field: FieldSpec,
    *,
    interval_convention: str | None = None,
    clock_rollover: str | None = None,
) -> DurationOracleDiagnostic:
    """Apply deterministic conversion/formatting to selected direct or interval inputs."""
    if selection.choice is None:
        return DurationOracleDiagnostic(
            input_status=selection.status,
            output_status=selection.status,
            value=None,
            evidence_spans=(),
            arithmetic_replayed=selection.status in {DurationSelectionStatus.MISSING, DurationSelectionStatus.UNSUPPORTED},
            reason=selection.reason,
        )
    choice = selection.choice
    if choice.kind is DurationChoiceKind.STATUS:
        return DurationOracleDiagnostic(
            input_status=choice.status,
            output_status=choice.status,
            value=None,
            evidence_spans=(),
            arithmetic_replayed=True,
            reason=choice.reason,
        )
    if choice.kind is DurationChoiceKind.DIRECT:
        assert choice.direct_quantity is not None
        cand = choice.direct_quantity
        spans = ((cand.char_start, cand.char_end),)
        if cand.is_approximate_or_range or cand.is_business_days:
            return DurationOracleDiagnostic(
                DurationSelectionStatus.PRESENT,
                DurationSelectionStatus.AMBIGUOUS,
                None,
                spans,
                False,
                "approximate_or_unsupported_quantity",
            )
        status, value = format_duration_for_spec(cand.duration, field)
        return DurationOracleDiagnostic(
            DurationSelectionStatus.PRESENT,
            _to_selection_status(status),
            value,
            spans if status == "present" else (),
            status == "present",
            None if status == "present" else f"format_{status}",
        )
    if choice.kind is DurationChoiceKind.INTERVAL:
        assert choice.start is not None and choice.end is not None
        spans = ((choice.start.char_start, choice.start.char_end), (choice.end.char_start, choice.end.char_end))
        dur, err = _interval_duration(choice.start.value, choice.end.value, interval_convention, clock_rollover)
        if dur is None:
            return DurationOracleDiagnostic(
                DurationSelectionStatus.PRESENT,
                _to_selection_status(err or "ambiguous"),
                None,
                (),
                False,
                err or "invalid_interval_operands",
            )
        status, value = format_duration_for_spec(dur, field)
        return DurationOracleDiagnostic(
            DurationSelectionStatus.PRESENT,
            _to_selection_status(status),
            value,
            spans if status == "present" else (),
            status == "present",
            None if status == "present" else f"format_{status}",
        )
    raise AssertionError(f"Unhandled choice kind: {choice.kind}")


def _interval_duration(
    start: date | datetime | time,
    end: date | datetime | time,
    convention: str | None,
    clock_rollover: str | None,
) -> tuple[NormalizedDuration | None, str | None]:
    if isinstance(start, time) and isinstance(end, time):
        if convention != "elapsed_clocks":
            return None, "unsupported"
        start_minutes = start.hour * 60 + start.minute
        end_minutes = end.hour * 60 + end.minute
        delta = end_minutes - start_minutes
        if delta < 0:
            if clock_rollover != "next_day":
                return None, "ambiguous"
            delta += 24 * 60
        elif clock_rollover not in {None, "next_day"}:
            return None, "unsupported"
        hours, minutes = divmod(delta, 60)
        return NormalizedDuration(hours=Decimal(hours), minutes=Decimal(minutes)), None
    if isinstance(start, (date, datetime)) and isinstance(end, (date, datetime)):
        if convention in {"calendar_days_exclusive", "calendar_days_inclusive"}:
            start_date = start.date() if isinstance(start, datetime) else start
            end_date = end.date() if isinstance(end, datetime) else end
            days = (end_date - start_date).days + (convention == "calendar_days_inclusive")
            if days < 0:
                return None, "ambiguous"
            return NormalizedDuration(days=Decimal(days)), None
        if isinstance(start, datetime) and isinstance(end, datetime):
            if convention != "elapsed_instants":
                return None, "unsupported"
            if start.tzinfo is None or end.tzinfo is None:
                return None, "ambiguous"
            delta = end.astimezone(timezone.utc) - start.astimezone(timezone.utc)
            if delta < timedelta(0):
                return None, "ambiguous"
            seconds = int(delta.total_seconds())
            hours, rem = divmod(seconds, 3600)
            minutes, seconds = divmod(rem, 60)
            return NormalizedDuration(hours=Decimal(hours), minutes=Decimal(minutes), seconds=Decimal(seconds)), None
        return None, "unsupported"
    return None, "ambiguous"


def _to_selection_status(status: str) -> DurationSelectionStatus:
    try:
        return DurationSelectionStatus(status)
    except ValueError:
        return DurationSelectionStatus.UNSUPPORTED


def _validate_span(start: int, end: int, text: str) -> None:
    if start < 0 or end < start or end - start != len(text):
        raise ValueError("span bounds must be half-open and match raw_text length")
