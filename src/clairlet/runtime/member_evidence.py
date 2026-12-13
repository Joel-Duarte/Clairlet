"""Occurrence-aware evidence contracts for structured extraction outputs.

Values and source occurrences are deliberately separate: equal normalized values
may be supported by different citations and remain distinct list members.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from math import isfinite
from typing import Any, TypeAlias


@dataclass(frozen=True, slots=True)
class SourceCitation:
    row_id: str
    occurrence_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class SpanSupport:
    citation: SourceCitation


@dataclass(frozen=True, slots=True)
class LabeledBundleSupport:
    label: str
    segments: tuple[SourceCitation, ...]
    joiner: str
    ordered: bool = True


@dataclass(frozen=True, slots=True)
class NormalizationSupport:
    """Versioned deterministic normalization over cited source surfaces."""

    rule: str
    citations: tuple[SourceCitation, ...]
    normalized_value: object
    raw_joiner: str = ""


@dataclass(frozen=True, slots=True)
class DeterministicOperationSupport:
    operator: str
    operands: tuple[SourceCitation, ...]
    operand_values: tuple[object, ...]
    result: object


SupportRecord: TypeAlias = (
    SpanSupport | LabeledBundleSupport | NormalizationSupport | DeterministicOperationSupport
)


@dataclass(frozen=True, slots=True)
class MemberOccurrence:
    """One member occurrence; occurrence_id is never derived from its value."""

    occurrence_id: str
    normalized_value: object
    support: SupportRecord
    accepted_supports: tuple[SupportRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class MemberContract:
    row_id: str
    members: tuple[MemberOccurrence, ...]
    ordered: bool


@dataclass(frozen=True, slots=True)
class EvidenceScore:
    expected_members: int
    emitted_members: int
    matched_members: int
    missing_members: int
    extra_members: int
    extra_citations: int
    reused_citations: int
    wrong_row_citations: int
    invalid_citations: int
    occurrence_precision: float
    occurrence_recall: float
    policy_match: bool
    emitted_support_complete: bool
    support_complete: bool
    legacy_flat_offset_coverage: bool | None


def _json_value(value: object) -> object:
    """Return a JSON-safe value, rejecting implicit or lossy conversions."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not isfinite(value):
            raise ValueError("Member values must contain only finite numbers")
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        if any(type(key) is not str for key in value):
            raise ValueError("Member value objects must have string keys")
        return {key: _json_value(item) for key, item in value.items()}
    raise ValueError(f"Unsupported JSON member value: {type(value).__name__}")


def _citation_to_dict(citation: SourceCitation) -> dict[str, object]:
    return {
        "row_id": citation.row_id,
        "occurrence_id": citation.occurrence_id,
        "start": citation.start,
        "end": citation.end,
        "text": citation.text,
    }


def _support_to_dict(support: SupportRecord) -> dict[str, object]:
    if isinstance(support, SpanSupport):
        return {"type": "span", "citation": _citation_to_dict(support.citation)}
    if isinstance(support, LabeledBundleSupport):
        return {
            "type": "labeled_bundle",
            "label": support.label,
            "segments": [_citation_to_dict(citation) for citation in support.segments],
            "joiner": support.joiner,
            "ordered": support.ordered,
        }
    if isinstance(support, NormalizationSupport):
        return {
            "type": "normalization",
            "rule": support.rule,
            "citations": [_citation_to_dict(citation) for citation in support.citations],
            "normalized_value": _json_value(support.normalized_value),
            "raw_joiner": support.raw_joiner,
        }
    return {
        "type": "deterministic_operation",
        "operator": support.operator,
        "operands": [_citation_to_dict(citation) for citation in support.operands],
        "operand_values": [_json_value(value) for value in support.operand_values],
        "result": _json_value(support.result),
    }


def member_contract_to_dict(contract: MemberContract) -> dict[str, object]:
    """Serialize a member contract to JSON-compatible primitives."""
    return {
        "row_id": contract.row_id,
        "ordered": contract.ordered,
        "members": [
            {
                "occurrence_id": member.occurrence_id,
                "normalized_value": _json_value(member.normalized_value),
                "support": _support_to_dict(member.support),
                "accepted_supports": [_support_to_dict(s) for s in member.accepted_supports],
            }
            for member in contract.members
        ],
    }


def _object(data: object, context: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"{context} must be an object")
    return data


def _require_keys(data: dict[str, Any], keys: set[str], context: str) -> None:
    if set(data) != keys:
        raise ValueError(f"{context} has missing or unknown keys")


def _string(data: dict[str, Any], key: str, context: str) -> str:
    value = data.get(key)
    if type(value) is not str:
        raise ValueError(f"{context}.{key} must be a string")
    return value


def _citation_from_dict(data: object) -> SourceCitation:
    citation = _object(data, "citation")
    _require_keys(citation, {"row_id", "occurrence_id", "start", "end", "text"}, "citation")
    start, end = citation["start"], citation["end"]
    if type(start) is not int or type(end) is not int:
        raise ValueError("citation offsets must be integers")
    return SourceCitation(
        _string(citation, "row_id", "citation"),
        _string(citation, "occurrence_id", "citation"),
        start, end, _string(citation, "text", "citation"),
    )


def _citation_list(data: object, context: str) -> tuple[SourceCitation, ...]:
    if not isinstance(data, list):
        raise ValueError(f"{context} must be an array")
    return tuple(_citation_from_dict(item) for item in data)


def _support_from_dict(data: object) -> SupportRecord:
    support = _object(data, "support")
    kind = _string(support, "type", "support")
    if kind == "span":
        _require_keys(support, {"type", "citation"}, "span support")
        return SpanSupport(_citation_from_dict(support["citation"]))
    if kind == "labeled_bundle":
        _require_keys(support, {"type", "label", "segments", "joiner", "ordered"}, "bundle support")
        if type(support["ordered"]) is not bool:
            raise ValueError("bundle support ordered must be a Boolean")
        return LabeledBundleSupport(
            _string(support, "label", "bundle support"),
            _citation_list(support["segments"], "bundle segments"),
            _string(support, "joiner", "bundle support"),
            support["ordered"],
        )
    if kind == "normalization":
        _require_keys(support, {"type", "rule", "citations", "normalized_value", "raw_joiner"}, "normalization support")
        return NormalizationSupport(
            _string(support, "rule", "normalization support"),
            _citation_list(support["citations"], "normalization citations"),
            _json_value(support["normalized_value"]),
            _string(support, "raw_joiner", "normalization support"),
        )
    if kind == "deterministic_operation":
        _require_keys(support, {"type", "operator", "operands", "operand_values", "result"}, "operation support")
        if not isinstance(support["operand_values"], list):
            raise ValueError("operation operand_values must be an array")
        return DeterministicOperationSupport(
            _string(support, "operator", "operation support"),
            _citation_list(support["operands"], "operation operands"),
            tuple(_json_value(value) for value in support["operand_values"]),
            _json_value(support["result"]),
        )
    raise ValueError(f"Unknown support type: {kind}")


def member_contract_from_dict(data: object) -> MemberContract:
    """Deserialize a JSON-compatible member contract, rejecting unknown shapes."""
    contract = _object(data, "member contract")
    _require_keys(contract, {"row_id", "ordered", "members"}, "member contract")
    if type(contract["ordered"]) is not bool or not isinstance(contract["members"], list):
        raise ValueError("member contract requires a Boolean policy and member array")
    members: list[MemberOccurrence] = []
    for raw_member in contract["members"]:
        item = _object(raw_member, "member")
        _require_keys(item, {"occurrence_id", "normalized_value", "support", "accepted_supports"}, "member")
        accepted = item["accepted_supports"]
        if not isinstance(accepted, list):
            raise ValueError("member accepted_supports must be an array")
        members.append(MemberOccurrence(
            _string(item, "occurrence_id", "member"),
            _json_value(item["normalized_value"]),
            _support_from_dict(item["support"]),
            tuple(_support_from_dict(s) for s in accepted),
        ))
    return MemberContract(
        _string(contract, "row_id", "member contract"),
        tuple(members), contract["ordered"],
    )


def _citations(support: SupportRecord) -> tuple[SourceCitation, ...]:
    if isinstance(support, SpanSupport):
        return (support.citation,)
    if isinstance(support, LabeledBundleSupport):
        return support.segments
    if isinstance(support, NormalizationSupport):
        return support.citations
    return support.operands


def _support_key(support: SupportRecord) -> tuple[object, ...]:
    def citation_key(citation: SourceCitation) -> tuple[object, ...]:
        return (citation.row_id, citation.occurrence_id, citation.start, citation.end, citation.text)

    if isinstance(support, SpanSupport):
        return ("span", citation_key(support.citation))
    if isinstance(support, LabeledBundleSupport):
        segments = tuple(citation_key(c) for c in support.segments)
        if not support.ordered:
            segments = tuple(sorted(segments))
        return ("bundle", support.label, segments, support.joiner, support.ordered)
    if isinstance(support, NormalizationSupport):
        return (
            "normalization", support.rule,
            tuple(citation_key(c) for c in support.citations),
            support.normalized_value, support.raw_joiner,
        )
    return (
        "operation", support.operator,
        tuple(citation_key(c) for c in support.operands),
        support.operand_values, support.result,
    )


def _accepted_supports(member: MemberOccurrence) -> tuple[tuple[object, ...], ...]:
    return tuple(_support_key(s) for s in (member.support, *member.accepted_supports))


def _replay_operation(support: DeterministicOperationSupport) -> object | None:
    values = support.operand_values
    try:
        if support.operator == "sum" and values:
            return sum(values)
        if support.operator == "difference" and len(values) == 2:
            return values[0] - values[1]
        if support.operator == "product" and values:
            result = 1
            for value in values:
                result *= value
            return result
        if support.operator == "quotient" and len(values) == 2 and values[1] != 0:
            return values[0] / values[1]
    except (ArithmeticError, TypeError):
        return None
    return None


def _replay_normalization(support: NormalizationSupport) -> object | None:
    if not support.citations:
        return None
    raw = support.raw_joiner.join(citation.text for citation in support.citations)
    if support.rule == "nfkc_whitespace_casefold_v1":
        return " ".join(unicodedata.normalize("NFKC", raw).split()).casefold()
    return None


def _support_replays(
    support: SupportRecord,
    expected_value: object,
    row_id: str,
    documents: dict[str, str],
) -> tuple[bool, int, int]:
    citations = _citations(support)
    wrong_row = sum(citation.row_id != row_id for citation in citations)
    invalid = 0
    for citation in citations:
        source = documents.get(citation.row_id)
        if (source is None or not citation.occurrence_id or not citation.text.strip()
                or not (0 <= citation.start < citation.end <= len(source))
                or source[citation.start:citation.end] != citation.text):
            invalid += 1

    semantic = True
    if isinstance(support, SpanSupport):
        # Direct spans assert the value verbatim. Values requiring a transform
        # must use an explicit NormalizationSupport record.
        semantic = isinstance(expected_value, (str, int, float)) and not isinstance(expected_value, bool)
        semantic &= support.citation.text == str(expected_value)
    elif isinstance(support, LabeledBundleSupport):
        semantic = bool(support.label.strip() and support.segments)
        if support.ordered and len(support.segments) > 1:
            semantic &= all(a.start <= b.start for a, b in zip(support.segments, support.segments[1:]))
        semantic &= support.joiner.join(c.text for c in support.segments) == expected_value
    elif isinstance(support, NormalizationSupport):
        semantic = (
            support.normalized_value == expected_value
            and _replay_normalization(support) == expected_value
        )
    elif isinstance(support, DeterministicOperationSupport):
        semantic = support.result == expected_value and _replay_operation(support) == support.result
        semantic &= len(support.operands) == len(support.operand_values)
    return invalid == 0 and wrong_row == 0 and semantic, wrong_row, invalid


def legacy_flat_offset_coverage(
    gold_offsets: set[tuple[int, int]], predicted_offsets: set[tuple[int, int]]
) -> bool | None:
    """Historical set-subset metric, retained only for result comparability."""
    if not gold_offsets:
        return None
    return gold_offsets.issubset(predicted_offsets)


def score_member_evidence(
    gold: MemberContract,
    predicted: MemberContract,
    documents: dict[str, str],
    *,
    gold_offsets: set[tuple[int, int]] | None = None,
    predicted_offsets: set[tuple[int, int]] | None = None,
) -> EvidenceScore:
    """Match citations one-to-one, preserving duplicate-valued occurrences.

    Ordered contracts align members by position. Unordered contracts search for
    exact value-and-support pairs, consuming each gold occurrence at most once.
    No value-only or substring-only match can certify evidence.
    """
    valid_pred: set[int] = set()
    wrong_rows = invalid = total_citations = reused_citations = 0
    used_occurrences: set[tuple[str, str]] = set()
    for member_i, member in enumerate(predicted.members):
        citations = _citations(member.support)
        total_citations += len(citations)
        member_occurrences = {(citation.row_id, citation.occurrence_id) for citation in citations}
        reused = len(member_occurrences & used_occurrences)
        reused_citations += reused
        used_occurrences.update(member_occurrences)
        replays, wrong, bad = _support_replays(member.support, member.normalized_value, predicted.row_id, documents)
        wrong_rows += wrong
        invalid += bad
        if replays and reused == 0:
            valid_pred.add(member_i)

    available = list(range(len(gold.members)))
    matched_pred: set[int] = set()
    matched_citation_count = 0
    policy_match = gold.ordered == predicted.ordered
    if policy_match and gold.ordered:
        for i, member in enumerate(predicted.members[:len(gold.members)]):
            candidate = gold.members[i]
            if (member.normalized_value == candidate.normalized_value
                    and _support_key(member.support) in _accepted_supports(candidate)
                    and i in valid_pred):
                matched_pred.add(i)
                matched_citation_count += len(_citations(member.support))
                if i in available:
                    available.remove(i)
    elif policy_match:
        for i, member in enumerate(predicted.members):
            if i in valid_pred:
                for gold_i in available:
                    candidate = gold.members[gold_i]
                    if (member.normalized_value == candidate.normalized_value
                            and _support_key(member.support) in _accepted_supports(candidate)):
                        matched_pred.add(i)
                        matched_citation_count += len(_citations(member.support))
                        available.remove(gold_i)
                        break

    matched = len(matched_pred)
    missing = len(gold.members) - matched
    extras = len(predicted.members) - matched
    extra_citations = max(0, total_citations - matched_citation_count)
    precision = matched / len(predicted.members) if predicted.members else (1.0 if not gold.members else 0.0)
    recall = matched / len(gold.members) if gold.members else (1.0 if not predicted.members else 0.0)
    emitted_complete = len(valid_pred) == len(predicted.members)
    complete = emitted_complete and missing == 0 and extras == 0 and extra_citations == 0
    legacy = None
    if gold_offsets is not None and predicted_offsets is not None:
        legacy = legacy_flat_offset_coverage(gold_offsets, predicted_offsets)
    return EvidenceScore(
        expected_members=len(gold.members), emitted_members=len(predicted.members),
        matched_members=matched, missing_members=missing, extra_members=extras,
        extra_citations=extra_citations, reused_citations=reused_citations,
        wrong_row_citations=wrong_rows,
        invalid_citations=invalid, occurrence_precision=precision,
        occurrence_recall=recall, policy_match=policy_match,
        emitted_support_complete=emitted_complete,
        support_complete=complete,
        legacy_flat_offset_coverage=legacy,
    )
