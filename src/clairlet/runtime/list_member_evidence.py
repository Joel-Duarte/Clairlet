"""Conservative occurrence alignment for contiguous text-list values.

Surface alignment proposes citations after a query-conditioned extractor has
selected the values. It does not establish semantic field association by itself;
evaluation validates each value/citation pair against member-level source
annotations through :mod:`clairlet.runtime.member_evidence`.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Any

from clairlet.runtime.member_evidence import (
    MemberContract,
    MemberOccurrence,
    SourceCitation,
    SpanSupport,
    member_contract_from_dict,
    member_contract_to_dict,
    score_member_evidence,
)
from clairlet.schemas.canonical import CanonicalRecord, FieldLabel, FieldSpec, ValueStatus


def _literal_occurrences(document: str, value: str) -> list[tuple[int, int]]:
    """Find exact, case-sensitive source surfaces while tolerating source whitespace."""
    parts = value.split()
    if not parts:
        return []
    pattern = re.compile(r"\s+".join(re.escape(part) for part in parts))
    return [
        (match.start(), match.end())
        for match in pattern.finditer(document)
        if document[match.start() : match.end()] == value
    ]


def _citation(record_id: str, document: str, start: int, end: int) -> SourceCitation:
    return SourceCitation(
        row_id=record_id,
        occurrence_id=f"{record_id}:{start}:{end}",
        start=start,
        end=end,
        text=document[start:end],
    )


def build_predicted_member_contract(
    record_id: str,
    document: str,
    values: object,
    *,
    ordered: bool,
) -> tuple[MemberContract | None, str]:
    """Align only unambiguous exact string occurrences to emitted list members.

    Ordered values require one unique non-overlapping source-order alignment.
    Unordered duplicate values require exactly as many source occurrences as
    emitted members. Ambiguous, structured, normalized, or non-literal cases
    remain unsupported by this v0 path.
    """
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        if values == []:
            return MemberContract(record_id, (), ordered), "empty_list"
        return None, "unsupported_member_shape"

    candidates = [_literal_occurrences(document, value) for value in values]
    if any(not offsets for offsets in candidates):
        return None, "candidate_unreachable"
    if any(len(offsets) > 256 for offsets in candidates):
        return None, "ambiguous_occurrence"

    chosen: list[tuple[int, int]] | None = None
    if ordered:
        solutions: list[list[tuple[int, int]]] = []

        def search(index: int, cursor: int, path: list[tuple[int, int]]) -> None:
            if len(solutions) > 1:
                return
            if index == len(candidates):
                solutions.append(path.copy())
                return
            for start, end in candidates[index]:
                if start >= cursor:
                    path.append((start, end))
                    search(index + 1, end, path)
                    path.pop()

        search(0, 0, [])
        if len(solutions) != 1:
            return None, "ambiguous_occurrence" if solutions else "no_ordered_alignment"
        chosen = solutions[0]
    else:
        by_value: dict[str, list[int]] = defaultdict(list)
        for index, value in enumerate(values):
            by_value[value].append(index)
        chosen = [(-1, -1)] * len(values)
        for value, member_indices in by_value.items():
            occurrences = sorted(set(_literal_occurrences(document, value)))
            if len(occurrences) != len(member_indices):
                return None, "ambiguous_occurrence"
            for index, offsets in zip(member_indices, occurrences, strict=True):
                chosen[index] = offsets

    members = tuple(
        MemberOccurrence(
            occurrence_id=f"{record_id}:member:{index}",
            normalized_value=value,
            support=SpanSupport(_citation(record_id, document, start, end)),
        )
        for index, (value, (start, end)) in enumerate(zip(values, chosen, strict=True))
    )
    return MemberContract(record_id, members, ordered), "surface_aligned_unverified"


def build_gold_member_contract(
    record_id: str,
    document: str,
    label: FieldLabel,
    *,
    ordered: bool,
) -> MemberContract | None:
    """Build gold contracts only when flat spans map one-to-one to raw members."""
    if label.status not in {ValueStatus.PRESENT, ValueStatus.EMPTY}:
        return None
    if not isinstance(label.value, list):
        return None
    if label.value == []:
        return MemberContract(record_id, (), ordered) if not label.evidence_spans else None
    if any(not isinstance(value, str) or not value for value in label.value):
        return None

    evidence: list[tuple[int, int, str]] = []
    for span in label.evidence_spans:
        if not (0 <= span.start < span.end <= len(document)):
            return None
        surface = document[span.start : span.end]
        if surface != span.text:
            return None
        evidence.append((span.start, span.end, surface))
    if len(set((start, end) for start, end, _ in evidence)) != len(evidence):
        return None
    if Counter(label.value) != Counter(surface for _, _, surface in evidence):
        return None
    if ordered and label.value != [surface for _, _, surface in sorted(evidence)]:
        return None

    support_by_value: dict[str, list[SpanSupport]] = defaultdict(list)
    for start, end, _ in evidence:
        support = SpanSupport(_citation(record_id, document, start, end))
        support_by_value[document[start:end]].append(support)
    members = tuple(
        MemberOccurrence(
            occurrence_id=f"{record_id}:gold-member:{index}",
            normalized_value=value,
            support=support_by_value[value][0],
            accepted_supports=tuple(support_by_value[value][1:]),
        )
        for index, value in enumerate(label.value)
    )
    return MemberContract(record_id, members, ordered)


def attach_member_evidence(
    record: CanonicalRecord,
    spec: FieldSpec,
    prediction: dict[str, Any],
) -> None:
    """Attach source-occurrence proposals and flattened compatibility spans in place."""
    if spec.type.value != "list":
        return
    if prediction.get("state") != "present":
        prediction["member_evidence_status"] = "not_present"
        prediction["member_evidence_contract"] = None
        return
    contract, status = build_predicted_member_contract(
        record.record_id,
        record.document_text,
        prediction.get("value"),
        ordered=spec.ordered,
    )
    prediction["member_evidence_status"] = status
    prediction["member_evidence_contract"] = (
        member_contract_to_dict(contract) if contract is not None else None
    )
    if contract is not None:
        prediction["spans"] = [
            (member.support.citation.start, member.support.citation.end)
            for member in contract.members
            if isinstance(member.support, SpanSupport)
        ]


def score_list_member_evidence(
    record: CanonicalRecord,
    spec: FieldSpec,
    label: FieldLabel,
    prediction: dict[str, Any],
) -> dict[str, Any] | None:
    """Score member citations against unambiguous annotation-level bindings."""
    gold = build_gold_member_contract(
        record.record_id,
        record.document_text,
        label,
        ordered=spec.ordered,
    )
    raw_predicted = prediction.get("member_evidence_contract")
    if gold is None or raw_predicted is None:
        return None
    predicted = member_contract_from_dict(raw_predicted)
    gold_offsets = {(span.start, span.end) for span in label.evidence_spans}
    predicted_offsets = {
        tuple(offsets) for offsets in prediction.get("spans", [])
    }
    score = score_member_evidence(
        gold,
        predicted,
        {record.record_id: record.document_text},
        gold_offsets=gold_offsets,
        predicted_offsets=predicted_offsets,
    )
    return asdict(score)
