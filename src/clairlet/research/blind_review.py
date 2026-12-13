"""Blind dispatch and review import for the natural-document pilot."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from clairlet.research.extraction_v1 import (
    VERSION,
    Annotation,
    Rules,
    score_value,
    validate_annotation,
)


class ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Question(ReviewModel):
    instruction: str = Field(min_length=1)
    rules: Rules


class Packet(ReviewModel):
    packet_id: str
    document: str
    language: str
    contract_version: Literal["1.0.0"] = VERSION
    fields: dict[str, Question]


class Decision(ReviewModel):
    label: Annotation | None = None
    unresolved_reason: str = ""


class Review(ReviewModel):
    packet_id: str
    packet_sha256: str
    reviewer_id: str = Field(min_length=1)
    reviewer_mode: Literal["automated", "model_assisted", "human"]
    blinded: bool
    elapsed_seconds: float = Field(ge=0, allow_inf_nan=False)
    assessed_at: str = Field(min_length=1)
    decisions: dict[str, Decision]


def packet_digest(packet: Packet) -> str:
    payload = json.dumps(packet.model_dump(mode="json"), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def validate_review(packet: Packet, review: Review) -> None:
    if review.packet_id != packet.packet_id or review.packet_sha256 != packet_digest(packet):
        raise ValueError("Review does not refer to the exact dispatched packet")
    if set(review.decisions) != set(packet.fields):
        raise ValueError("Review must explicitly decide or abstain on every requested field")
    for field, decision in review.decisions.items():
        if decision.label is None:
            if not decision.unresolved_reason.strip():
                raise ValueError("An unresolved decision needs a reason")
        elif decision.unresolved_reason:
            raise ValueError("A decision cannot be both labeled and unresolved")
        else:
            validate_annotation(packet.document, packet.fields[field].rules, decision.label)


def adjudicate(packet: Packet, reviews: list[Review]) -> dict:
    """Two blind votes and, when needed, a separate adjudicator. Original returns remain immutable."""
    established = []
    reviewer_ids = set()
    for review in reviews:
        validate_review(packet, review)
        key = review.reviewer_id.strip().casefold()
        if not key or key in reviewer_ids:
            raise ValueError("Reviewers must have distinct, nonempty identities")
        reviewer_ids.add(key)
        if review.blinded and review.reviewer_mode != "automated":
            established.append(review)
    if len(established) > 3:
        raise ValueError("Supply the two reviewers and optional third adjudicator in order")

    outcomes = {}
    detail = Counter()
    for name, question in packet.fields.items():
        if len(established) < 2:
            outcomes[name] = {"state": "unresolved", "reason": "Two independent blind reviews required"}
            continue
        a, b = [review.decisions[name].label for review in established[:2]]
        detail["paired_fields"] += 1
        if a is not None and b is not None:
            agree = score_value(question.rules, a, b)[1]
            same_evidence = a.evidence == b.evidence
            detail["value_agreement"] += agree
            detail["value_and_evidence_agreement"] += agree and same_evidence
            if agree and same_evidence:
                outcomes[name] = {"state": "agreed", "annotation": a.model_dump(mode="json")}
                continue
        if len(established) == 3 and (resolved := established[2].decisions[name].label) is not None:
            outcomes[name] = {"state": "adjudicated", "annotation": resolved.model_dump(mode="json")}
        else:
            outcomes[name] = {"state": "unresolved", "reason": "Disagreement or abstention; third review required"}
    return {
        "packet_id": packet.packet_id, "contract_version": VERSION, "fields": outcomes,
        "review_methods": dict(Counter(r.reviewer_mode for r in reviews)),
        "review_seconds": dict(Counter({r.reviewer_id: r.elapsed_seconds for r in reviews})),
        "agreement": dict(detail),
        "closed": all(row["state"] != "unresolved" for row in outcomes.values()),
    }
