"""Structured fictional world-state models for Clairlet Forge v2.

Every synthetic document, extraction target, evidence span, and counterfactual
perturbation is derived deterministically from an explicit `WorldState` instance.
Zero real PII is ever created or referenced.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PersonEntity:
    """Strictly fictional person entity."""

    entity_id: str
    full_name: str
    role: str
    role_label: str
    department: str
    employee_code: str
    fake_email: str


@dataclass
class OrgEntity:
    """Strictly fictional organization entity."""

    entity_id: str
    name: str
    reg_code: str
    site: str
    currency: str
    role: str = "counterparty"


@dataclass
class ProductItem:
    """Line item or inventory unit belonging to an order/invoice/manifest."""

    sku: str
    name: str
    category: str
    quantity: int
    unit: str
    unit_price: float
    discount_pct: float = 0.0
    tax_rate: float = 0.0
    notes: str = ""

    @property
    def gross_subtotal(self) -> float:
        return round(self.quantity * self.unit_price, 2)

    @property
    def net_subtotal(self) -> float:
        return round(self.gross_subtotal * (1.0 - self.discount_pct / 100.0), 2)


@dataclass
class TimelineEvent:
    """Timestamped event in a world timeline (supports supersession & intervals)."""

    event_id: str
    kind: str
    label: str
    event_date: dt.date | None
    event_time: str | None = None
    tz_offset: str | None = None
    actor_id: str | None = None
    org_id: str | None = None
    status: str = "active"
    supersedes_event_id: str | None = None
    duration_iso: str | None = None
    notes: str = ""


@dataclass
class RevisionRecord:
    """Explicit original-vs-revised or superseded record entry."""

    revision_id: str
    field_tag: str
    original_value: Any
    revised_value: Any
    amendment_ref: str
    effective_date: dt.date
    reason: str = ""


@dataclass
class DecisionClause:
    """Authorization, denial, negation, or conditional exception clause."""

    clause_id: str
    subject: str
    base_approved: bool
    has_exception: bool = False
    exception_triggered: bool = False
    condition_metric: str = ""
    threshold_value: float | None = None
    observed_value: float | None = None
    authority_id: str | None = None

    @property
    def effective_decision(self) -> bool:
        if self.has_exception and self.exception_triggered:
            return not self.base_approved
        return self.base_approved


@dataclass
class NumericMeasurement:
    """Numeric quantity with optional unit conversion and distractor flag."""

    metric_id: str
    label: str
    raw_value: float | int
    raw_unit: str
    target_value: float | int
    target_unit: str
    decimals: int | None = None
    is_distractor: bool = False
    is_zero: bool = False


@dataclass
class BookingRecord:
    """Synthetic travel or facility booking record."""

    booking_ref: str
    traveler_id: str
    origin: str
    destination: str
    depart_date: dt.date
    depart_time: str
    arrive_time: str
    tz_offset: str | None
    duration_iso: str
    fare: float
    currency: str
    baggage_count: int
    status: str  # "confirmed" | "cancelled" | "rescheduled"
    seat_or_room: str


@dataclass
class FactAtom:
    """Compositional semantic fact rendered orthogonally by any document genre renderer.

    `evidence_anchor` MUST appear verbatim inside `value_surface` AND inside every
    entry of `prose_variants` so that exact character spans can always be verified
    after rendering regardless of which renderer or syntactic variant is chosen.
    """

    fact_id: str
    section: str
    key_label: str
    value_surface: str
    prose_variants: list[str]
    evidence_anchor: str
    role: str = "primary"
    entity_ref: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SlotTargetSpec:
    """Deterministic target slot specification derived strictly from `WorldState`."""

    field_name: str
    field_type: str
    field_spec: dict[str, Any]
    field_instructions: str
    semantic_skill: str
    semantic_skills: list[str]
    difficulty: str
    observability_state: str
    expected_status: str
    expected_value: Any
    evidence_fact_ids: list[str]
    evidence_anchors: list[str]
    required_surface_markers: list[str] = field(default_factory=list)
    forbidden_surface_markers: list[str] = field(default_factory=list)
    counterfactual_key: str = ""
    accepted_alternatives: list[Any] = field(default_factory=list)


@dataclass
class WorldState:
    """Complete structured fictional world state for one generated scenario instance."""

    world_id: str
    seed: int
    language: str
    scenario_family: str
    reference_date: dt.date
    doc_code: str
    currency: str
    primary_org: OrgEntity
    counterparty_org: OrgEntity
    secondary_orgs: list[OrgEntity] = field(default_factory=list)
    people: list[PersonEntity] = field(default_factory=list)
    events: list[TimelineEvent] = field(default_factory=list)
    revisions: list[RevisionRecord] = field(default_factory=list)
    decisions: list[DecisionClause] = field(default_factory=list)
    items: list[ProductItem] = field(default_factory=list)
    measurements: list[NumericMeasurement] = field(default_factory=list)
    bookings: list[BookingRecord] = field(default_factory=list)
    ordered_tags: list[str] = field(default_factory=list)
    enum_states: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def deep_clone(self) -> WorldState:
        """Return an independent deep copy suitable for minimal counterfactual perturbation."""
        return copy.deepcopy(self)

    def to_fingerprint(self) -> str:
        """Stable SHA-256 fingerprint of this structured world state."""
        raw = json.dumps(asdict(self), default=str, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class ScenarioBundle:
    """Compiled world state + renderable `FactAtom`s + deterministic `SlotTargetSpec`s."""

    world: WorldState
    scenario_family: str
    doc_code: str
    title_hint: str
    facts: list[FactAtom]
    targets: list[SlotTargetSpec]
    reference_date: str | None
    extra_table_rows: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
