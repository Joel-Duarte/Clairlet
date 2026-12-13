"""Frozen Phase 19 canonical slot-level data interface.

All Phase 19 dataset factory components (Sub-agent A external acquisition,
Sub-agent B Forge v2 synthetic generation, Sub-agent C QA/admission, and
Agent 1 unified registry/sampler/ASAT) read and write this exact schema.

Backward compatibility:
Every admitted training-compatible row serialized via `to_slot_dict()` contains
every key expected by Phase 17/18 trainers (`record_id`, `document_id`,
`source_record_id`, `source_dataset`, `source_revision`, `source_license`,
`schema_family`, `family_key`, `language`, `field_name`, `field_type`,
`expected_status`, `expected_value`, `evidence_spans`, `prompt`,
`completion_no_eos`, `completion`, `supervised_tokens`, `prompt_tokens`,
`admission_tier`) plus rich Phase 19 provenance, skill, observability, and
generator/renderer metadata.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

PHASE19_SCHEMA_VERSION: str = "phase19-slot-v1"

SUPPORTED_FIELD_TYPES: tuple[str, ...] = (
    "text",
    "number",
    "date",
    "time",
    "duration",
    "boolean",
    "enum",
    "list",
    "object",
)

OBSERVABILITY_STATES: tuple[str, ...] = (
    "present",
    "missing",
    "ambiguous",
    "explicit_null",
    "explicit_empty",
    "false",
    "zero",
)

TRAINING_COMPATIBLE_OBSERVABILITY: frozenset[str] = frozenset(
    {"present", "missing", "false", "zero"}
)

ADMISSION_TIERS: tuple[str, ...] = (
    "solver_verified_synthetic",
    "qualified_upstream_human",
    "source_verified_generated",
    "independently_ai_reviewed",
    "independently_human_adjudicated",
    "quarantined",
)

ANNOTATION_PROVENANCES: tuple[str, ...] = (
    "solver_verified_synthetic",
    "upstream_human_annotation",
    "source_verified_generated",
    "independently_ai_reviewed",
    "independently_human_adjudicated",
    "unverified",
)

RESERVOIR_CATEGORIES: tuple[str, ...] = (
    "A_historical_admitted",
    "B_forge_v2_synthetic",
    "C_natural_upstream_human",
    "D_natural_verified_generated",
    "E_mining_and_counterfactual",
)

PARTITION_ROLES: tuple[str, ...] = (
    "train",
    "mining_probe",
    "mining_reserve",
    "adaptive_dev",
    "calibration",
    "confirmation",
    "unseen_family_eval",
    "authored_robustness",
    "quarantined",
    "rejected",
    "unsupported_state",
)

SEMANTIC_SKILLS: tuple[str, ...] = (
    "competing_dates",
    "first_last_occurrence",
    "earlier_later_event",
    "original_revised_value",
    "superseded_value",
    "multi_entity_attribution",
    "boolean_negation",
    "exception_conditional",
    "authorization_denial",
    "distractor_missingness",
    "unit_quantity_conversion",
    "competing_numbers",
    "ordered_unordered_list",
    "repeated_entities",
    "nested_object_association",
    "line_item_association",
    "relative_date_interval",
    "locale_formatting",
    "counterfactual_change",
    "extractive_qa",
    "boolean_entailment",
    "receipt_line_item",
    "numeric_comparison",
    "numeric_computation",
    "multi_span_list",
    "temporal_relation",
    "schema_guided_extraction",
    "legal_entailment",
    "multilingual_extraction",
    "general_extraction",
)

DIFFICULTY_LEVELS: tuple[str, ...] = ("easy", "medium", "hard")

VERIFICATION_TIERS: tuple[str, ...] = ("gold", "silver", "bronze", "rejected")

EXPECTED_STATUSES: tuple[str, ...] = (
    "present",
    "missing",
    "explicit_null",
    "empty",
    "ambiguous",
    "unsupported",
)


def infer_observability_state(
    *,
    field_type: str,
    expected_status: str,
    expected_value: Any,
) -> str:
    """Map `(field_type, expected_status, expected_value)` to explicit observability state."""
    if expected_status == "missing":
        return "missing"
    if expected_status == "ambiguous":
        return "ambiguous"
    if expected_status == "explicit_null":
        return "explicit_null"
    if expected_status == "empty":
        return "explicit_empty"
    if expected_status == "present":
        if field_type == "boolean" and expected_value is False:
            return "false"
        if field_type == "number" and isinstance(expected_value, (int, float)) and not isinstance(
            expected_value, bool
        ) and float(expected_value) == 0.0:
            return "zero"
        if field_type == "duration" and (
            expected_value == "PT0S"
            or (
                isinstance(expected_value, (int, float))
                and not isinstance(expected_value, bool)
                and float(expected_value) == 0.0
            )
        ):
            return "zero"
        return "present"
    return "ambiguous"


class EvidenceSpanRecord(BaseModel):
    """Exact character span in `document_text` supporting the field target."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str
    page: int | None = None
    media_index: int | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> EvidenceSpanRecord:
        if self.end < self.start:
            raise ValueError(f"Invalid evidence span: end ({self.end}) < start ({self.start})")
        return self


class Phase19SlotRecord(BaseModel):
    """Canonical slot-level extraction record for Phase 19 Data Factory & ASAT."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = PHASE19_SCHEMA_VERSION
    record_id: str
    document_id: str
    source_record_id: str
    source_dataset: str
    source_revision: str
    source_split: str | None = None
    source_license: str
    commercial_allowed: bool = True
    redistribution_allowed: bool = True

    # Document & schema task
    document_text: str
    reference_date: str | None = None
    field_name: str
    field_type: str
    field_instructions: str = ""
    field_spec: dict[str, Any] = Field(default_factory=dict)

    # Target & observability
    expected_status: str = "present"
    expected_value: Any = None
    observability_state: str | None = None
    accepted_alternatives: list[Any] = Field(default_factory=list)
    evidence_spans: list[EvidenceSpanRecord] = Field(default_factory=list)

    # Diversity, language, genre, skill, family, counterfactual metadata
    language: str = "en"
    document_genre: str = "general"
    semantic_skill: str = "general_extraction"
    semantic_skills: list[str] = Field(default_factory=list)
    schema_family: str = "general"
    source_family: str = ""
    family_key: str = ""
    generator_family: str | None = None
    renderer_family: str | None = None
    generator_version: str | None = None
    renderer_version: str | None = None
    solver_version: str | None = None
    generation_seed: int | None = None
    counterfactual_group: str | None = None
    counterfactual_role: str = "none"
    counterfactual_expected_delta: str = "none"
    difficulty: str = "medium"

    # Verification, provenance, admission, and partition metadata
    annotation_provenance: str = "unverified"
    admission_tier: str = "quarantined"
    verification_method: str = "pending"
    verification_tier: str = "bronze"
    training_compatible: bool = True
    partition_role: str = "train"
    reservoir_category: str = "B_forge_v2_synthetic"
    pool_origin: str = ""
    quarantine_reason: str | None = None
    rejection_reason: str | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)

    # Rendered Flash slot fields (populated when materialized for training/validation)
    prompt: str | None = None
    completion_no_eos: str | None = None
    completion: str | None = None
    supervised_tokens: int | None = None
    prompt_tokens: int | None = None
    grammar_verified: bool | None = None
    bpe_verified: bool | None = None

    @model_validator(mode="after")
    def _normalize_and_validate(self) -> Phase19SlotRecord:
        if self.field_type not in SUPPORTED_FIELD_TYPES:
            raise ValueError(f"Unsupported field_type: {self.field_type!r}")
        if self.expected_status not in EXPECTED_STATUSES:
            raise ValueError(f"Unsupported expected_status: {self.expected_status!r}")
        if self.admission_tier not in ADMISSION_TIERS:
            raise ValueError(f"Unsupported admission_tier: {self.admission_tier!r}")
        if self.annotation_provenance not in ANNOTATION_PROVENANCES:
            raise ValueError(f"Unsupported annotation_provenance: {self.annotation_provenance!r}")
        if self.partition_role not in PARTITION_ROLES:
            raise ValueError(f"Unsupported partition_role: {self.partition_role!r}")
        if self.reservoir_category not in RESERVOIR_CATEGORIES:
            raise ValueError(f"Unsupported reservoir_category: {self.reservoir_category!r}")
        if self.difficulty not in DIFFICULTY_LEVELS:
            raise ValueError(f"Unsupported difficulty: {self.difficulty!r}")
        if self.verification_tier not in VERIFICATION_TIERS:
            raise ValueError(f"Unsupported verification_tier: {self.verification_tier!r}")

        if self.observability_state is None:
            self.observability_state = infer_observability_state(
                field_type=self.field_type,
                expected_status=self.expected_status,
                expected_value=self.expected_value,
            )
        if self.observability_state not in OBSERVABILITY_STATES:
            raise ValueError(f"Unsupported observability_state: {self.observability_state!r}")

        if self.observability_state not in TRAINING_COMPATIBLE_OBSERVABILITY:
            self.training_compatible = False

        if not self.source_family:
            self.source_family = self.family_key or f"{self.source_dataset}/{self.schema_family}"
        if not self.family_key:
            self.family_key = self.source_family

        if not self.semantic_skills:
            self.semantic_skills = [self.semantic_skill]
        elif self.semantic_skill not in self.semantic_skills:
            self.semantic_skills = [self.semantic_skill, *self.semantic_skills]

        if not self.field_spec:
            self.field_spec = {
                "name": self.field_name,
                "type": self.field_type,
                "instructions": self.field_instructions,
                "nullable": True,
            }
        else:
            if "name" not in self.field_spec:
                self.field_spec["name"] = self.field_name
            if "type" not in self.field_spec:
                self.field_spec["type"] = self.field_type
            if not self.field_instructions and self.field_spec.get("instructions"):
                self.field_instructions = str(self.field_spec["instructions"])

        return self

    def to_slot_dict(self) -> dict[str, Any]:
        """Serialize to canonical JSON-compatible dict preserving Flash trainer compatibility."""
        return self.model_dump(mode="json")
