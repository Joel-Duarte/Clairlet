"""Model-independent, versioned canonical dataset schema for Clairlet."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clairlet.constants import SCHEMA_VERSION


class FieldType(str, Enum):
    TEXT = "text"
    NUMBER = "number"
    DATE = "date"
    TIME = "time"
    DATETIME = "datetime"
    DURATION = "duration"
    BOOLEAN = "boolean"
    ENUM = "enum"
    OBJECT = "object"
    LIST = "list"
    COMPUTE = "compute"
    ESTIMATE = "estimate"
    FORECAST = "forecast"


class ValueStatus(str, Enum):
    """Explicit semantic distinction between missing, explicit null, empty, and present values."""

    PRESENT = "present"
    MISSING = "missing"
    EXPLICIT_NULL = "explicit_null"
    EMPTY = "empty"
    AMBIGUOUS = "ambiguous"
    FAILED_EXTRACTION = "failed_extraction"
    UNSUPPORTED = "unsupported"


class VerificationTier(str, Enum):
    GOLD = "gold"
    SILVER = "silver"
    BRONZE = "bronze"
    REJECTED = "rejected"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class SplitName(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    CALIBRATION = "calibration"
    TEST = "test"
    UNASSIGNED = "unassigned"


class SourceSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str
    page: int | None = None
    media_index: int | None = None

    @model_validator(mode="after")
    def _check_bounds(self) -> SourceSpan:
        if self.end < self.start:
            raise ValueError(f"Invalid span bounds: end ({self.end}) < start ({self.start})")
        return self


class MediaRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    media_type: str  # "image" | "pdf"
    uri: str | None = None
    content_type: str | None = None
    sha256: str | None = None
    page_count: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class FieldSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: FieldType
    instructions: str = ""
    nullable: bool = True
    integer: bool | None = None
    decimals: int | None = None
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    exclusive_minimum: float | None = None
    exclusive_maximum: float | None = None
    min_length: int | None = None
    max_length: int | None = None
    pattern: str | None = None
    enum: list[Any] | None = None
    items: str | dict[str, Any] | None = None
    max_items: int | None = None
    properties: dict[str, FieldSpec] | None = None
    source_only: bool | None = None
    knowledge: bool | None = None
    null_threshold: float | None = None
    # Estimate / forecast fields
    min: float | str | None = None
    max: float | str | None = None
    scale: str | None = None
    step: float | None = None
    horizon: int | None = None
    interval: str | None = None
    ordered: bool = True
    constraints: dict[str, Any] = Field(default_factory=dict)


FieldSpec.model_rebuild()


class FieldLabel(BaseModel):
    """Ground-truth or verified target for a single requested field."""

    model_config = ConfigDict(extra="forbid")

    value: Any = None
    status: ValueStatus = ValueStatus.PRESENT
    accepted_alternatives: list[Any] = Field(default_factory=list)
    evidence_spans: list[SourceSpan] = Field(default_factory=list)
    normalized_value: Any = None
    unit: str | None = None
    verification_tier: VerificationTier = VerificationTier.BRONZE
    verification_method: str = "unverified"
    solver_name: str | None = None
    notes: str | None = None


class NumericDistribution(BaseModel):
    """Explicit numerical uncertainty or quantile output (never fabricated)."""

    model_config = ConfigDict(extra="forbid")

    quantiles: dict[str, float] | None = None
    mean: float | None = None
    std: float | None = None
    below_range_prob: float | None = None
    above_range_prob: float | None = None


class TeacherFieldPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: Any = None
    status: ValueStatus = ValueStatus.PRESENT
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    p_null: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_spans: list[SourceSpan] = Field(default_factory=list)
    distribution: NumericDistribution | None = None
    normalized_value: Any = None
    raw_field_output: dict[str, Any] | None = None


class TeacherRun(BaseModel):
    """Append-only record of a single teacher model execution for one record."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    teacher_name: str
    teacher_model_id: str
    teacher_revision: str
    backend: str
    quantization: str | None = None
    runtime_version: str = "clairlet-0.1.0"
    request_hash: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    latency_ms: float | None = None
    peak_vram_mb: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    billed_neurons: float | None = None
    estimated_cost_usd: float = 0.0
    predictions: dict[str, TeacherFieldPrediction] = Field(default_factory=dict)
    raw_response: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class ValidationOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    is_valid: bool
    structural_valid: bool = True
    semantic_valid: bool = True
    field_correctness: dict[str, bool] = Field(default_factory=dict)
    field_tiers: dict[str, VerificationTier] = Field(default_factory=dict)
    field_errors: dict[str, list[str]] = Field(default_factory=dict)
    semantic_warnings: dict[str, list[str]] = Field(default_factory=dict)
    error_categories: dict[str, str] = Field(default_factory=dict)
    validator_version: str = "2.0.0"
    validated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TeacherAgreementSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    compared_teachers: list[str] = Field(default_factory=list)
    per_field_agreement: dict[str, bool] = Field(default_factory=dict)
    overall_agreement_rate: float | None = None
    disagreement_fields: list[str] = Field(default_factory=list)


class CanonicalRecord(BaseModel):
    """Model-independent canonical record for Clairlet-Dataset."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    record_id: str
    document_id: str

    # Source provenance
    source_dataset: str
    source_record_id: str
    source_revision: str
    source_split: str | None = None
    source_license: str
    commercial_allowed: bool = True
    redistribution_allowed: bool = True
    provenance: dict[str, Any] = Field(default_factory=dict)

    # Document & context
    document_text: str
    media: list[MediaRef] = Field(default_factory=list)
    reference_date: str | None = None
    language: str = "en"
    document_category: str = "general"
    schema_family: str = "general"
    generator_family: str | None = None
    difficulty: Difficulty = Difficulty.MEDIUM

    # Task schema & targets
    fields: dict[str, FieldSpec]
    original_labels: dict[str, FieldLabel] = Field(default_factory=dict)
    verified_labels: dict[str, FieldLabel] = Field(default_factory=dict)

    # Append-only teacher annotations
    teacher_runs: list[TeacherRun] = Field(default_factory=list)
    teacher_agreement: TeacherAgreementSummary | None = None

    # Verification & dataset split
    validation: ValidationOutcome | None = None
    verification_method: str = "pending"
    verification_tier: VerificationTier = VerificationTier.BRONZE
    split: SplitName = SplitName.UNASSIGNED
    split_group_id: str | None = None

    # Reproducibility metadata
    generation_seed: int | None = None
    generation_config: dict[str, Any] = Field(default_factory=dict)
    quarantined: bool = False
    quarantine_reason: str | None = None

    def append_teacher_run(self, run: TeacherRun) -> bool:
        """Append a TeacherRun without overwriting prior runs. Returns False if run_id already exists."""
        existing_ids = {r.run_id for r in self.teacher_runs}
        if run.run_id in existing_ids:
            return False
        self.teacher_runs.append(run)
        return True

    def effective_labels(self) -> dict[str, FieldLabel]:
        """Return verified_labels where present, falling back to original_labels."""
        merged = dict(self.original_labels)
        merged.update(self.verified_labels)
        return merged

    def teacher_run_by_name(self, teacher_name: str) -> TeacherRun | None:
        for run in reversed(self.teacher_runs):
            if run.teacher_name == teacher_name and run.error is None:
                return run
        return None
