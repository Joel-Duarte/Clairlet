"""Base teacher interface, deterministic request hashing, and strict zero-spend guards."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel

from clairlet.config import SpendPolicyConfig
from clairlet.schemas.canonical import CanonicalRecord, TeacherRun


class SpendLimitError(RuntimeError):
    """Raised when a teacher call would violate configured spending limits."""


class TeacherSpec(BaseModel):
    name: str
    model_id: str
    revision: str
    backend: str
    quantization: str | None = None
    is_paid_api: bool = False


class SpendGuard:
    """Tracks and enforces strict daily and total USD spending limits."""

    def __init__(self, policy: SpendPolicyConfig) -> None:
        self.policy = policy
        self.daily_spend_usd: float = 0.0
        self.total_spend_usd: float = 0.0

    def check_allowed(self, estimated_cost_usd: float, *, is_paid_api: bool, dry_run: bool) -> None:
        if dry_run or not is_paid_api:
            return
        if not self.policy.allow_paid_api:
            raise SpendLimitError(
                "Paid API calls are disabled by default (allow_paid_api=false). Use --dry-run or enable explicitly."
            )
        if self.daily_spend_usd + estimated_cost_usd > self.policy.max_daily_spend_usd:
            raise SpendLimitError(
                f"Daily spend cap exceeded: {self.daily_spend_usd + estimated_cost_usd:.4f} > {self.policy.max_daily_spend_usd:.4f}"
            )
        if self.total_spend_usd + estimated_cost_usd > self.policy.max_total_spend_usd:
            raise SpendLimitError(
                f"Total spend cap exceeded: {self.total_spend_usd + estimated_cost_usd:.4f} > {self.policy.max_total_spend_usd:.4f}"
            )

    def record(self, cost_usd: float) -> None:
        self.daily_spend_usd += cost_usd
        self.total_spend_usd += cost_usd


def compute_request_hash(record: CanonicalRecord, spec: TeacherSpec) -> str:
    """Compute stable SHA-256 hash of (document, fields, reference_date, teacher spec)."""
    payload = {
        "document_text": record.document_text,
        "reference_date": record.reference_date,
        "fields": {k: v.model_dump(mode="json") for k, v in sorted(record.fields.items())},
        "teacher_name": spec.name,
        "teacher_model_id": spec.model_id,
        "teacher_revision": spec.revision,
        "quantization": spec.quantization,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_clairic_payload(record: CanonicalRecord, model_alias: str) -> dict[str, Any]:
    """Build a request matching Cloudflare's upstream System One: Extract PredictRequest format."""
    fields_payload: dict[str, dict[str, Any]] = {}
    for fname, fspec in record.fields.items():
        entry: dict[str, Any] = {"type": fspec.type.value}
        if fspec.instructions:
            entry["instructions"] = fspec.instructions
        if fspec.type.value in {"number", "duration", "compute"}:
            if fspec.integer is not None:
                entry["integer"] = fspec.integer
            if fspec.decimals is not None:
                entry["decimals"] = fspec.decimals
            if fspec.unit:
                entry["unit"] = fspec.unit
        elif fspec.type.value == "enum" and fspec.enum:
            entry["enum"] = fspec.enum
        elif fspec.type.value == "list":
            entry["items"] = fspec.items or "text"
            if fspec.max_items is not None:
                entry["max_items"] = fspec.max_items
        elif fspec.type.value == "object" and fspec.properties:
            entry["properties"] = {
                pk: {"type": pv.type.value, "instructions": pv.instructions}
                for pk, pv in fspec.properties.items()
            }
        fields_payload[fname] = entry

    req: dict[str, Any] = {
        "model": model_alias,
        "state": record.document_text,
        "fields": fields_payload,
    }
    if record.reference_date:
        req["reference_date"] = record.reference_date
    return req


class BaseTeacher(ABC):
    spec: TeacherSpec

    @abstractmethod
    def dry_run_estimate(self, records: list[CanonicalRecord]) -> dict[str, Any]:
        """Inspect readiness, resource/VRAM requirements, or estimated cost without running paid inference."""

    @abstractmethod
    def predict(self, record: CanonicalRecord, *, dry_run: bool = False) -> TeacherRun:
        """Run inference (or dry-run) for a single CanonicalRecord and return a TeacherRun."""
