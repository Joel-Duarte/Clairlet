"""Adaptive hybrid routing policy, typed value normalization, and separate null/correctness calibration."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field

from clairlet.schemas.canonical import FieldSpec, FieldType, ValueStatus
from clairlet.verification.verifiers import (
    normalize_boolean,
    normalize_date,
    normalize_number,
    normalize_time,
)

RouteKind = Literal["head", "gen_batch", "gen_field", "unsupported"]


class AdaptiveRoutingPolicy(BaseModel):
    """Configurable per-field-type routing and optional secondary fallback policy."""

    route_map: dict[str, RouteKind] = Field(
        default_factory=lambda: {
            "text": "gen_batch",
            "number": "gen_batch",
            "duration": "gen_batch",
            "compute": "gen_batch",
            "date": "head",
            "boolean": "gen_batch",
            "enum": "gen_batch",
            "time": "gen_batch",
            "datetime": "gen_batch",
            "list": "gen_batch",
            "object": "gen_batch",
            "estimate": "unsupported",
            "forecast": "unsupported",
        }
    )
    fallback_map: dict[str, RouteKind] = Field(default_factory=dict)
    fallback_conf_threshold: dict[str, float] = Field(default_factory=dict)
    null_veto_types: list[str] = Field(default_factory=list)
    selective_null_prefilter: bool = False
    selective_null_types: list[str] = Field(default_factory=lambda: ["text", "number", "duration", "date"])
    selective_null_accept_threshold: float = 0.85
    selective_boolean_specialist: bool = False
    selective_boolean_accept_threshold: float = 0.85

    def primary_route(self, ftype: str) -> RouteKind:
        if ftype in {"estimate", "forecast"}:
            return "unsupported"
        return self.route_map.get(ftype, "gen_batch")

    def fallback_route(self, ftype: str) -> RouteKind | None:
        return self.fallback_map.get(ftype)


def phase5_static_policy() -> AdaptiveRoutingPolicy:
    """Phase 5 static hybrid policy: all head-compatible types -> head, others -> gen_field."""
    return AdaptiveRoutingPolicy(
        route_map={
            "text": "head",
            "number": "head",
            "duration": "head",
            "date": "head",
            "boolean": "gen_field",
            "enum": "gen_field",
            "time": "gen_field",
            "datetime": "gen_field",
            "compute": "gen_field",
            "list": "gen_field",
            "object": "gen_field",
            "estimate": "unsupported",
            "forecast": "unsupported",
        }
    )


class CorrectnessPlattParams(BaseModel):
    """Logistic calibrator mapping genuine route signals -> P(extracted value is correct)."""

    w_null_comp: float = 1.0  # Weight on (1 - p_null) or logit(1 - p_null)
    w_signal: float = 1.0     # Weight on route slot top1 prob / mean token prob
    bias: float = 0.0
    temperature: float = 1.0


class RouteCalibration(BaseModel):
    """Separated calibration parameters for abstention (p_null) vs value correctness."""

    null_threshold: float = 0.5
    null_temperature: float = 1.0
    confidence_temperature: float = 1.0
    native_null_temperature: float = 1.0
    native_boolean_temperature: float = 1.0
    per_type_null_threshold: dict[str, float] = Field(default_factory=dict)
    per_type_null_temperature: dict[str, float] = Field(default_factory=dict)
    correctness_calibrators: dict[str, CorrectnessPlattParams] = Field(default_factory=dict)

    def threshold_for(self, ftype: str) -> float:
        return float(self.per_type_null_threshold.get(ftype, self.null_threshold))

    def temp_for(self, ftype: str) -> float:
        return max(0.05, float(self.per_type_null_temperature.get(ftype, self.null_temperature)))

    def calibrate_correctness(
        self,
        route_key: str,
        *,
        p_null: float | None,
        slot_signal: float | None,
        predicted_null: bool,
    ) -> float | None:
        """Estimate P(prediction is correct) independently of P(null) alone."""
        params = self.correctness_calibrators.get(route_key)
        if params is None:
            if predicted_null and p_null is not None:
                return round(float(p_null), 4)
            if slot_signal is not None:
                return round(max(0.0, min(1.0, float(slot_signal))), 4)
            if p_null is not None:
                return round(1.0 - float(p_null), 4)
            return None

        null_comp = float(p_null) if (predicted_null and p_null is not None) else (1.0 - float(p_null) if p_null is not None else 0.7)
        sig = float(slot_signal) if slot_signal is not None else null_comp
        z = (params.w_null_comp * null_comp + params.w_signal * sig + params.bias) / max(0.05, params.temperature)
        z = max(-20.0, min(20.0, z))
        return round(1.0 / (1.0 + math.exp(-z)), 4)


def coerce_batch_field_value(raw_val: Any, spec: FieldSpec, reference_date: str | None) -> tuple[Any, ValueStatus]:
    """Deterministically coerce/normalize a parsed JSON field output against FieldSpec."""
    if raw_val is None:
        return None, ValueStatus.EXPLICIT_NULL
    if isinstance(raw_val, str) and raw_val.strip().lower() in {"", "null", "none", "n/a", "unknown", "not stated"}:
        return None, ValueStatus.EXPLICIT_NULL

    if spec.type == FieldType.BOOLEAN:
        b, err = normalize_boolean(raw_val)
        return (b, ValueStatus.PRESENT) if not err else (raw_val, ValueStatus.FAILED_EXTRACTION)
    if spec.type in {FieldType.NUMBER, FieldType.DURATION, FieldType.COMPUTE}:
        dec, err = normalize_number(raw_val, decimals=spec.decimals)
        if not err and dec is not None:
            val: int | float = int(round(float(dec))) if spec.integer else float(dec)
            return val, ValueStatus.PRESENT
        return None, ValueStatus.FAILED_EXTRACTION
    if spec.type == FieldType.DATE:
        d_iso, err = normalize_date(raw_val, reference_date=reference_date)
        return (d_iso, ValueStatus.PRESENT) if not err else (str(raw_val).strip(), ValueStatus.PRESENT)
    if spec.type == FieldType.TIME:
        t_iso, err = normalize_time(str(raw_val))
        return (t_iso, ValueStatus.PRESENT) if not err else (str(raw_val).strip(), ValueStatus.PRESENT)
    if spec.type == FieldType.DATETIME:
        return str(raw_val).strip(), ValueStatus.PRESENT
    if spec.type == FieldType.ENUM:
        s_val = str(raw_val).strip()
        if spec.enum and s_val not in spec.enum:
            match = next((opt for opt in spec.enum if str(opt).lower() == s_val.lower()), None)
            if match is not None:
                return match, ValueStatus.PRESENT
        return s_val, ValueStatus.PRESENT
    if spec.type == FieldType.LIST:
        if isinstance(raw_val, list):
            return raw_val, ValueStatus.PRESENT if raw_val else ValueStatus.EMPTY
        return [raw_val], ValueStatus.PRESENT
    if spec.type == FieldType.OBJECT:
        if isinstance(raw_val, dict):
            return raw_val, ValueStatus.PRESENT
        return None, ValueStatus.FAILED_EXTRACTION
    return str(raw_val).strip(), ValueStatus.PRESENT
