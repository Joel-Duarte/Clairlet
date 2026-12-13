"""Backend-neutral typed query interface for Clairlet extraction.

The public request is a source ``state`` plus named typed ``fields``.  Execution
details (prompt order, model family, and serving backend) stay behind the engine
protocol.  This interface validates the contract and preserves per-field status,
confidence, normalization, and source evidence returned by a compatible engine.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from clairlet.schemas.canonical import CanonicalRecord, FieldSpec, FieldType


class QueryEngine(Protocol):
    """Minimal engine boundary implemented by architecture-specific adapters."""

    supported_field_types: frozenset[str]

    def extract(self, record: CanonicalRecord, **options: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class QueryRequest:
    state: str
    fields: dict[str, FieldSpec | dict[str, Any] | ComputeFieldSpec]
    reference_date: str | None = None


@dataclass(frozen=True)
class ComputeFieldSpec:
    """Explicit deterministic computation over other fields in the same request.

    ``program`` is the versioned allowlisted AST accepted by
    :func:`clairlet.compute.evaluate`; automatic plan generation from natural
    language remains experimental and is deliberately not represented here.
    """

    result_type: str
    program: dict[str, Any]
    instructions: str = ""
    unit: str | None = None


class QueryContractError(ValueError):
    """The request is invalid or asks the selected engine for an unsupported type."""


def _named_field(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    normalized.setdefault("name", name)
    return _named_properties(normalized)


def _named_properties(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(payload)
    if isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {
            key: value if isinstance(value, FieldSpec) else _named_field(key, value)
            for key, value in normalized["properties"].items()
        }
    return normalized


def _validate_item_schema(schema: dict[str, Any], field_name: str, supported: frozenset[str]) -> None:
    allowed_keywords = {
        "type", "properties", "required", "additionalProperties", "items", "enum",
        "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength",
        "maxLength", "pattern", "minItems", "maxItems",
    }
    unknown_keywords = set(schema) - allowed_keywords
    if unknown_keywords:
        raise QueryContractError(
            f"List field {field_name!r} uses unsupported item schema keys: {', '.join(sorted(unknown_keywords))}"
        )
    kind = schema.get("type")
    allowed_json_types = {"string", "number", "integer", "boolean", "object", "array"}
    if isinstance(kind, (list, tuple)):
        alternatives = list(kind)
        non_null = [item for item in alternatives if item != "null"]
        if (
            len(non_null) != 1
            or not all(isinstance(item, str) for item in alternatives)
            or len(set(alternatives)) != len(alternatives)
        ):
            raise QueryContractError(
                f"List field {field_name!r} has an unsupported union item schema type {kind!r}"
            )
        kind = non_null[0]
    if kind not in allowed_json_types:
        raise QueryContractError(
            f"List field {field_name!r} has unsupported item schema type {kind!r}; "
            f"use JSON Schema types {', '.join(sorted(allowed_json_types))}"
        )
    if kind == "object":
        properties = schema.get("properties")
        if not isinstance(properties, dict) or not properties:
            raise QueryContractError(f"List field {field_name!r} object items require properties")
        for key, child in properties.items():
            if not isinstance(child, dict):
                raise QueryContractError(f"List field {field_name!r} property {key!r} must be a schema object")
            _validate_item_schema(child, f"{field_name}[].{key}", supported)
    if kind == "array":
        child = schema.get("items")
        if not isinstance(child, dict):
            raise QueryContractError(f"List field {field_name!r} nested arrays require an items schema")
        _validate_item_schema(child, f"{field_name}[][]", supported)
    enum_values = schema.get("enum")
    if "enum" in schema and (not isinstance(enum_values, list) or not enum_values):
        raise QueryContractError(f"List field {field_name!r} enum items require non-empty enum choices")


def _validate_spec(name: str, raw: FieldSpec | dict[str, Any], supported: frozenset[str]) -> FieldSpec:
    try:
        spec = raw if isinstance(raw, FieldSpec) else FieldSpec.model_validate(_named_field(name, raw))
    except (ValidationError, TypeError) as exc:
        raise QueryContractError(f"Invalid field specification for {name!r}: {exc}") from exc
    if spec.name != name:
        raise QueryContractError(f"Field map key {name!r} does not match spec name {spec.name!r}")
    if spec.source_only is not None or spec.knowledge is not None or spec.null_threshold is not None:
        raise QueryContractError(
            f"Field {name!r} sets source_only, knowledge, or null_threshold, which the qualified adapter does not implement"
        )
    allowed_constraints = (
        {"duration_contract"} if spec.type == FieldType.DURATION else
        {"time_contract"} if spec.type == FieldType.TIME else
        set()
    )
    unknown_constraints = set(spec.constraints) - allowed_constraints
    if unknown_constraints:
        raise QueryContractError(
            f"Field {name!r} has unsupported constraint keys: {', '.join(sorted(unknown_constraints))}"
        )
    if "duration_contract" in spec.constraints:
        contract = spec.constraints["duration_contract"]
        allowed_duration_keys = {"representation", "unit", "integer", "exhaustive", "scope", "derived_interval"}
        if not isinstance(contract, dict) or set(contract) - allowed_duration_keys:
            raise QueryContractError(f"Field {name!r} has an unsupported duration contract")
    if "time_contract" in spec.constraints:
        contract = spec.constraints["time_contract"]
        if not isinstance(contract, dict) or set(contract) - {"timezone_required"}:
            raise QueryContractError(f"Field {name!r} has an unsupported time contract")
    if spec.type.value not in supported:
        raise QueryContractError(
            f"Field {name!r} requests unsupported type {spec.type.value!r}; "
            f"supported types are {', '.join(sorted(supported))}"
        )
    if spec.type == FieldType.BOOLEAN and not spec.nullable:
        raise QueryContractError(
            f"Boolean field {name!r} must be nullable to represent the unknown outcome"
        )
    if spec.type == FieldType.ENUM and not spec.enum:
        raise QueryContractError(f"Enum field {name!r} requires a non-empty enum choice list")
    if spec.type == FieldType.OBJECT and spec.properties is None:
        raise QueryContractError(f"Object field {name!r} requires a properties schema")
    if spec.type == FieldType.LIST and spec.items is None:
        raise QueryContractError(f"List field {name!r} requires an item schema")
    for prop_name, prop in (spec.properties or {}).items():
        _validate_spec(prop_name, prop, supported)
    if spec.type == FieldType.LIST:
        item = spec.items
        if isinstance(item, str):
            if item not in supported:
                raise QueryContractError(f"List field {name!r} requests unsupported item type {item!r}")
        elif isinstance(item, dict):
            _validate_item_schema(item, name, supported)
    return spec


def _compute_raw(name: str, raw: Any) -> ComputeFieldSpec | None:
    if isinstance(raw, ComputeFieldSpec):
        return raw
    if isinstance(raw, dict) and raw.get("type") == "compute":
        allowed = {"type", "result_type", "program", "instructions", "unit"}
        unknown = set(raw) - allowed
        if unknown:
            raise QueryContractError(
                f"Compute field {name!r} uses unsupported keys: {', '.join(sorted(unknown))}"
            )
        if not isinstance(raw.get("result_type"), str):
            raise QueryContractError(f"Compute field {name!r} requires an explicit result_type")
        if not isinstance(raw.get("program"), dict):
            raise QueryContractError(
                f"Compute field {name!r} requires an explicit versioned program; automatic plan inference is experimental"
            )
        if not isinstance(raw.get("instructions", ""), str):
            raise QueryContractError(f"Compute field {name!r} instructions must be text")
        if raw.get("unit") is not None and not isinstance(raw.get("unit"), str):
            raise QueryContractError(f"Compute field {name!r} unit must be text")
        return ComputeFieldSpec(
            result_type=raw["result_type"],
            program=raw["program"],
            instructions=raw.get("instructions", ""),
            unit=raw.get("unit"),
        )
    return None


def _compute_references(node: Any) -> set[str]:
    if not isinstance(node, dict):
        return set()
    refs = {node["ref"]} if set(node) == {"ref"} and isinstance(node.get("ref"), str) else set()
    for value in node.values():
        if isinstance(value, dict):
            refs.update(_compute_references(value))
        elif isinstance(value, list):
            for item in value:
                refs.update(_compute_references(item))
    return refs


def _validate_compute_program(
    name: str,
    spec: ComputeFieldSpec,
    input_specs: dict[str, FieldSpec],
) -> None:
    result_types = {"number", "date", "datetime", "duration", "boolean", "text"}
    if spec.result_type not in result_types:
        raise QueryContractError(
            f"Compute field {name!r} has unsupported result_type {spec.result_type!r}"
        )
    from clairlet.compute import ComputeContractError, evaluate

    refs = _compute_references(spec.program.get("expr"))
    unknown = refs - set(input_specs)
    if unknown:
        raise QueryContractError(
            f"Compute field {name!r} references fields that are not direct extraction inputs: "
            f"{', '.join(sorted(unknown))}"
        )
    dummy: dict[str, dict[str, Any]] = {}
    for field_name in refs:
        field_spec = input_specs[field_name]
        kind = field_spec.type.value
        defaults: dict[str, Any] = {
            "number": "1",
            "date": "2000-01-02",
            "datetime": "2000-01-02T00:00:00+00:00",
            "duration": "1",
            "boolean": True,
            "text": "x",
        }
        if kind not in defaults:
            raise QueryContractError(
                f"Compute field {name!r} cannot reference {kind!r} field {field_name!r}"
            )
        dummy[field_name] = {
            "type": kind,
            "value": defaults[kind],
            "unit": field_spec.unit,
            "status": "present",
        }
    try:
        probe = evaluate(spec.program, dummy)
    except (ComputeContractError, TypeError, ValueError) as exc:
        raise QueryContractError(f"Compute field {name!r} has an invalid program: {exc}") from exc
    if probe.type != spec.result_type:
        raise QueryContractError(
            f"Compute field {name!r} declares result_type {spec.result_type!r} "
            f"but its program returns {probe.type!r}"
        )
    if spec.unit is not None and probe.unit != spec.unit:
        raise QueryContractError(
            f"Compute field {name!r} declares unit {spec.unit!r} but program returns {probe.unit!r}"
        )


def run_query(engine: QueryEngine, request: QueryRequest) -> dict[str, Any]:
    """Execute independent typed field queries and return a stable public envelope.

    Engines must publish their actual type capabilities.  Unknown/unsupported
    types fail before inference instead of being silently coerced to text.
    """
    if not isinstance(request.state, str) or not request.state.strip():
        raise QueryContractError("state must be a non-empty string")
    if not request.fields:
        raise QueryContractError("fields must contain at least one requested field")
    supported = frozenset(getattr(engine, "supported_field_types", ()))
    if not supported:
        raise QueryContractError("engine must declare supported_field_types")
    compute_specs = {
        name: compute_spec
        for name, raw in request.fields.items()
        if (compute_spec := _compute_raw(name, raw)) is not None
    }
    specs = {
        name: _validate_spec(name, raw, supported)
        for name, raw in request.fields.items()
        if name not in compute_specs
    }
    for name, compute_spec in compute_specs.items():
        _validate_compute_program(name, compute_spec, specs)
    result: dict[str, Any] = {}
    raw_fields: dict[str, Any] = {}
    if specs:
        record = CanonicalRecord(
            record_id="query-request",
            document_id="query-state",
            source_dataset="clairlet-query-api",
            source_record_id="query-request",
            source_revision="runtime",
            source_license="user-provided",
            document_text=request.state,
            reference_date=request.reference_date,
            fields=specs,
        )
        result = engine.extract(record)
        raw_fields = result.get("fields", result)
    answers: dict[str, dict[str, Any]] = {}
    for name in specs:
        prediction = raw_fields.get(name)
        if not isinstance(prediction, dict):
            raise RuntimeError(f"Engine omitted requested field {name!r}")
        evidence = []
        for span in prediction.get("spans", prediction.get("evidence_spans", [])) or []:
            if isinstance(span, dict):
                start, end = int(span["start"]), int(span["end"])
            else:
                start, end = int(span[0]), int(span[1])
            if start < 0 or end < start or end > len(request.state):
                continue
            evidence.append({"source": "state", "start": start, "end": end, "text": request.state[start:end]})
        value = prediction.get("value")
        status = prediction.get("state", prediction.get("status", "invalid"))
        if specs[name].type == FieldType.BOOLEAN and value is None and status in {
            "missing", "explicit_null", "ambiguous"
        }:
            status = "unknown"
        answers[name] = {
            "type": specs[name].type.value,
            "value": value,
            "status": status,
            "status_detail": prediction.get("state", prediction.get("status", "invalid")),
            "valid": bool(prediction.get("valid", False)),
            "complete": bool(prediction.get("complete", prediction.get("valid", False))),
            "confidence": prediction.get("confidence"),
            "p_null": prediction.get("p_null"),
            "evidence": evidence,
            **({"unit": specs[name].unit} if specs[name].unit else {}),
        }
    compute_latency_ms = 0.0
    if compute_specs:
        from clairlet.compute import evaluate

        for name, compute_spec in compute_specs.items():
            inputs: dict[str, dict[str, Any]] = {}
            for input_name, input_spec in specs.items():
                answer = answers[input_name]
                status = answer["status_detail"]
                if status == "unknown":
                    status = "missing"
                if status not in {"present", "missing", "ambiguous", "explicit_null", "invalid"}:
                    status = "invalid"
                inputs[input_name] = {
                    "type": input_spec.type.value,
                    "value": answer["value"],
                    "status": status,
                    "unit": input_spec.unit,
                    "evidence": answer["evidence"],
                }
            started = time.perf_counter()
            computed = evaluate(compute_spec.program, inputs)
            compute_latency_ms += (time.perf_counter() - started) * 1000
            if computed.type != compute_spec.result_type:
                raise RuntimeError(
                    f"Compute field {name!r} returned {computed.type!r}, expected {compute_spec.result_type!r}"
                )
            if compute_spec.unit is not None and computed.unit != compute_spec.unit:
                raise RuntimeError(
                    f"Compute field {name!r} returned unit {computed.unit!r}, expected {compute_spec.unit!r}"
                )
            status = computed.status
            if computed.type == "boolean" and computed.value is None and status in {
                "missing", "explicit_null", "ambiguous"
            }:
                status = "unknown"
            answers[name] = {
                "type": computed.type,
                "value": computed.as_dict()["value"],
                "status": status,
                "status_detail": computed.status,
                "valid": computed.valid,
                "complete": computed.valid,
                "confidence": None,
                "p_null": None,
                "evidence": list(computed.evidence),
                "provenance": list(computed.provenance),
                **({"unit": computed.unit} if computed.unit else {}),
            }
    usage = {
        "latency_ms": (result.get("latency_ms") or 0.0) + compute_latency_ms,
        "compute_latency_ms": compute_latency_ms,
        "processed_prompt_tokens": result.get("prefill_tokens"),
        "cached_prompt_tokens": result.get("prompt_tokens_cached"),
        "generated_tokens": result.get("generated_tokens"),
    }
    return {
        "answers": answers,
        "valid": all(answer["valid"] for answer in answers.values()),
        "usage": usage,
    }


class FlashQueryAdapter:
    """Public query adapter for the qualified independent-slot Flash runtime."""

    def __init__(
        self,
        extractor: Any,
        *,
        duration_route: str = "slot_surface_norm",
        date_route: str = "slot_iso",
        boolean_prompt_mode: str = "rich",
        list_cap_policy: str = "schema_bounded",
    ) -> None:
        self.extractor = extractor
        self.duration_route = duration_route
        self.date_route = date_route
        self.boolean_prompt_mode = boolean_prompt_mode
        self.list_cap_policy = list_cap_policy
        self.supported_field_types = frozenset(
            {"text", "number", "date", "boolean", "enum", "object", "list"}
            | ({"time", "duration"} if duration_route != "unsupported" else set())
        )

    def extract(self, record: CanonicalRecord, **options: Any) -> dict[str, Any]:
        return self.extractor.extract(
            record,
            arm="s2-boundary",
            adapted=True,
            duration_route=self.duration_route,
            date_route=self.date_route,
            boolean_prompt_mode=self.boolean_prompt_mode,
            list_cap_policy=self.list_cap_policy,
            **options,
        )
