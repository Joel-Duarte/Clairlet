"""Experimental single-pass query-to-compute-plan adapter.

This module is intentionally separate from :mod:`clairlet.runtime.query` until
the neural operation-selection contract has passed model evaluation. It uses
one constrained object field, validates source evidence, and delegates final
arithmetic/date work to the safe deterministic evaluator.
"""

from __future__ import annotations

import time
from typing import Any

from clairlet.compute import ComputeContractError, evaluate
from clairlet.compute.planner import compile_neural_plan, read_neural_plan, supported_plan_ops
from clairlet.runtime.query import QueryContractError, QueryEngine, _validate_spec
from clairlet.schemas.canonical import CanonicalRecord, FieldSpec, FieldType


def _plan_spec(name: str, *, instructions: str, result_type: str, unit: str | None) -> FieldSpec:
    if result_type not in {"number", "date"}:
        raise QueryContractError("automatic compute prototype supports only number and date results")
    properties: dict[str, FieldSpec] = {
        "mode": FieldSpec(
            name="mode", type=FieldType.ENUM, nullable=False,
            enum=["direct", "compute", "missing", "ambiguous"],
            instructions="Choose direct, compute, missing, or ambiguous.",
        ),
        "value": FieldSpec(
            name="value", type=FieldType(result_type), nullable=True, unit=unit,
            instructions="For direct mode, return the requested final typed value; otherwise null.",
        ),
        "op": FieldSpec(
            name="op", type=FieldType.ENUM, nullable=True,
            enum=list(supported_plan_ops(result_type)),
            instructions="For compute mode, choose one supported operation; otherwise null.",
        ),
    }
    for key in ("operand1", "operand2", "unit1", "unit2"):
        properties[key] = FieldSpec(
            name=key, type=FieldType.TEXT, nullable=True,
            instructions="Return the exact grounded operand or its stated unit; otherwise null.",
        )
    for prefix in ("direct", "operand1", "operand2"):
        for suffix in ("start", "end"):
            key = f"{prefix}_{suffix}"
            properties[key] = FieldSpec(
                name=key, type=FieldType.NUMBER, nullable=True, integer=True, minimum=0,
                instructions="Character offset into the source evidence, or null when unused.",
            )
    field_instructions = (
        "Return one bounded computational decision for this query. "
        f"Requested result type: {result_type}. User instruction: {instructions}. "
        "Use direct only when the final answer is explicitly stated. Use compute only for a listed operation "
        "and cite exact character spans for both operands. Use missing when required information is absent; "
        "use ambiguous when competing evidence cannot be resolved. Do not invent values or offsets."
    )
    return FieldSpec(
        name=name, type=FieldType.OBJECT, nullable=False,
        properties=properties, instructions=field_instructions,
    )


def run_automatic_compute_query(
    engine: QueryEngine,
    *,
    state: str,
    instructions: str,
    result_type: str,
    result_unit: str | None = None,
    field_name: str = "result",
) -> dict[str, Any]:
    """Run one experimental model plan slot and deterministic final execution.

    This function is not enabled by ``run_query``. It is an executable
    qualification route with a stable answer envelope; unsupported engines and
    plan schemas fail before model inference.
    """
    if not isinstance(state, str) or not state.strip():
        raise QueryContractError("state must be a non-empty string")
    if not isinstance(instructions, str) or not instructions.strip():
        raise QueryContractError("instructions must be non-empty text")
    if result_unit is not None and not isinstance(result_unit, str):
        raise QueryContractError("result_unit must be text")
    internal_name = "__clairlet_automatic_compute_plan"
    raw_spec = _plan_spec(
        internal_name,
        instructions=instructions,
        result_type=result_type,
        unit=result_unit,
    )
    supported = frozenset(getattr(engine, "supported_field_types", ()))
    if not supported:
        raise QueryContractError("engine must declare supported_field_types")
    spec = _validate_spec(internal_name, raw_spec, supported)
    record = CanonicalRecord(
        record_id="automatic-compute-request",
        document_id="automatic-compute-state",
        source_dataset="clairlet-automatic-compute-prototype",
        source_record_id="automatic-compute-request",
        source_revision="experimental",
        source_license="user-provided",
        document_text=state,
        fields={internal_name: spec},
    )
    model_result = engine.extract(record)
    raw_fields = model_result.get("fields", model_result)
    prediction = raw_fields.get(internal_name)
    raw_plan = prediction.get("value") if isinstance(prediction, dict) else None
    compute_latency_ms = 0.0
    try:
        parsed = read_neural_plan(raw_plan, state=state, result_type=result_type)
        if parsed["mode"] == "direct":
            answer = {
                "type": result_type,
                "value": parsed["value"],
                "status": "present",
                "status_detail": "present",
                "valid": True,
                "complete": True,
                "evidence": parsed["evidence"],
                "provenance": [{"mode": "direct"}],
                "plan": {"mode": "direct"},
            }
        elif parsed["mode"] in {"missing", "ambiguous"}:
            answer = {
                "type": result_type,
                "value": None,
                "status": parsed["mode"],
                "status_detail": parsed["mode"],
                "valid": False,
                "complete": False,
                "evidence": [],
                "provenance": [{"mode": parsed["mode"]}],
                "plan": {"mode": parsed["mode"]},
            }
        else:
            compiled = compile_neural_plan(
                raw_plan,
                state=state,
                result_type=result_type,
                result_unit=result_unit,
            )
            if compiled is None:
                raise ComputeContractError("compute plan unexpectedly has no program")
            started = time.perf_counter()
            computed = evaluate(compiled["program"], {})
            compute_latency_ms = (time.perf_counter() - started) * 1000
            if result_unit is not None and computed.unit != result_unit:
                raise ComputeContractError("computed unit does not match the requested unit")
            answer = {
                "type": computed.type,
                "value": computed.as_dict()["value"],
                "status": computed.status,
                "status_detail": computed.status,
                "valid": computed.valid,
                "complete": computed.valid,
                "evidence": compiled["evidence"],
                "provenance": list(computed.provenance),
                "plan": {
                    "mode": "compute",
                    "operation": compiled["operation"],
                    "operands": compiled["operands"],
                },
            }
            if computed.unit:
                answer["unit"] = computed.unit
    except (ComputeContractError, TypeError, ValueError):
        answer = {
            "type": result_type,
            "value": None,
            "status": "invalid",
            "status_detail": "invalid_plan",
            "valid": False,
            "complete": False,
            "evidence": [],
        }
    if result_unit:
        answer.setdefault("unit", result_unit)
    if isinstance(prediction, dict):
        answer["confidence"] = prediction.get("confidence")
        answer["p_null"] = prediction.get("p_null")
    latency = (model_result.get("latency_ms") or 0.0) + compute_latency_ms
    return {
        "answers": {field_name: answer},
        "valid": bool(answer["valid"]),
        "usage": {
            "latency_ms": latency,
            "compute_latency_ms": compute_latency_ms,
            "processed_prompt_tokens": model_result.get("prefill_tokens"),
            "cached_prompt_tokens": model_result.get("prompt_tokens_cached"),
            "generated_tokens": model_result.get("generated_tokens"),
            "model_invocations": 1,
        },
    }
