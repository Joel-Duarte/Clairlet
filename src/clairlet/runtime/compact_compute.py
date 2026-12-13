"""Experimental one-slot compact-language computational planning adapter."""

from __future__ import annotations

import time
from typing import Any

from clairlet.compute import ComputeContractError
from clairlet.compute.compact import compile_compact_instruction
from clairlet.runtime.query import QueryContractError, QueryEngine, _validate_spec
from clairlet.schemas.canonical import CanonicalRecord, FieldSpec, FieldType

_FIELD = "__clairlet_compact_compute_instruction"
_OPERATIONS = (
    "ADD, SUB, MUL, DIV, RATIO, PCT_CHANGE, SUM, AVG, MIN, MAX, EQ, NE, LT, LTE, GT, GTE, "
    "ADD_DAYS, SUB_DAYS, ADD_MONTHS, SUB_MONTHS, DATE_DIFF, CONVERT"
)


def _direct_rule(result_type: str) -> str:
    if result_type == "boolean":
        return "For Boolean output, use a comparison operation; DIRECT(true or false) is allowed only if that exact literal occurs in the source. "
    if result_type == "duration":
        return "For duration output, use DATE_DIFF on two source dates; direct numeric duration extraction is unsupported. "
    return "Use DIRECT only when the final numeric or ISO date answer is explicitly written in the source. "


def run_compact_compute_query(
    engine: QueryEngine,
    *,
    state: str,
    instructions: str,
    result_type: str,
    result_unit: str | None = None,
    field_name: str = "answer",
) -> dict[str, Any]:
    """Generate one compact instruction, ground it, then use the safe evaluator.

    This remains outside public ``run_query``. No source code is evaluated and
    no second neural pass or agent loop is introduced.
    """
    if not isinstance(state, str) or not state.strip():
        raise QueryContractError("state must be non-empty text")
    if not isinstance(instructions, str) or not instructions.strip():
        raise QueryContractError("instructions must be non-empty text")
    if result_type not in {"number", "date", "duration", "boolean"}:
        raise QueryContractError("compact computation supports number, date, duration, and boolean results")
    spec = FieldSpec(
        name=_FIELD,
        type=FieldType.TEXT,
        nullable=False,
        max_length=512,
        instructions=(
            "Translate the user's calculation request into exactly one compact Clairlet instruction. "
            f"Requested result type: {result_type}; requested unit: {result_unit or 'none'}. "
            f"Allowed operations: {_OPERATIONS}. "
            "Output only MISSING, AMBIGUOUS, a supported DIRECT(...) form, or one operation call in the form "
            "OPERATOR(source_literal,source_literal,...). Use only exact numbers and ISO dates present "
            "in the source; do not copy values from this instruction. "
            f"answer is explicitly written in the source. {_direct_rule(result_type)} "
            "Use MISSING when required information is absent, "
            "and AMBIGUOUS when competing evidence cannot be resolved. "
            "Do not include prose, JSON, offsets, explanations, or operations outside the allowlist. "
            f"User request: {instructions}"
        ),
    )
    supported = frozenset(getattr(engine, "supported_field_types", ()))
    if not supported:
        raise QueryContractError("engine must declare supported_field_types")
    spec = _validate_spec(_FIELD, spec, supported)
    record = CanonicalRecord(
        record_id="compact-compute-request",
        document_id="compact-compute-state",
        source_dataset="clairlet-compact-compute-prototype",
        source_record_id="compact-compute-request",
        source_revision="experimental",
        source_license="user-provided",
        document_text=state,
        fields={_FIELD: spec},
    )
    model_result = engine.extract(record)
    raw_fields = model_result.get("fields", model_result)
    prediction = raw_fields.get(_FIELD)
    raw_instruction = prediction.get("value") if isinstance(prediction, dict) else None
    started = time.perf_counter()
    try:
        if not isinstance(raw_instruction, str):
            raise ComputeContractError("model did not return a compact instruction string")
        compiled = compile_compact_instruction(
            raw_instruction,
            state=state,
            result_type=result_type,
            result_unit=result_unit,
        )
        mode = compiled["mode"]
        answer = {
            "type": result_type,
            "value": compiled["value"],
            "unit": compiled.get("unit"),
            "status": mode if mode in {"missing", "ambiguous"} else "present",
            "status_detail": mode if mode in {"missing", "ambiguous"} else "present",
            "valid": compiled["valid"],
            "complete": compiled["valid"],
            "evidence": compiled["evidence"],
            "provenance": compiled["provenance"],
            "plan": {
                "mode": mode,
                "instruction": raw_instruction,
                "operation": compiled.get("operation"),
            },
        }
        if "program" in compiled:
            answer["program"] = compiled["program"]
    except (ComputeContractError, ValueError, TypeError) as error:
        answer = {
            "type": result_type,
            "value": None,
            "unit": result_unit,
            "status": "invalid",
            "status_detail": "invalid_compact_instruction",
            "valid": False,
            "complete": False,
            "evidence": [],
            "provenance": [],
            "plan": {"mode": "invalid", "instruction": raw_instruction},
            "error": str(error),
        }
    compute_latency = (time.perf_counter() - started) * 1000
    usage = dict(model_result.get("usage", {}))
    usage.setdefault("processed_prompt_tokens", model_result.get("prefill_tokens"))
    usage.setdefault("cached_prompt_tokens", model_result.get("prompt_tokens_cached"))
    usage.setdefault("generated_tokens", model_result.get("generated_tokens"))
    usage["model_invocations"] = int(usage.get("model_invocations", 1))
    return {
        "answers": {field_name: answer},
        "usage": usage,
        "compute_latency_ms": compute_latency,
        "raw_instruction": raw_instruction,
    }
