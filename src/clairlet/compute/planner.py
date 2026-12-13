"""Bounded representation and validation for experimental neural compute plans.

This module intentionally accepts a tiny plan language. Model output is never
interpreted as Python or as an arbitrary evaluator AST. It is converted to the
versioned deterministic compute contract only after operation, operands, and
source spans pass validation.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from clairlet.compute import COMPUTE_CONTRACT_VERSION, ComputeContractError, evaluate

_OPS_BY_RESULT = {
    "number": ("add", "sub", "mul", "div", "ratio", "percent_change"),
    "date": ("date_add_days", "date_sub_days", "date_add_months", "date_sub_months"),
}
_NUMBER_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")


def supported_plan_ops(result_type: str) -> tuple[str, ...]:
    """Return the finite operation vocabulary qualified by this prototype."""
    try:
        return _OPS_BY_RESULT[result_type]
    except KeyError as exc:
        raise ComputeContractError(
            f"automatic compute plans do not support result type {result_type!r}"
        ) from exc


def _span(state: str, item: dict[str, Any], prefix: str) -> tuple[int, int, str]:
    start, end = item.get(f"{prefix}_start"), item.get(f"{prefix}_end")
    if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
        raise ComputeContractError(f"{prefix} evidence offsets must be integers")
    if start < 0 or end <= start or end > len(state):
        raise ComputeContractError(f"{prefix} evidence offsets are outside the source")
    return start, end, state[start:end]


def _number(value: Any, evidence_text: str, label: str) -> Decimal:
    if not isinstance(value, (str, int, float, Decimal)) or isinstance(value, bool):
        raise ComputeContractError(f"{label} must be a scalar number")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ComputeContractError(f"{label} is not a decimal number") from exc
    if not number.is_finite() or not _NUMBER_RE.fullmatch(str(value).strip()):
        raise ComputeContractError(f"{label} must use a plain finite decimal representation")
    candidates = re.findall(r"(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?![\w.])", evidence_text)
    if not any(Decimal(candidate) == number for candidate in candidates):
        raise ComputeContractError(f"{label} is not present in its cited source span")
    return number


def _date(value: Any, evidence_text: str, label: str) -> date:
    if not isinstance(value, str):
        raise ComputeContractError(f"{label} must be an ISO date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ComputeContractError(f"{label} must be an ISO date") from exc
    if value not in evidence_text:
        raise ComputeContractError(f"{label} is not present in its cited source span")
    return parsed


def _validate_unit(unit: Any, evidence_text: str, default: str | None, label: str) -> str | None:
    if unit is None or unit == "":
        return default
    if not isinstance(unit, str) or unit.casefold() not in evidence_text.casefold():
        raise ComputeContractError(f"{label} unit is not present in its cited source span")
    return unit


def compile_neural_plan(
    plan: dict[str, Any],
    *,
    state: str,
    result_type: str,
    result_unit: str | None = None,
) -> dict[str, Any] | None:
    """Validate one bounded neural plan and return a versioned compute program.

    Returns ``None`` for explicit missing or ambiguous modes. Otherwise it
    returns a pair containing the versioned program and verified evidence.
    Direct mode is handled by :func:`read_neural_plan`.
    """
    if not isinstance(plan, dict):
        raise ComputeContractError("automatic plan output must be an object")
    mode = plan.get("mode")
    if mode in {"missing", "ambiguous"}:
        return None
    ops = supported_plan_ops(result_type)
    op = plan.get("op")
    if mode != "compute" or op not in ops:
        raise ComputeContractError("automatic plan mode or operation is unsupported")

    date_op = op in {"date_add_days", "date_sub_days", "date_add_months", "date_sub_months"}
    first_type = "date" if date_op else "number"
    second_type = "number"
    start1, end1, evidence1 = _span(state, plan, "operand1")
    start2, end2, evidence2 = _span(state, plan, "operand2")

    if first_type == "date":
        first: Any = _date(plan.get("operand1"), evidence1, "operand1")
        second = _number(plan.get("operand2"), evidence2, "operand2")
        if second != second.to_integral_value():
            raise ComputeContractError("date offsets must be integer day or month counts")
        executor_op = {
            "date_sub_days": "date_add_days",
            "date_sub_months": "date_add_months",
        }.get(op, op)
        if op in {"date_sub_days", "date_sub_months"}:
            second = -second
        unit1 = unit2 = None
    else:
        first = _number(plan.get("operand1"), evidence1, "operand1")
        second = _number(plan.get("operand2"), evidence2, "operand2")
        default_units = {
            "mul": (None, result_unit),
            "div": (result_unit, None),
            "ratio": (None, None),
            "percent_change": (None, None),
            "add": (result_unit, result_unit),
            "sub": (result_unit, result_unit),
        }[op]
        unit1 = _validate_unit(plan.get("unit1"), evidence1, default_units[0], "operand1")
        unit2 = _validate_unit(plan.get("unit2"), evidence2, default_units[1], "operand2")

    program = {
        "version": COMPUTE_CONTRACT_VERSION,
        "expr": {
            "op": executor_op,
            "args": [
                {"value": str(first), "type": first_type, **({"unit": unit1} if unit1 else {})},
                {"value": str(second), "type": second_type, **({"unit": unit2} if unit2 else {})},
            ],
        },
    }
    result = evaluate(program, {})
    if result.type != result_type:
        raise ComputeContractError(
            f"plan returns {result.type!r}, requested {result_type!r}"
        )
    if result_unit is not None and result.unit != result_unit:
        raise ComputeContractError(
            f"plan returns unit {result.unit!r}, requested {result_unit!r}"
        )
    # Literals cannot carry provenance spans in the expression contract, so
    # validated source citations are attached to a distinct immutable copy.
    return {
        "program": program,
        "operation": op,
        "operands": [str(plan.get("operand1")), str(plan.get("operand2"))],
        "evidence": [
            {"source": "state", "start": start1, "end": end1, "text": evidence1},
            {"source": "state", "start": start2, "end": end2, "text": evidence2},
        ],
    }


def read_neural_plan(
    plan: dict[str, Any], *, state: str, result_type: str
) -> dict[str, Any]:
    """Validate the model's mode and any direct typed answer."""
    if not isinstance(plan, dict):
        raise ComputeContractError("automatic plan output must be an object")
    mode = plan.get("mode")
    if mode in {"missing", "ambiguous"}:
        return {"mode": mode, "value": None, "evidence": []}
    if mode == "compute":
        return {"mode": mode}
    if mode != "direct":
        raise ComputeContractError("automatic plan mode must be direct, compute, missing, or ambiguous")
    start, end, evidence = _span(state, plan, "direct")
    value = plan.get("value")
    if result_type == "number":
        normalized: Any = _number(value, evidence, "direct value")
    elif result_type == "date":
        normalized = _date(value, evidence, "direct value")
    else:
        raise ComputeContractError(f"automatic direct answers do not support {result_type!r}")
    return {
        "mode": "direct",
        "value": str(normalized) if result_type == "number" else normalized.isoformat(),
        "evidence": [{"source": "state", "start": start, "end": end, "text": evidence}],
    }
