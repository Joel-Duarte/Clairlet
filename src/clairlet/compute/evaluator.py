"""Versioned allowlisted AST evaluator. It never evaluates source code."""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import (
    ROUND_05UP,
    ROUND_CEILING,
    ROUND_DOWN,
    ROUND_FLOOR,
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    ROUND_UP,
    Decimal,
    InvalidOperation,
    localcontext,
)
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

COMPUTE_CONTRACT_VERSION = "1.0.0"
_OPS = frozenset({
    "add", "sub", "mul", "div", "eq", "ne", "lt", "lte", "gt", "gte",
    "convert", "date_add_months", "date_add_days", "date_diff",
    "duration_between", "datetime_add_duration", "round", "sum", "average",
    "min", "max", "count", "ratio", "percent_change", "if",
})
_ROUNDING_MODES = {
    "half_up": ROUND_HALF_UP,
    "half_even": ROUND_HALF_EVEN,
    "down": ROUND_DOWN,
    "up": ROUND_UP,
    "floor": ROUND_FLOOR,
    "ceiling": ROUND_CEILING,
    "05up": ROUND_05UP,
}
_MAX_DEPTH = 32
_MAX_NODES = 512
_MAX_INPUTS = 256


class ComputeContractError(ValueError):
    """The program or its typed inputs do not match the compute contract."""


@dataclass(frozen=True)
class ComputeResult:
    value: Any
    type: str
    status: str
    valid: bool
    unit: str | None = None
    evidence: tuple[dict[str, Any], ...] = ()
    provenance: tuple[dict[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "value": _json_value(self.value),
            "type": self.type,
            "status": self.status,
            "valid": self.valid,
            **({"unit": self.unit} if self.unit else {}),
            "evidence": list(self.evidence),
            "provenance": list(self.provenance),
        }


@dataclass(frozen=True)
class _Value:
    value: Any
    type: str
    status: str = "present"
    unit: str | None = None
    evidence: tuple[dict[str, Any], ...] = ()
    provenance: tuple[dict[str, Any], ...] = ()

    @property
    def valid(self) -> bool:
        return self.status == "present"


class _Budget:
    def __init__(self) -> None:
        self.nodes = 0

    def visit(self, depth: int) -> None:
        self.nodes += 1
        if depth > _MAX_DEPTH or self.nodes > _MAX_NODES:
            raise ComputeContractError("expression exceeds the depth or node limit")


_UNIT_TABLE: dict[str, tuple[str, Decimal, Decimal]] = {
    # unit: (dimension, multiply by scale then add offset)
    "m": ("length", Decimal(1), Decimal(0)),
    "km": ("length", Decimal(1000), Decimal(0)),
    "cm": ("length", Decimal("0.01"), Decimal(0)),
    "mm": ("length", Decimal("0.001"), Decimal(0)),
    "mi": ("length", Decimal("1609.344"), Decimal(0)),
    "ft": ("length", Decimal("0.3048"), Decimal(0)),
    "in": ("length", Decimal("0.0254"), Decimal(0)),
    "kg": ("mass", Decimal(1), Decimal(0)),
    "g": ("mass", Decimal("0.001"), Decimal(0)),
    "mg": ("mass", Decimal("0.000001"), Decimal(0)),
    "lb": ("mass", Decimal("0.45359237"), Decimal(0)),
    "l": ("volume", Decimal(1), Decimal(0)),
    "ml": ("volume", Decimal("0.001"), Decimal(0)),
    "s": ("elapsed", Decimal(1), Decimal(0)),
    "min": ("elapsed", Decimal(60), Decimal(0)),
    "h": ("elapsed", Decimal(3600), Decimal(0)),
    "day": ("calendar_days", Decimal(1), Decimal(0)),
    "week": ("calendar_days", Decimal(7), Decimal(0)),
    "month": ("calendar_months", Decimal(1), Decimal(0)),
    "year": ("calendar_months", Decimal(12), Decimal(0)),
    "K": ("temperature", Decimal(1), Decimal(0)),
    "C": ("temperature", Decimal(1), Decimal("273.15")),
    "F": ("temperature", Decimal(5) / Decimal(9), Decimal("255.3722222222222222222222222")),
}


def _json_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return format(value, "f")
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def _decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ComputeContractError("numeric values must be finite decimal-compatible scalars")
    text = str(value)
    if len(text) > 128:
        raise ComputeContractError("numeric values may contain at most 128 characters")
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ComputeContractError(f"invalid decimal value {value!r}") from exc
    if not number.is_finite():
        raise ComputeContractError("numeric values must be finite")
    if abs(number.adjusted()) > 100:
        raise ComputeContractError("numeric values may not exceed 100 decimal orders of magnitude")
    return number


def _parse_datetime(value: Any, timezone_name: str | None = None) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        try:
            result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ComputeContractError(f"invalid ISO datetime {value!r}") from exc
    else:
        raise ComputeContractError("datetime values must be ISO strings or datetime objects")
    if timezone_name:
        try:
            zone = ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError as exc:
            raise ComputeContractError(f"unknown timezone {timezone_name!r}") from exc
        if result.tzinfo is not None:
            raise ComputeContractError("do not supply both a datetime offset and a timezone name")
        first = result.replace(tzinfo=zone, fold=0)
        second = result.replace(tzinfo=zone, fold=1)
        first_valid = first.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None) == result
        second_valid = second.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None) == result
        if not first_valid and not second_valid:
            raise ComputeContractError("local datetime falls in a timezone transition gap")
        if first_valid and second_valid and first.utcoffset() != second.utcoffset():
            raise ComputeContractError("ambiguous local datetime requires an explicit UTC offset")
        result = first if first_valid else second
    return result


def _read_inputs(inputs: dict[str, Any]) -> dict[str, _Value]:
    if not isinstance(inputs, dict) or len(inputs) > _MAX_INPUTS:
        raise ComputeContractError("inputs must be an object with at most 256 entries")
    values: dict[str, _Value] = {}
    for name, raw in inputs.items():
        if not isinstance(name, str) or not name or not isinstance(raw, dict):
            raise ComputeContractError("each input must be a named object")
        status = raw.get("status", "present")
        if status not in {"present", "missing", "ambiguous", "explicit_null", "invalid"}:
            raise ComputeContractError(f"input {name!r} has unsupported status {status!r}")
        kind = raw.get("type", "number")
        allowed = {"number", "date", "datetime", "duration", "boolean", "text"}
        if kind not in allowed:
            raise ComputeContractError(f"input {name!r} has unsupported type {kind!r}")
        value = raw.get("value")
        unit = raw.get("unit")
        evidence = raw.get("evidence", [])
        if not isinstance(evidence, list):
            raise ComputeContractError(f"input {name!r} evidence must be a list")
        spans = []
        for span in evidence:
            if not isinstance(span, dict) or not isinstance(span.get("start"), int) or not isinstance(span.get("end"), int):
                raise ComputeContractError(f"input {name!r} has malformed evidence")
            if span["start"] < 0 or span["end"] < span["start"]:
                raise ComputeContractError(f"input {name!r} has invalid evidence bounds")
            if any(key in span and not isinstance(span[key], str) for key in ("source", "text")):
                raise ComputeContractError(f"input {name!r} evidence source and text must be strings")
            spans.append({k: span[k] for k in ("source", "start", "end", "text") if k in span})
        if status == "present":
            if kind in {"number", "duration"}:
                value = _decimal(value)
            elif kind == "date":
                try:
                    value = value if isinstance(value, date) and not isinstance(value, datetime) else date.fromisoformat(str(value))
                except ValueError as exc:
                    raise ComputeContractError(f"input {name!r} has invalid ISO date") from exc
            elif kind == "datetime":
                value = _parse_datetime(value, raw.get("timezone"))
            elif kind == "boolean" and not isinstance(value, bool):
                raise ComputeContractError(f"input {name!r} must be boolean")
            elif kind == "text" and not isinstance(value, str):
                raise ComputeContractError(f"input {name!r} must be text")
        values[name] = _Value(value, kind, status, unit, tuple(spans), ({"input": name},))
    return values


def _failed(status: str, *values: _Value, kind: str = "number", unit: str | None = None) -> _Value:
    evidence = _unique_evidence(values)
    provenance = tuple(item for value in values for item in value.provenance)
    return _Value(None, kind, status, unit, evidence, provenance)


def _merge(op: str, *values: _Value, value: Any, kind: str, unit: str | None = None) -> _Value:
    evidence = _unique_evidence(values)
    provenance = tuple(item for value in values for item in value.provenance) + ({"op": op},)
    return _Value(value, kind, "present", unit, evidence, provenance)


def _unique_evidence(values: tuple[_Value, ...]) -> tuple[dict[str, Any], ...]:
    unique = []
    seen = set()
    for value in values:
        for item in value.evidence:
            marker = tuple(sorted(item.items()))
            if marker not in seen:
                unique.append(item)
                seen.add(marker)
    return tuple(unique)


def _status(*values: _Value) -> str | None:
    statuses = {value.status for value in values if not value.valid}
    if not statuses:
        return None
    return "ambiguous" if "ambiguous" in statuses else ("missing" if "missing" in statuses else sorted(statuses)[0])


def _convert(value: Decimal, source: str, target: str) -> Decimal:
    if source not in _UNIT_TABLE or target not in _UNIT_TABLE:
        raise ComputeContractError(f"unsupported unit conversion {source!r} to {target!r}")
    sdim, sscale, soff = _UNIT_TABLE[source]
    tdim, tscale, toff = _UNIT_TABLE[target]
    if sdim != tdim:
        raise ComputeContractError(f"incompatible units {source!r} and {target!r}")
    return (value * sscale + soff - toff) / tscale


def _evaluate(node: Any, inputs: dict[str, _Value], budget: _Budget, depth: int = 0) -> _Value:
    budget.visit(depth)
    if not isinstance(node, dict):
        raise ComputeContractError("expression nodes must be objects")
    if set(node) == {"ref"}:
        name = node["ref"]
        if not isinstance(name, str) or name not in inputs:
            raise ComputeContractError(f"unknown input reference {name!r}")
        return inputs[name]
    if set(node) in ({"value"}, {"value", "type"}, {"value", "type", "unit"}):
        kind = node.get("type", "number")
        value = node["value"]
        unit = node.get("unit")
        if kind in {"number", "duration"}:
            value = _decimal(value)
        elif kind == "boolean":
            if not isinstance(value, bool):
                raise ComputeContractError("boolean literal must be boolean")
        elif kind == "date":
            try:
                value = date.fromisoformat(str(value))
            except ValueError as exc:
                raise ComputeContractError("date literal must be ISO date") from exc
        elif kind == "datetime":
            value = _parse_datetime(value)
        elif kind == "text":
            if not isinstance(value, str):
                raise ComputeContractError("text literal must be a string")
        else:
            raise ComputeContractError(f"unsupported literal type {kind!r}")
        return _Value(value, kind, unit=unit, provenance=({"literal": _json_value(value)},))
    if set(node) != {"op", "args"}:
        raise ComputeContractError("operation nodes must contain exactly 'op' and 'args'")
    op, args = node["op"], node["args"]
    if op not in _OPS:
        raise ComputeContractError(f"unsupported operation {op!r}")
    if not isinstance(args, list):
        raise ComputeContractError("operation args must be a list")
    if op in {"sum", "average", "min", "max", "count"}:
        if not 1 <= len(args) <= _MAX_INPUTS:
            raise ComputeContractError(f"operation {op!r} expects 1 to {_MAX_INPUTS} arguments")
    elif op == "round":
        if len(args) not in {2, 3}:
            raise ComputeContractError("operation 'round' expects 2 or 3 arguments")
    else:
        expected = {"if": 3}.get(op, 2)
        if len(args) != expected:
            raise ComputeContractError(f"operation {op!r} expects {expected} arguments")
    values = [_evaluate(arg, inputs, budget, depth + 1) for arg in args]
    if op == "if":
        condition = values[0]
        if not condition.valid:
            return _failed(condition.status, *values, kind=values[1].type, unit=values[1].unit)
        if condition.type != "boolean":
            raise ComputeContractError("if condition must be boolean")
        chosen = values[1] if condition.value else values[2]
        return _merge("if", condition, chosen, value=chosen.value, kind=chosen.type, unit=chosen.unit) if chosen.valid else _failed(chosen.status, condition, chosen, kind=chosen.type, unit=chosen.unit)
    failed = _status(*values)
    if failed:
        return _failed(failed, *values)
    if op == "count":
        return _merge(op, *values, value=Decimal(len(values)), kind="number")
    if op in {"sum", "average", "min", "max"}:
        first = values[0]
        if first.type not in {"number", "duration"}:
            raise ComputeContractError(f"{op} requires numeric or duration values")
        if any(value.type != first.type or value.unit != first.unit for value in values[1:]):
            raise ComputeContractError(f"{op} requires matching types and identical units")
        numbers = [value.value for value in values]
        if op == "sum":
            with localcontext() as ctx:
                ctx.prec = 34
                result = sum(numbers, Decimal(0))
        elif op == "average":
            with localcontext() as ctx:
                ctx.prec = 34
                result = sum(numbers, Decimal(0)) / Decimal(len(numbers))
        elif op == "min":
            result = min(numbers)
        else:
            result = max(numbers)
        return _merge(op, *values, value=result, kind=first.type, unit=first.unit)
    if op == "round":
        value, places = values[:2]
        if value.type not in {"number", "duration"}:
            raise ComputeContractError("round expects a numeric or duration value")
        if places.type != "number" or places.unit is not None or places.value != places.value.to_integral_value():
            raise ComputeContractError("round decimal places must be a unitless integer")
        digits = int(places.value)
        if not -100 <= digits <= 100:
            raise ComputeContractError("round decimal places must be between -100 and 100")
        mode = values[2].value if len(values) == 3 and values[2].type == "text" else "half_up"
        if len(values) == 3 and values[2].type != "text":
            raise ComputeContractError("rounding mode must be text")
        if mode not in _ROUNDING_MODES:
            raise ComputeContractError(f"unsupported rounding mode {mode!r}")
        quantum = Decimal(1).scaleb(-digits)
        with localcontext() as ctx:
            ctx.prec = 250
            result = value.value.quantize(quantum, rounding=_ROUNDING_MODES[mode])
        return _merge(op, *values, value=result, kind=value.type, unit=value.unit)
    if op == "ratio":
        left, right = values
        if left.type not in {"number", "duration"} or right.type not in {"number", "duration"}:
            raise ComputeContractError("ratio requires numeric or duration values")
        if left.type != right.type or left.unit != right.unit:
            raise ComputeContractError("ratio operands must have matching types and units")
        if right.value == 0:
            return _failed("invalid", *values)
        with localcontext() as ctx:
            ctx.prec = 34
            result = left.value / right.value
        return _merge(op, *values, value=result, kind="number")
    if op == "percent_change":
        old, new = values
        if old.type not in {"number", "duration"} or old.type != new.type or old.unit != new.unit:
            raise ComputeContractError("percent_change operands must have matching numeric types and units")
        if old.value == 0:
            return _failed("invalid", *values, kind="number", unit="%")
        with localcontext() as ctx:
            ctx.prec = 34
            result = (new.value - old.value) / old.value * Decimal(100)
        return _merge(op, *values, value=result, kind="number", unit="%")
    left, right = values
    if op == "convert":
        if left.type not in {"number", "duration"} or right.type != "text" or left.unit is None:
            raise ComputeContractError("convert expects a numeric value with a unit and a text unit literal")
        target = right.value
        if not isinstance(target, str):
            raise ComputeContractError("target unit must be text")
        return _merge(op, *values, value=_convert(left.value, left.unit, target), kind=left.type, unit=target)
    if op in {"add", "sub"}:
        if left.type not in {"number", "duration"} or right.type not in {"number", "duration"}:
            raise ComputeContractError(f"{op} requires numeric or duration values")
        if left.type != right.type:
            raise ComputeContractError(f"{op} requires matching numeric or duration types")
        if left.unit != right.unit:
            raise ComputeContractError(f"{op} requires identical units; convert explicitly first")
        with localcontext() as ctx:
            ctx.prec = 34
            out = left.value + right.value if op == "add" else left.value - right.value
        return _merge(op, *values, value=out, kind=left.type, unit=left.unit)
    if op in {"mul", "div"}:
        if left.type not in {"number", "duration"} or right.type not in {"number", "duration"}:
            raise ComputeContractError(f"{op} requires numeric values")
        if op == "div" and right.value == 0:
            return _failed("invalid", *values)
        if op == "mul" and left.unit and right.unit:
            raise ComputeContractError("multiplication of two unit-bearing values is unsupported")
        if op == "div" and left.unit and right.unit and left.unit != right.unit:
            raise ComputeContractError("division of differing units is unsupported")
        with localcontext() as ctx:
            ctx.prec = 34
            out = left.value * right.value if op == "mul" else left.value / right.value
        unit = left.unit or (right.unit if op == "mul" else None)
        if op == "div" and left.unit and right.unit:
            unit = None
        return _merge(op, *values, value=out, kind="number" if left.type == right.type == "number" else "duration", unit=unit)
    if op in {"eq", "ne", "lt", "lte", "gt", "gte"}:
        if left.type != right.type:
            raise ComputeContractError("comparison operands must have the same type")
        if left.type in {"number", "duration"} and left.unit != right.unit:
            raise ComputeContractError("comparison requires identical units; convert explicitly first")
        if op not in {"eq", "ne"} and left.type not in {"number", "duration", "date", "datetime"}:
            raise ComputeContractError("ordered comparison requires numeric, date, or datetime values")
        try:
            out = {
                "eq": left.value == right.value, "ne": left.value != right.value,
                "lt": left.value < right.value, "lte": left.value <= right.value,
                "gt": left.value > right.value, "gte": left.value >= right.value,
            }[op]
        except TypeError as exc:
            raise ComputeContractError("comparison values are not compatible") from exc
        return _merge(op, *values, value=out, kind="boolean")
    if op == "date_add_months":
        if left.type != "date" or right.type != "number" or right.value != right.value.to_integral_value():
            raise ComputeContractError("date_add_months expects a date and an integer month count")
        months = int(right.value)
        index = left.value.year * 12 + left.value.month - 1 + months
        year, month0 = divmod(index, 12)
        month = month0 + 1
        day = min(left.value.day, calendar.monthrange(year, month)[1])
        return _merge(op, *values, value=date(year, month, day), kind="date")
    if op == "date_add_days":
        if left.type != "date" or right.type != "number" or right.unit is not None or right.value != right.value.to_integral_value():
            raise ComputeContractError("date_add_days expects a date and a unitless integer day count")
        try:
            result = left.value + timedelta(days=int(right.value))
        except OverflowError as exc:
            raise ComputeContractError("date_add_days exceeds the supported date range") from exc
        return _merge(op, *values, value=result, kind="date")
    if op == "date_diff":
        if left.type != "date" or right.type != "date":
            raise ComputeContractError("date_diff expects two dates")
        return _merge(op, *values, value=Decimal((left.value - right.value).days), kind="duration", unit="day")
    if op == "duration_between":
        if left.type != "datetime" or right.type != "datetime":
            raise ComputeContractError("duration_between expects two datetimes")
        if left.value.tzinfo is None or right.value.tzinfo is None:
            return _failed("ambiguous", *values, kind="duration", unit="s")
        start = left.value.astimezone(timezone.utc) if left.value.tzinfo else left.value
        end = right.value.astimezone(timezone.utc) if right.value.tzinfo else right.value
        delta = end - start
        seconds = (
            Decimal(delta.days * 86400 + delta.seconds)
            + Decimal(delta.microseconds) / Decimal(1_000_000)
        )
        return _merge(op, *values, value=seconds, kind="duration", unit="s")
    if op == "datetime_add_duration":
        if left.type != "datetime" or right.type != "duration" or right.unit not in {"s", "min", "h"}:
            raise ComputeContractError("datetime_add_duration expects a timezone-aware datetime and elapsed duration")
        if left.value.tzinfo is None:
            return _failed("ambiguous", *values, kind="datetime")
        seconds_per_unit = {"s": Decimal(1), "min": Decimal(60), "h": Decimal(3600)}[right.unit]
        micros = right.value * seconds_per_unit * Decimal(1_000_000)
        if micros != micros.to_integral_value():
            raise ComputeContractError("datetime_add_duration supports at most microsecond precision")
        if abs(micros) > Decimal(3_155_760_000_000_000):
            raise ComputeContractError("datetime_add_duration is limited to 100 years")
        instant = left.value.astimezone(timezone.utc)
        try:
            shifted = (instant + timedelta(microseconds=int(micros))).astimezone(left.value.tzinfo)
        except OverflowError as exc:
            raise ComputeContractError("datetime_add_duration exceeds the supported datetime range") from exc
        return _merge(op, *values, value=shifted, kind="datetime")
    raise ComputeContractError(f"unsupported operation {op!r}")


def evaluate(program: dict[str, Any], inputs: dict[str, Any]) -> ComputeResult:
    """Evaluate one versioned AST against named typed values and optional bounds.

    Program form: {"version": "1.0.0", "expr": NODE, "bounds": {"min": 0}}.
    Nodes are {"ref": NAME}, {"value": X, "type": TYPE, "unit": U}, or
    {"op": OP, "args": [...]}. No source strings are parsed or executed.
    """
    if not isinstance(program, dict) or set(program) - {"version", "expr", "bounds"}:
        raise ComputeContractError("program must contain only version, expr, and optional bounds")
    if program.get("version") != COMPUTE_CONTRACT_VERSION:
        raise ComputeContractError(f"unsupported compute version {program.get('version')!r}")
    if "expr" not in program:
        raise ComputeContractError("program is missing expr")
    result = _evaluate(program["expr"], _read_inputs(inputs), _Budget())
    bounds = program.get("bounds")
    if bounds is not None:
        if not isinstance(bounds, dict) or set(bounds) - {"min", "max", "min_exclusive", "max_exclusive"}:
            raise ComputeContractError("bounds may contain min, max, min_exclusive, and max_exclusive")
        if result.valid:
            if result.type not in {"number", "duration"}:
                raise ComputeContractError("bounds apply only to numeric or duration results")
            too_low = "min" in bounds and result.value < _decimal(bounds["min"])
            too_high = "max" in bounds and result.value > _decimal(bounds["max"])
            too_low |= "min_exclusive" in bounds and result.value <= _decimal(bounds["min_exclusive"])
            too_high |= "max_exclusive" in bounds and result.value >= _decimal(bounds["max_exclusive"])
            if too_low or too_high:
                result = _Value(result.value, result.type, "out_of_bounds", result.unit, result.evidence, result.provenance + ({"bounds": bounds},))
    return ComputeResult(
        result.value, result.type, result.status, result.valid, result.unit,
        result.evidence, result.provenance,
    )
