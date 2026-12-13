"""A bounded, non-executable language for neural computational plans.

Plans contain only allowlisted operation calls and literals. Literal operands
must be found in the source text before a plan is compiled into Clairlet's
versioned deterministic compute AST.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

from clairlet.compute import COMPUTE_CONTRACT_VERSION, ComputeContractError, evaluate

_TOKEN = re.compile(
    r"\s*(?:(?P<date>\d{4}-\d{2}-\d{2})|"
    r"(?P<number>[+-]?(?:\d+(?:\.\d+)?|\.\d+))|"
    r"(?P<name>[A-Za-z%°][A-Za-z0-9_%°./-]*)|(?P<punct>[(),]))"
)
_SOURCE_NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?!\w)")
_SOURCE_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
_OPS = {
    "ADD": "add", "SUB": "sub", "MUL": "mul", "MULT": "mul", "DIV": "div",
    "RATIO": "ratio", "PCT_CHANGE": "percent_change", "SUM": "sum",
    "AVG": "average", "MIN": "min", "MAX": "max", "EQ": "eq", "NE": "ne",
    "LT": "lt", "LTE": "lte", "GT": "gt", "GTE": "gte",
    "ADD_DAYS": "date_add_days", "SUB_DAYS": "date_sub_days",
    "ADD_MONTHS": "date_add_months", "SUB_MONTHS": "date_sub_months",
    "DATE_DIFF": "date_diff",
}
_MAX_TEXT = 512
_MAX_TOKENS = 64
_MAX_NODES = 32
_MAX_DEPTH = 6


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str


@dataclass(frozen=True)
class _Atom:
    kind: str
    value: str


@dataclass(frozen=True)
class _Quantity:
    value: str
    unit: str


@dataclass(frozen=True)
class _Call:
    name: str
    args: tuple[Any, ...]


def _lex(text: str) -> list[_Token]:
    if not isinstance(text, str) or not text.strip() or len(text) > _MAX_TEXT:
        raise ComputeContractError("compact instruction must be non-empty text under 512 characters")
    tokens: list[_Token] = []
    position = 0
    while position < len(text):
        if text[position:].isspace():
            break
        match = _TOKEN.match(text, position)
        if match is None:
            raise ComputeContractError(f"unsupported compact-language character at offset {position}")
        kind = next(key for key, value in match.groupdict().items() if value is not None)
        tokens.append(_Token(kind, match.group(kind)))
        if len(tokens) > _MAX_TOKENS:
            raise ComputeContractError("compact instruction exceeds the token limit")
        position = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.index = 0
        self.nodes = 0

    def _peek(self, value: str | None = None) -> bool:
        return self.index < len(self.tokens) and (
            value is None or self.tokens[self.index].value == value
        )

    def _take(self) -> _Token:
        if not self._peek():
            raise ComputeContractError("unexpected end of compact instruction")
        token = self.tokens[self.index]
        self.index += 1
        return token

    def expression(self, depth: int = 0) -> Any:
        if depth > _MAX_DEPTH:
            raise ComputeContractError("compact instruction exceeds the nesting limit")
        token = self._take()
        self.nodes += 1
        if self.nodes > _MAX_NODES:
            raise ComputeContractError("compact instruction exceeds the operation limit")
        if token.kind in {"number", "date"}:
            if token.kind == "number" and self._peek() and self.tokens[self.index].kind == "name":
                return _Quantity(token.value, self._take().value)
            return _Atom(token.kind, token.value)
        if token.kind != "name":
            raise ComputeContractError("expected a literal or allowlisted operation")
        name = token.value.upper()
        if not self._peek("("):
            return _Atom("name", token.value)
        self._take()
        args: list[Any] = []
        if not self._peek(")"):
            while True:
                args.append(self.expression(depth + 1))
                if self._peek(")"):
                    break
                if not self._peek(","):
                    raise ComputeContractError("expected ',' or ')' in compact operation")
                self._take()
                if self._peek(")"):
                    raise ComputeContractError("trailing commas are not allowed")
        self._take()
        return _Call(name, tuple(args))


def parse_compact_instruction(text: str) -> Any:
    """Parse one literal, bounded operation call, MISSING, or AMBIGUOUS state."""
    tokens = _lex(text)
    if len(tokens) == 1 and tokens[0].kind == "name" and tokens[0].value.upper() in {
        "MISSING", "AMBIGUOUS"
    }:
        return _Atom(tokens[0].value.lower(), tokens[0].value.lower())
    parser = _Parser(tokens)
    result = parser.expression()
    if parser.index != len(tokens):
        raise ComputeContractError("unexpected trailing compact instruction content")
    return result


def _number_candidates(state: str) -> list[tuple[int, int, str, Decimal]]:
    date_spans = [match.span() for match in _SOURCE_DATE.finditer(state)]
    values = []
    for match in _SOURCE_NUMBER.finditer(state):
        start, end = match.span()
        if any(start >= date_start and end <= date_end for date_start, date_end in date_spans):
            continue
        try:
            parsed = Decimal(match.group())
        except InvalidOperation:
            continue
        if parsed.is_finite():
            values.append((start, end, match.group(), parsed))
    return values


def _unit_in_window(state: str, start: int, end: int, unit: str) -> tuple[int, int] | None:
    left = max(0, start - 24)
    right = min(len(state), end + 24)
    window = state[left:right]
    pattern = re.compile(rf"(?<![\w]){re.escape(unit)}(?![\w])", re.IGNORECASE)
    match = pattern.search(window)
    return (left + match.start(), left + match.end()) if match else None


def _ground_number(
    atom: _Atom | _Quantity,
    *,
    state: str,
    default_unit: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    value = atom.value
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ComputeContractError("numeric literal must be a plain decimal") from exc
    if not number.is_finite():
        raise ComputeContractError("numeric literal must be finite")
    unit = atom.unit if isinstance(atom, _Quantity) else default_unit
    for start, end, surface, observed in _number_candidates(state):
        if observed != number:
            continue
        evidence_end = end
        if unit:
            unit_span = _unit_in_window(state, start, end, unit)
            if unit_span is None:
                continue
            evidence_end = max(evidence_end, unit_span[1])
        literal: dict[str, Any] = {"value": format(number, "f"), "type": "number"}
        if unit:
            literal["unit"] = unit
        return literal, [{"source": "state", "start": start, "end": evidence_end, "text": state[start:evidence_end]}]
    raise ComputeContractError(f"numeric literal {value!r} with unit {unit!r} is not grounded in the source")


def _ground_date(atom: _Atom, state: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if atom.kind != "date":
        raise ComputeContractError("date operation requires an ISO date literal")
    try:
        date.fromisoformat(atom.value)
    except ValueError as exc:
        raise ComputeContractError("date literal is not a valid ISO date") from exc
    match = re.search(rf"(?<!\d){re.escape(atom.value)}(?!\d)", state)
    if not match:
        raise ComputeContractError(f"date literal {atom.value!r} is not grounded in the source")
    return {"value": atom.value, "type": "date"}, [
        {"source": "state", "start": match.start(), "end": match.end(), "text": match.group()}
    ]


def _unit_atom(node: Any) -> str:
    if not isinstance(node, _Atom) or node.kind != "name":
        raise ComputeContractError("unit arguments must be compact unit identifiers")
    if not re.fullmatch(r"[A-Za-z%°][A-Za-z0-9_%°./-]*", node.value):
        raise ComputeContractError("invalid unit identifier")
    return node.value


def _compile_node(
    node: Any,
    *,
    state: str,
    expected_unit: str | None,
    depth: int = 0,
) -> tuple[dict[str, Any], str, str | None, list[dict[str, Any]]]:
    if depth > _MAX_DEPTH:
        raise ComputeContractError("compact instruction exceeds the compilation depth limit")
    if isinstance(node, _Atom) and node.kind == "number" or isinstance(node, _Quantity):
        literal, evidence = _ground_number(node, state=state, default_unit=expected_unit)
        return literal, "number", literal.get("unit"), evidence
    if isinstance(node, _Atom) and node.kind == "date":
        literal, evidence = _ground_date(node, state)
        return literal, "date", None, evidence
    if not isinstance(node, _Call):
        raise ComputeContractError("expected a supported computational operation")

    name = node.name
    if name == "CONVERT":
        if len(node.args) == 2 and isinstance(node.args[0], _Quantity):
            quantity = node.args[0]
            number_node = _Atom("number", quantity.value)
            source_unit = quantity.unit
            target_unit = _unit_atom(node.args[1])
        elif len(node.args) == 3:
            number_node = node.args[0]
            source_unit = _unit_atom(node.args[1])
            target_unit = _unit_atom(node.args[2])
        else:
            raise ComputeContractError("CONVERT syntax is CONVERT(value+source_unit,target_unit) or CONVERT(value,source_unit,target_unit)")
        if not isinstance(number_node, _Atom) or number_node.kind != "number":
            raise ComputeContractError("CONVERT requires a numeric source value")
        if expected_unit is not None and target_unit.casefold() != expected_unit.casefold():
            raise ComputeContractError("CONVERT target unit differs from the requested result unit")
        number_lit, evidence = _ground_number(
            _Quantity(number_node.value, source_unit), state=state
        )
        # The target is caller-selected or must also appear in the source.
        if expected_unit is None and not re.search(
            rf"(?<![\w]){re.escape(target_unit)}(?![\w])", state, re.IGNORECASE
        ):
            raise ComputeContractError("CONVERT target unit must be requested or source-grounded")
        program = {
            "op": "convert",
            "args": [number_lit, {"value": target_unit, "type": "text"}],
        }
        return program, "number", target_unit, evidence

    try:
        operation = _OPS[name]
    except KeyError as exc:
        raise ComputeContractError(f"unsupported compact operation {name!r}") from exc
    subtract_date_offset = name in {"SUB_DAYS", "SUB_MONTHS"}
    if subtract_date_offset:
        operation = "date_add_days" if name == "SUB_DAYS" else "date_add_months"
    if operation in {"sum", "average", "min", "max"}:
        if not 1 <= len(node.args) <= 16:
            raise ComputeContractError(f"{name} requires between 1 and 16 numeric arguments")
    elif len(node.args) != 2:
        raise ComputeContractError(f"{name} requires exactly two arguments")

    children = []
    kinds = []
    units = []
    evidence: list[dict[str, Any]] = []
    child_default_unit = expected_unit if operation in {
        "add", "sub", "sum", "average", "min", "max", "percent_change"
    } and operation != "percent_change" else None
    if operation.startswith("date_"):
        child_default_unit = None
    for child in node.args:
        compiled, kind, unit, spans = _compile_node(
            child, state=state, expected_unit=child_default_unit, depth=depth + 1
        )
        children.append(compiled)
        kinds.append(kind)
        units.append(unit)
        evidence.extend(spans)
    if subtract_date_offset:
        zero = {"value": "0", "type": "number"}
        children[1] = {"op": "sub", "args": [zero, children[1]]}
    if operation.startswith("date_"):
        if operation in {"date_add_days", "date_add_months"}:
            if kinds != ["date", "number"]:
                raise ComputeContractError(f"{name} requires a date and numeric offset")
        elif operation == "date_diff":
            if kinds != ["date", "date"]:
                raise ComputeContractError("DATE_DIFF requires two dates")
        elif operation in {"date_sub_days", "date_sub_months"}:
            if kinds != ["date", "number"]:
                raise ComputeContractError(f"{name} requires a date and numeric offset")
    elif operation in {"gt", "gte", "lt", "lte", "eq", "ne"}:
        if kinds != ["number", "number"]:
            raise ComputeContractError(f"{name} requires two numeric operands")
        if units[0] != units[1]:
            raise ComputeContractError(f"{name} operands must have matching units")
    else:
        if any(kind != "number" for kind in kinds):
            raise ComputeContractError(f"{name} requires numeric operands")
        if operation not in {"mul", "div", "ratio"} and len(set(units)) > 1:
            raise ComputeContractError(f"{name} operands must have matching units")
    if operation in {"gt", "gte", "lt", "lte", "eq", "ne"}:
        result_type = "boolean"
    elif operation == "date_diff":
        result_type = "duration"
    elif operation in {"date_add_days", "date_add_months"}:
        result_type = "date"
    else:
        result_type = "number"
    if operation in {"percent_change", "ratio"}:
        result_unit = "%" if operation == "percent_change" else None
    elif operation in {"date_diff"}:
        result_unit = "day"
    elif operation in {"add", "sub", "sum", "average", "min", "max"}:
        result_unit = units[0] if units else expected_unit
    elif operation in {"mul", "div"}:
        result_unit = expected_unit or units[0] or units[1]
    else:
        result_unit = None
    if expected_unit is not None and result_type == "number" and result_unit != expected_unit:
        raise ComputeContractError("compact operation result unit differs from the requested unit")
    return {"op": operation, "args": children}, result_type, result_unit, evidence


def compile_compact_instruction(
    instruction: str,
    *,
    state: str,
    result_type: str,
    result_unit: str | None = None,
) -> dict[str, Any]:
    """Validate, ground, compile, and execute one compact instruction."""
    parsed = parse_compact_instruction(instruction)
    if isinstance(parsed, _Atom) and parsed.kind in {"missing", "ambiguous"}:
        return {
            "mode": parsed.kind,
            "value": None,
            "type": result_type,
            "valid": False,
            "evidence": [],
            "provenance": [{"mode": parsed.kind}],
        }
    if isinstance(parsed, _Call) and parsed.name == "DIRECT":
        if len(parsed.args) != 1:
            raise ComputeContractError("DIRECT requires exactly one literal")
        atom = parsed.args[0]
        if result_type == "number":
            literal, evidence = _ground_number(atom, state=state, default_unit=result_unit)
        elif result_type == "boolean":
            if not isinstance(atom, _Atom) or atom.kind != "name" or atom.value.casefold() not in {"true", "false"}:
                raise ComputeContractError("DIRECT boolean syntax requires a grounded true or false literal")
            match = re.search(rf"(?<!\w){atom.value}(?!\w)", state, re.IGNORECASE)
            if match is None:
                raise ComputeContractError("boolean literal is not grounded in the source")
            literal = {"value": atom.value.casefold() == "true", "type": "boolean"}
            evidence = [{"source": "state", "start": match.start(), "end": match.end(), "text": match.group()}]
        elif result_type == "date" and isinstance(atom, _Atom):
            literal, evidence = _ground_date(atom, state)
        else:
            raise ComputeContractError("DIRECT currently supports grounded number, boolean literal, or ISO date results")
        return {
            "mode": "direct", "value": literal["value"], "type": result_type,
            "unit": literal.get("unit", result_unit), "valid": True,
            "evidence": evidence, "provenance": [{"mode": "direct"}],
        }
    expression, inferred_type, inferred_unit, evidence = _compile_node(
        parsed, state=state, expected_unit=result_unit
    )
    if inferred_type != result_type:
        raise ComputeContractError(
            f"compact operation returns {inferred_type}, requested {result_type}"
        )
    if result_unit is not None and inferred_unit != result_unit:
        raise ComputeContractError(
            f"compact operation returns unit {inferred_unit!r}, requested {result_unit!r}"
        )
    program = {"version": COMPUTE_CONTRACT_VERSION, "expr": expression}
    result = evaluate(program, {})
    return {
        "mode": "compute",
        "operation": expression.get("op"),
        "program": program,
        "value": result.as_dict()["value"],
        "type": result.type,
        "unit": result.unit,
        "valid": result.valid,
        "evidence": evidence,
        "provenance": list(result.provenance),
    }
