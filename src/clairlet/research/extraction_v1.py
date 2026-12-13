"""Version 1 of the natural-document pilot scoring and evidence contract."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from datetime import date, time
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from clairlet.schemas.canonical import FieldType, SourceSpan, ValueStatus

VERSION = "1.0.0"
SUPPORTED = frozenset(FieldType) - {
    FieldType.DATETIME, FieldType.COMPUTE, FieldType.ESTIMATE, FieldType.FORECAST
}
OBSERVABLE = {ValueStatus.PRESENT, ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL,
              ValueStatus.EMPTY, ValueStatus.AMBIGUOUS}
_MAGNITUDES = {
    "thousand": 3, "million": 6, "billion": 9,
    "mil": 3, "milhão": 6, "milhões": 6, "mil milhões": 9,
}
_CLOCK = re.compile(r"[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,6})?)?(?:Z|[+-][0-9]{2}:[0-9]{2})?")
_PERIOD = re.compile(
    r"P(?:(?P<Y>[0-9]+)Y)?(?:(?P<M>[0-9]+)M)?(?:(?P<W>[0-9]+)W)?(?:(?P<D>[0-9]+)D)?"
    r"(?:T(?:(?P<h>[0-9]+)H)?(?:(?P<m>[0-9]+)M)?(?:(?P<s>[0-9]+(?:\.[0-9]+)?)S)?)?"
)


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: FieldType
    text_mode: Literal["exact", "semantic", "title"] = "exact"
    equivalents: dict[str, str] = Field(default_factory=dict)
    number_form: Literal["exact", "approximate", "range", "min", "over", "max", "under"] = "exact"
    unit: str | None = None
    locale: Literal["en", "pt"] = "en"
    duration_kind: Literal["elapsed", "calendar", "age"] = "calendar"
    offset_required: bool = False
    enum: list[str] = Field(default_factory=list)
    enum_rubric: str = ""
    comparison: Literal["stated", "equal", "less", "greater", "all", "any"] = "stated"
    ordered: bool = True
    duplicates: Literal["preserve", "distinct"] = "preserve"
    items: Rules | None = None
    properties: dict[str, Rules] = Field(default_factory=dict)
    # A null nested member is explicit null and needs its own evidence.
    nullable: bool = False


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: ValueStatus
    value: Any = None
    # Paths use RFC 6901 JSON Pointer. "" means root.
    evidence: dict[str, list[SourceSpan]] = Field(default_factory=dict)
    operands: list[bool | int | float | str] = Field(default_factory=list)
    rationale: str = ""


def _text(value: Any) -> str:
    if type(value) is not str or not value:
        raise ValueError("Expected nonempty text")
    return unicodedata.normalize("NFC", value)


def _number(value: Any, locale: str) -> Decimal:
    """Parse explicit decimal/magnitude literals. No guessing separator, currency or scale."""
    if type(value) in (int, float, Decimal):
        result = Decimal(str(value))
    else:
        literal = _text(value).strip().lower()
        match = re.fullmatch(r"([+-]?[0-9][0-9.,]*)(?: ([a-zà-ú ]+))?", literal)
        if not match:
            raise ValueError("Expected a decimal literal with an optional magnitude word")
        number, word = match.groups()
        if word is not None and word not in _MAGNITUDES:
            raise ValueError("Unknown magnitude word")
        group, point = (",", ".") if locale == "en" else (".", ",")
        grouped = rf"[0-9]{{1,3}}(?:{re.escape(group)}[0-9]{{3}})+"
        if not re.fullmatch(rf"[+-]?(?:[0-9]+|{grouped})(?:{re.escape(point)}[0-9]+)?", number):
            raise ValueError("Invalid grouping for declared locale")
        parsed = Decimal(number.replace(group, "").replace(point, "."))
        sign, digits, exponent = parsed.as_tuple()
        result = Decimal((sign, digits, exponent + _MAGNITUDES.get(word, 0)))
    if not result.is_finite():
        raise ValueError("Numeric value must be finite")
    return result


def _quantity(rules: Rules, value: Any) -> Any:
    form = rules.number_form
    if isinstance(value, dict):
        keys = {"lower", "upper"} if form == "range" else {"amount"}
        if set(value) != {"form", "unit"} | keys or value["form"] != form or value["unit"] != rules.unit:
            raise ValueError("Quantity form, unit or members do not match the field contract")
        if form == "range":
            bounds = tuple(_number(value[key], rules.locale) for key in ("lower", "upper"))
            if bounds[0] > bounds[1]:
                raise ValueError("Reversed range")
            return bounds
        return _number(value["amount"], rules.locale)
    if rules.unit is not None or form != "exact":
        raise ValueError("Unit-bearing and qualified quantities require explicit form and unit")
    return _number(value, rules.locale)


def _duration(rules: Rules, value: Any) -> Any:
    literal = _text(value)
    match = _PERIOD.fullmatch(literal)
    if not match or not any(match.groups()) or literal.endswith("T"):
        raise ValueError("Expected a complete ISO duration")
    years, months, weeks, days, hours, minutes, seconds = (Decimal(v or 0) for v in match.groups())
    if rules.duration_kind == "elapsed":
        if match["Y"] or match["M"]:
            raise ValueError("Calendar months or years require an anchor")
        return ((((weeks * 7 + days) * 24 + hours) * 60 + minutes) * 60 + seconds)
    if rules.duration_kind == "age" and any((weeks, days, hours, minutes, seconds)):
        raise ValueError("Age contract uses completed years and optional months")
    return years, months, weeks, days, hours, minutes, seconds


def _clock(rules: Rules, value: Any) -> tuple[time, Any]:
    value = _text(value)
    if not _CLOCK.fullmatch(value) or value.endswith("-00:00"):
        raise ValueError("Expected a local ISO time or a time with a known offset")
    if re.search(r"[+-](?:2[4-9]|[3-9][0-9]):[0-9]{2}$|[+-][0-9]{2}:[6-9][0-9]$", value):
        raise ValueError("Invalid UTC offset")
    parsed = time.fromisoformat(value)
    offset = parsed.utcoffset()
    if rules.offset_required and offset is None:
        raise ValueError("A known offset is required")
    # Keep local clock and offset separate. Equal instants can have different wall-clock times.
    return parsed.replace(tzinfo=None), offset


def normalized(rules: Rules, value: Any) -> Any:
    """Return a comparable typed value. Reject representations outside the locked field rules."""
    kind = rules.type
    if kind not in SUPPORTED:
        raise ValueError(f"{kind.value} has no independent v1 value score")
    if value is None and rules.nullable:
        return None
    if kind == FieldType.TEXT:
        literal = _text(value)
        return rules.equivalents.get(literal, literal) if rules.text_mode == "semantic" else literal
    if kind == FieldType.NUMBER:
        return _quantity(rules, value)
    if kind == FieldType.DURATION:
        return _duration(rules, value)
    if kind == FieldType.DATE:
        literal = _text(value)
        if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", literal):
            raise ValueError("Expected a complete Gregorian ISO date")
        return date.fromisoformat(literal)
    if kind == FieldType.TIME:
        return _clock(rules, value)
    if kind == FieldType.BOOLEAN:
        if type(value) is not bool:
            raise ValueError("Expected a JSON Boolean")
        return value
    if kind == FieldType.ENUM:
        if not rules.enum_rubric.strip() or type(value) is not str or value not in rules.enum:
            raise ValueError("Enum requires a locked rubric and a declared value")
        return value
    if kind == FieldType.OBJECT:
        if type(value) is not dict or set(value) != set(rules.properties):
            raise ValueError("Expected an object with exactly the declared keys")
        return tuple((key, normalized(rules.properties[key], value[key])) for key in sorted(value))
    if type(value) is not list or rules.items is None:
        raise ValueError("Expected a list with item rules")
    items = tuple(normalized(rules.items, item) for item in value)
    if rules.duplicates == "distinct" and len(set(items)) != len(items):
        raise ValueError("Expected distinct list items")
    return items if rules.ordered else frozenset(Counter(items).items())


def _leaves(rules: Rules, value: Any, path: str = "") -> set[str]:
    if rules.type == FieldType.OBJECT and value:
        return {
            leaf for key, child in value.items()
            for leaf in _leaves(rules.properties[key], child, f"{path}/{key.replace('~', '~0').replace('/', '~1')}")
        }
    if rules.type == FieldType.LIST and value and rules.items is not None:
        return {leaf for i, child in enumerate(value) for leaf in _leaves(rules.items, child, f"{path}/{i}")}
    return {path}

def _comparison(rules: Rules, label: Annotation) -> set[str]:
    op = rules.comparison
    args = label.operands
    if op in {"equal", "less", "greater"} and len(args) == 2:
        left, right = (_number(arg, rules.locale) for arg in args)
        result = {"equal": left == right, "less": left < right, "greater": left > right}[op]
    elif op in {"all", "any"} and len(args) >= 2 and all(type(arg) is bool for arg in args):
        result = all(args) if op == "all" else any(args)
    else:
        raise ValueError("Comparison operands do not satisfy the locked operator")
    if result is not label.value:
        raise ValueError("Comparison contradicts its operands")
    return {f"/operands/{i}" for i in range(len(args))}


def validate_annotation(document: str, rules: Rules, label: Annotation) -> None:
    """Validate shape and grounding metadata. Source entailment still requires review."""
    if rules.type not in SUPPORTED or label.status not in OBSERVABLE or not label.rationale.strip():
        raise ValueError("Expected an in-scope observability state and a rationale")
    if label.status == ValueStatus.PRESENT:
        if label.value is None or label.value in ("", [], {}):
            raise ValueError("Present requires a nonempty value")
        normalized(rules, label.value)
        required = _leaves(rules, label.value)
        if rules.type == FieldType.BOOLEAN and rules.comparison != "stated":
            required = _comparison(rules, label)
    elif label.status == ValueStatus.EMPTY:
        allowed = {FieldType.TEXT: str, FieldType.LIST: list, FieldType.OBJECT: dict}
        if type(label.value) is not allowed.get(rules.type) or label.value:
            raise ValueError("Empty requires an explicitly observed empty value of the declared type")
        required = {""}
    else:
        if label.value is not None:
            raise ValueError("Missing, explicit null and ambiguous all carry null")
        required = set() if label.status == ValueStatus.MISSING else {""}
    if set(label.evidence) != required:
        raise ValueError("Evidence must cover the required value or operand paths")
    if label.operands and not (label.status == ValueStatus.PRESENT and
                               rules.type == FieldType.BOOLEAN and rules.comparison != "stated"):
        raise ValueError("Unexpected operands")
    _check_evidence_offsets(document, label.evidence)


def _check_evidence_offsets(document: str, evidence: dict[str, list[SourceSpan]]) -> None:
    for spans in evidence.values():
        if not spans or any(
            span.page is not None or span.media_index is not None or
            not (0 <= span.start < span.end <= len(document)) or
            document[span.start:span.end] != span.text or not span.text.strip()
            for span in spans
        ):
            raise ValueError("Evidence must match nonempty source text at its code-point offsets")


def _exact(gold: Any, predicted: Any) -> bool:
    if type(gold) is not type(predicted):
        return False
    if isinstance(gold, list):
        return len(gold) == len(predicted) and all(_exact(g, p) for g, p in zip(gold, predicted))
    if isinstance(gold, dict):
        return gold.keys() == predicted.keys() and all(_exact(gold[k], predicted[k]) for k in gold)
    return gold == predicted


def score_value(rules: Rules, gold: Annotation, predicted: Annotation) -> tuple[bool, bool]:
    """Strict and contract-equivalent correctness. Unsupported requests remain all-requested misses."""
    if (rules.type not in SUPPORTED or gold.status not in OBSERVABLE or
            gold.status != predicted.status):
        return False, False
    if gold.status != ValueStatus.PRESENT:
        exact = _exact(gold.value, predicted.value)
        return exact, exact
    try:
        equal = normalized(rules, gold.value) == normalized(rules, predicted.value)
    except (ValueError, ArithmeticError, TypeError):
        return False, False
    return equal and _exact(gold.value, predicted.value), equal


def score_evidence(document: str, gold: Annotation, predicted: Annotation, rules: Rules) -> tuple[bool, bool]:
    """Score exact cited offsets and joint equivalent-value/exact-evidence on evidenced targets."""
    if not gold.evidence:
        raise ValueError("Evidence score is undefined without gold evidence")
    try:
        _check_evidence_offsets(document, predicted.evidence)
    except ValueError:
        return False, False
    def signature(label: Annotation) -> dict[str, Counter]:
        return {
            path: Counter((span.start, span.end) for span in spans)
            for path, spans in label.evidence.items()
        }

    exact = signature(gold) == signature(predicted)
    return exact, exact and score_value(rules, gold, predicted)[1]
