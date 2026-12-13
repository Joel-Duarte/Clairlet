"""Versioned scoped duration extraction, normalization, derived-interval solver, and comparator.

Supports:
- Canonical numeric duration contracts (e.g., integer days, decimal hours) with explicit
  rounding conventions (`exact`, `floor`, `ceil`, `round`).
- ISO 8601 duration strings (`PnYnMnDTnHnMnS`, `PnW`, exact zero `PT0S`) using exact
  Decimal arithmetic.
- Strict separation between elapsed time (`H`, `M` after `T`, `S`) and calendar quantities
  (`Y`, `M` before `T`, `W`, `D`): never equates 1 calendar month/year to a fixed number
  of days or seconds without an explicit anchor and calendar rule.
- Multilingual units, number words, decimal commas, compound expressions, relative
  interval expressions, and explicit rejection of approximate ranges / ambiguous bare units.
- Derived intervals between verified timestamps (UTC offsets + IANA `ZoneInfo` DST rules),
  rejecting end-before-start and missing-timezone mismatches as ambiguous.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from clairlet.runtime.list_extractor import _resolve_scope_segments
from clairlet.schemas.canonical import CanonicalRecord, FieldSpec

DURATION_CONTRACT_VERSION = "1.0"

# Strict ISO 8601 duration grammar pattern (at least one component, valid order, T before time)
_ISO_DURATION_NUMBER = r"\d+(?:\.\d+)?"
_ISO_DURATION_TIME = (
    rf"(?:{_ISO_DURATION_NUMBER}H(?:{_ISO_DURATION_NUMBER}M)?(?:{_ISO_DURATION_NUMBER}S)?|"
    rf"{_ISO_DURATION_NUMBER}M(?:{_ISO_DURATION_NUMBER}S)?|{_ISO_DURATION_NUMBER}S)"
)
_ISO_DURATION_DATE = (
    rf"(?:{_ISO_DURATION_NUMBER}Y(?:{_ISO_DURATION_NUMBER}M)?(?:{_ISO_DURATION_NUMBER}D)?|"
    rf"{_ISO_DURATION_NUMBER}M(?:{_ISO_DURATION_NUMBER}D)?|{_ISO_DURATION_NUMBER}D)"
)
ISO_DURATION_PATTERN = (
    rf"^P(?:{_ISO_DURATION_NUMBER}W|"
    rf"{_ISO_DURATION_DATE}(?:T{_ISO_DURATION_TIME})?|"
    rf"T{_ISO_DURATION_TIME})$"
)
_ISO_DURATION_PARSE_RE = re.compile(
    r"^P(?:(?P<weeks>\d+(?:\.\d+)?)W|"
    r"(?:(?P<years>\d+(?:\.\d+)?)Y)?(?:(?P<months>\d+(?:\.\d+)?)M)?(?:(?P<days>\d+(?:\.\d+)?)D)?"
    r"(?:T(?:(?P<hours>\d+(?:\.\d+)?)H)?(?:(?P<minutes>\d+(?:\.\d+)?)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?)$"
)

_NUMBER_WORDS: dict[str, int] = {
    # English
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "twenty-four": 24, "thirty": 30,
    "forty": 40, "forty-five": 45, "forty-eight": 48, "fifty": 50, "sixty": 60,
    "ninety": 90,
    # Spanish / Portuguese / Italian / French / German / Dutch common words
    "cero": 0, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "catorce": 14, "treinta": 30,
    "um": 1, "uma": 1, "dois": 2, "duas": 2, "três": 3, "quatro": 4, "sete": 7, "dez": 10,
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "sept": 7, "huit": 8, "dix": 10, "quinze": 15,
    "null": 0, "ein": 1, "eine": 1, "einen": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "sechs": 6, "sieben": 7, "zehn": 10, "vierzehn": 14, "dreißig": 30,
    "due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sette": 7, "dieci": 10,
    "een": 1, "twee": 2, "drie": 3, "vijf": 5, "tien": 10,
}

# Unit lexicon mapping surface unit tokens -> canonical unit key
# Deliberately excludes bare ambiguous "m" (meters vs minutes vs months)!
_UNIT_ALIASES: dict[str, str] = {
    # Seconds
    "second": "seconds", "seconds": "seconds", "sec": "seconds", "secs": "seconds", "s": "seconds",
    "sekunde": "seconds", "sekunden": "seconds", "seconde": "seconds", "secondes": "seconds",
    "segundo": "seconds", "segundos": "seconds", "secondo": "seconds", "secondi": "seconds",
    "sekunda": "seconds", "sekund": "seconds", "秒": "seconds", "초": "seconds",
    # Minutes
    "minute": "minutes", "minutes": "minutes", "min": "minutes", "mins": "minutes",
    "minuten": "minutes", "minuto": "minutes", "minutos": "minutes", "minuti": "minutes",
    "minuta": "minutes", "minut": "minutes", "minuty": "minutes", "minuut": "minutes",
    "分钟": "minutes", "分": "minutes", "분": "minutes",
    # Hours
    "hour": "hours", "hours": "hours", "hr": "hours", "hrs": "hours", "h": "hours",
    "stunde": "hours", "stunden": "hours", "heure": "hours", "heures": "hours",
    "hora": "hours", "horas": "hours", "ora": "hours", "ore": "hours",
    "godzina": "hours", "godziny": "hours", "godzin": "hours", "uur": "hours", "uren": "hours",
    "小时": "hours", "時間": "hours", "시간": "hours",
    # Days
    "day": "days", "days": "days", "d": "days",
    "tag": "days", "tage": "days", "tagen": "days", "jour": "days", "jours": "days",
    "día": "days", "días": "days", "dia": "days", "dias": "days",
    "giorno": "days", "giorni": "days", "dzień": "days", "dni": "days",
    "dag": "days", "dagen": "days", "天": "days", "日": "days", "일": "days",
    # Weeks
    "week": "weeks", "weeks": "weeks", "wk": "weeks", "wks": "weeks",
    "woche": "weeks", "wochen": "weeks", "semaine": "weeks", "semaines": "weeks",
    "semana": "weeks", "semanas": "weeks", "settimana": "weeks", "settimane": "weeks",
    "tydzień": "weeks", "tygodnie": "weeks", "tygodni": "weeks", "weken": "weeks",
    "周": "weeks", "星期": "weeks", "週間": "weeks", "주": "weeks",
    # Months
    "month": "months", "months": "months", "mo": "months", "mos": "months",
    "monat": "months", "monate": "months", "monaten": "months", "mois": "months",
    "mes": "months", "meses": "months", "mês": "months", "mese": "months", "mesi": "months",
    "miesiąc": "months", "miesiące": "months", "miesięcy": "months", "maand": "months", "maanden": "months",
    "个月": "months", "か月": "months", "ヶ月": "months", "개월": "months",
    # Years
    "year": "years", "years": "years", "yr": "years", "yrs": "years",
    "jahr": "years", "jahre": "years", "jahren": "years", "an": "years", "ans": "years",
    "année": "years", "années": "years", "año": "years", "años": "years",
    "ano": "years", "anos": "years", "anno": "years", "anni": "years",
    "rok": "years", "lata": "years", "lat": "years", "jaar": "years", "jaren": "years",
    "年": "years", "년": "years",
}

_ELAPSED_UNITS = frozenset({"seconds", "minutes", "hours"})
_CALENDAR_UNITS = frozenset({"days", "weeks", "months", "years"})

_APPROX_OR_RANGE_RE = re.compile(
    r"(?:\b(?:approx(?:imately)?|about|around|roughly|circa|nearly|almost|"
    r"at\s+least|at\s+most|up\s+to|more\s+than|less\s+than|between|circa|ungefähr|etwa|environ|aproximadamente|circa)\b|"
    r"~|\b\d+(?:[.,]\d+)?\s*(?:-|–|—|to|bis|à|a)\s*\d+(?:[.,]\d+)?\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|minuti|ore|giorni|tage|stunden|jours|heures|dias|horas))",
    re.IGNORECASE,
)

_BUSINESS_DAYS_RE = re.compile(
    r"\b(?:business|working|work)\s+days?\b|\b(?:werktage?n?|jours?\s+ouvr[ée]s?|d[ií]as?\s+h[aá]biles?)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_BARE_M_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:[.,]\d+)?\s*m(?![A-Za-z0-9_])")

# Build sorted alternation of unit tokens (longest first so "months" matches before "mo", "days" before "d")
_SORTED_UNITS = sorted(_UNIT_ALIASES.keys(), key=len, reverse=True)
_ASCII_UNITS = [u for u in _SORTED_UNITS if u.isascii() and len(u) > 1]
_SHORT_ASCII_UNITS = [u for u in _SORTED_UNITS if u.isascii() and len(u) == 1]
_CJK_UNITS = [u for u in _SORTED_UNITS if not u.isascii()]

_WORD_NUM_ALT = "|".join(re.escape(w) for w in sorted(_NUMBER_WORDS.keys(), key=len, reverse=True))
_QTY_PATTERN = rf"(?:\d+(?:[.,]\d+)?|\b(?:{_WORD_NUM_ALT})\b)"

_UNIT_PATTERN = (
    r"(?:"
    + "|".join(re.escape(u) for u in _ASCII_UNITS)
    + r")\b|"
    + r"(?:"
    + "|".join(re.escape(u) for u in _CJK_UNITS)
    + r")"
)

_SINGLE_TERM_RE = re.compile(
    rf"(?<![\w.,])(?P<qty>{_QTY_PATTERN})\s*(?P<unit>{_UNIT_PATTERN})",
    re.IGNORECASE,
)

_CONNECTOR_RE = re.compile(r"^\s*(?:and|&|,|und|et|y|e|i|en)?\s*$", re.IGNORECASE)


def _fmt_decimal(val: Decimal) -> str:
    norm = val.normalize()
    s = format(norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s or "0"


def _parse_qty(raw: str) -> Decimal | None:
    low = raw.strip().casefold()
    if low in _NUMBER_WORDS:
        return Decimal(_NUMBER_WORDS[low])
    cleaned = low.replace(",", ".")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


@dataclass(frozen=True)
class NormalizedDuration:
    """Exact decimal calendar + elapsed duration components."""

    years: Decimal = Decimal(0)
    months: Decimal = Decimal(0)
    weeks: Decimal = Decimal(0)
    days: Decimal = Decimal(0)
    hours: Decimal = Decimal(0)
    minutes: Decimal = Decimal(0)
    seconds: Decimal = Decimal(0)

    @property
    def is_zero(self) -> bool:
        return all(
            v == 0
            for v in (
                self.years,
                self.months,
                self.weeks,
                self.days,
                self.hours,
                self.minutes,
                self.seconds,
            )
        )

    @property
    def has_calendar_ym(self) -> bool:
        return self.years != 0 or self.months != 0

    @property
    def has_calendar_dw(self) -> bool:
        return self.weeks != 0 or self.days != 0

    @property
    def has_elapsed(self) -> bool:
        return self.hours != 0 or self.minutes != 0 or self.seconds != 0

    def total_elapsed_seconds(self) -> Decimal | None:
        """Exact elapsed seconds iff no calendar Y/M/W/D components exist."""
        if self.has_calendar_ym or self.has_calendar_dw:
            return None
        return self.hours * Decimal(3600) + self.minutes * Decimal(60) + self.seconds

    def total_calendar_days_and_elapsed_hours(self) -> tuple[Decimal, Decimal] | None:
        """Return `(days, hours)` iff no variable-length calendar Y/M components exist."""
        if self.has_calendar_ym:
            return None
        days = self.weeks * Decimal(7) + self.days
        hours = self.hours + self.minutes / Decimal(60) + self.seconds / Decimal(3600)
        return days, hours

    def to_iso8601(self) -> str:
        """Render exact ISO 8601 duration string (`PT0S` for exact zero)."""
        if self.is_zero:
            return "PT0S"
        # Pure weeks representation (ISO 8601 forbids mixing W with Y/M/D/T)
        if (
            self.weeks != 0
            and self.years == 0
            and self.months == 0
            and self.days == 0
            and not self.has_elapsed
        ):
            return f"P{_fmt_decimal(self.weeks)}W"
        date_parts: list[str] = []
        if self.years != 0:
            date_parts.append(f"{_fmt_decimal(self.years)}Y")
        if self.months != 0:
            date_parts.append(f"{_fmt_decimal(self.months)}M")
        total_days = self.days + self.weeks * Decimal(7)
        if total_days != 0:
            date_parts.append(f"{_fmt_decimal(total_days)}D")
        time_parts: list[str] = []
        if self.hours != 0:
            time_parts.append(f"{_fmt_decimal(self.hours)}H")
        if self.minutes != 0:
            time_parts.append(f"{_fmt_decimal(self.minutes)}M")
        if self.seconds != 0:
            time_parts.append(f"{_fmt_decimal(self.seconds)}S")
        res = "P" + "".join(date_parts)
        if time_parts:
            res += "T" + "".join(time_parts)
        return res


@dataclass
class DurationCandidate:
    """One extracted duration candidate with source span and ambiguity metadata."""

    duration: NormalizedDuration
    raw_text: str
    char_start: int
    char_end: int
    is_approximate_or_range: bool = False
    is_business_days: bool = False


def parse_iso8601_duration(text: str) -> NormalizedDuration | None:
    """Strictly parse an ISO 8601 duration string into `NormalizedDuration`."""
    s = text.strip()
    if not s or not re.fullmatch(ISO_DURATION_PATTERN, s):
        return None
    m = _ISO_DURATION_PARSE_RE.fullmatch(s)
    if not m:
        return None
    vals = {k: Decimal(v) if v is not None else Decimal(0) for k, v in m.groupdict().items()}
    return NormalizedDuration(**vals)


def parse_surface_duration(text: str) -> NormalizedDuration | None:
    """Parse an ISO 8601 or multilingual natural-language duration expression."""
    if not isinstance(text, str) or not text.strip():
        return None
    stripped = text.strip()
    iso = parse_iso8601_duration(stripped)
    if iso is not None:
        return iso

    if _APPROX_OR_RANGE_RE.search(stripped) or _BUSINESS_DAYS_RE.search(stripped):
        return None

    cands = extract_duration_candidates(stripped)
    if len(cands) == 1 and not cands[0].is_approximate_or_range and not cands[0].is_business_days:
        return cands[0].duration
    return None


def extract_duration_candidates(text: str, *, char_offset: int = 0) -> list[DurationCandidate]:
    """Scan `text` for ISO 8601 and multilingual duration expressions (merging compounds)."""
    candidates: list[DurationCandidate] = []
    used_spans: list[tuple[int, int]] = []

    # 1. Explicit ISO 8601 duration literals in text
    for m in re.finditer(r"(?<![A-Za-z0-9_])P(?:T?\d[\d.YMWDHS]*)(?![A-Za-z0-9_])", text):
        parsed = parse_iso8601_duration(m.group(0))
        if parsed is not None:
            candidates.append(
                DurationCandidate(
                    duration=parsed,
                    raw_text=m.group(0),
                    char_start=char_offset + m.start(),
                    char_end=char_offset + m.end(),
                )
            )
            used_spans.append((m.start(), m.end()))

    # 2. Natural-language quantity+unit matches (merge adjacent compound clauses like "2 hours and 15 minutes")
    raw_matches = [
        m
        for m in _SINGLE_TERM_RE.finditer(text)
        if not any(a <= m.start() < b or a < m.end() <= b for a, b in used_spans)
    ]

    i = 0
    while i < len(raw_matches):
        group = [raw_matches[i]]
        j = i + 1
        while j < len(raw_matches):
            between = text[group[-1].end() : raw_matches[j].start()]
            if _CONNECTOR_RE.fullmatch(between):
                group.append(raw_matches[j])
                j += 1
            else:
                break

        comps: dict[str, Decimal] = {
            "years": Decimal(0),
            "months": Decimal(0),
            "weeks": Decimal(0),
            "days": Decimal(0),
            "hours": Decimal(0),
            "minutes": Decimal(0),
            "seconds": Decimal(0),
        }
        valid_group = True
        seen_units: set[str] = set()
        for m in group:
            qty = _parse_qty(m.group("qty"))
            unit_key = _UNIT_ALIASES.get(m.group("unit").casefold())
            if qty is None or unit_key is None or unit_key in seen_units:
                valid_group = False
                break
            seen_units.add(unit_key)
            comps[unit_key] += qty

        if valid_group:
            span_start = group[0].start()
            span_end = group[-1].end()
            window_start = max(0, span_start - 25)
            window_end = min(len(text), span_end + 15)
            context_window = text[window_start:window_end]
            is_approx = bool(_APPROX_OR_RANGE_RE.search(context_window))
            is_bday = bool(_BUSINESS_DAYS_RE.search(context_window))
            candidates.append(
                DurationCandidate(
                    duration=NormalizedDuration(**comps),
                    raw_text=text[span_start:span_end],
                    char_start=char_offset + span_start,
                    char_end=char_offset + span_end,
                    is_approximate_or_range=is_approx,
                    is_business_days=is_bday,
                )
            )
        i = j

    candidates.sort(key=lambda c: (c.char_start, c.char_end))
    return candidates


def format_duration_for_spec(
    dur: NormalizedDuration,
    spec: FieldSpec,
) -> tuple[str, Any]:
    """Convert `NormalizedDuration` into the representation required by `spec`.

    Returns `(status, value)` where `status` is `"present"`, `"ambiguous"`, or `"unsupported"`.
    Never guesses calendar month/year to fixed days or seconds!
    """
    cfg = spec.constraints.get("duration_contract", {}) if isinstance(spec.constraints, dict) else {}
    rep = str(cfg.get("representation", "")).lower()
    target_unit_raw = str(cfg.get("unit") or spec.unit or "").strip().casefold()
    target_unit = _UNIT_ALIASES.get(target_unit_raw, target_unit_raw)
    want_numeric = rep == "numeric" or (
        rep != "iso8601" and (bool(spec.integer) or bool(cfg.get("integer")) or target_unit in _UNIT_ALIASES.values())
    )

    if not want_numeric:
        return "present", dur.to_iso8601()

    # Numeric target representation with strict elapsed-vs-calendar discipline
    if target_unit == "business_days":
        return "unsupported", None

    if dur.is_zero:
        return "present", 0 if (spec.integer or cfg.get("integer")) else 0.0

    # Refuse converting calendar months/years to elapsed time or days without an explicit anchor!
    if dur.has_calendar_ym and target_unit not in {"months", "years"}:
        return "ambiguous", None
    if not dur.has_calendar_ym and target_unit in {"months", "years"}:
        return "ambiguous", None

    value_dec: Decimal | None = None
    if target_unit == "years":
        if dur.has_calendar_dw or dur.has_elapsed:
            return "ambiguous", None
        value_dec = dur.years + dur.months / Decimal(12)
    elif target_unit == "months":
        if dur.has_calendar_dw or dur.has_elapsed:
            return "ambiguous", None
        value_dec = dur.years * Decimal(12) + dur.months
    elif target_unit in {"days", "weeks"}:
        pair = dur.total_calendar_days_and_elapsed_hours()
        if pair is None:
            return "ambiguous", None
        days, hours = pair
        total_days = days + hours / Decimal(24)
        value_dec = total_days if target_unit == "days" else total_days / Decimal(7)
    elif target_unit in _ELAPSED_UNITS:
        secs = dur.total_elapsed_seconds()
        if secs is None:
            # Refusing to equate calendar days/weeks/months/years with fixed elapsed seconds (DST/calendar!)
            return "ambiguous", None
        if target_unit == "seconds":
            value_dec = secs
        elif target_unit == "minutes":
            value_dec = secs / Decimal(60)
        else:
            value_dec = secs / Decimal(3600)
    else:
        return "unsupported", None

    rounding = str(cfg.get("rounding", "exact")).lower()
    want_int = bool(spec.integer or cfg.get("integer"))

    if want_int:
        if rounding == "floor":
            return "present", int(value_dec.to_integral_value(rounding=ROUND_FLOOR))
        if rounding == "ceil":
            return "present", int(value_dec.to_integral_value(rounding=ROUND_CEILING))
        if rounding == "round":
            return "present", int(value_dec.to_integral_value(rounding=ROUND_HALF_UP))
        # Exact integer requested: do not silently truncate fractional values
        if value_dec != value_dec.to_integral_value():
            return "ambiguous", None
        return "present", int(value_dec)

    if spec.decimals is not None:
        q = Decimal(10) ** (-int(spec.decimals))
        value_dec = value_dec.quantize(q, rounding=ROUND_HALF_UP)
    val_f = float(value_dec)
    return "present", int(val_f) if val_f.is_integer() and spec.decimals is None else val_f


_TS_TOKEN_RE = re.compile(
    r"(?P<dt>\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?)"
    r"(?P<offset>Z|[+-]\d{2}:\d{2})?"
    r"(?:\s+(?P<iana>[A-Za-z_]+/[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)?))?"
)


def _parse_labeled_timestamp(text: str, label: str) -> tuple[datetime | date | None, bool, tuple[int, int] | None]:
    """Parse one labeled ISO timestamp/date with optional UTC offset or IANA timezone.

    Returns `(parsed_dt_or_date, has_explicit_tz, span)`.
    """
    m_lbl = re.search(re.escape(label), text)
    if m_lbl is None:
        return None, False, None
    line_end = text.find("\n", m_lbl.end())
    segment = text[m_lbl.end() : (len(text) if line_end < 0 else line_end)]
    m_ts = _TS_TOKEN_RE.search(segment)
    if m_ts is None:
        return None, False, None
    dt_str = m_ts.group("dt")
    offset = m_ts.group("offset")
    iana = m_ts.group("iana")
    span = (m_lbl.end() + m_ts.start(), m_lbl.end() + m_ts.end())

    if "T" not in dt_str and " " not in dt_str:
        try:
            return date.fromisoformat(dt_str), False, span
        except ValueError:
            return None, False, None

    try:
        iso_base = dt_str.replace(" ", "T")
        if offset:
            iso_base += "+00:00" if offset == "Z" else offset
            return datetime.fromisoformat(iso_base), True, span
        naive = datetime.fromisoformat(iso_base)
        if iana:
            tz = ZoneInfo(iana)
            return naive.replace(tzinfo=tz), True, span
        return naive, False, span
    except (ValueError, ZoneInfoNotFoundError):
        return None, False, None


def derive_duration_from_timestamps(
    document: str,
    spec: FieldSpec,
    derived_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Derive exact elapsed or calendar duration from explicitly labeled start/end timestamps."""
    start_label = str(derived_cfg["start_label"])
    end_label = str(derived_cfg["end_label"])
    convention = str(derived_cfg.get("convention", "elapsed_instants"))

    start_val, start_tz, s_span = _parse_labeled_timestamp(document, start_label)
    end_val, end_tz, e_span = _parse_labeled_timestamp(document, end_label)
    spans = [sp for sp in (s_span, e_span) if sp is not None]

    if start_val is None or end_val is None:
        return {
            "value": None,
            "state": "missing",
            "valid": bool(spec.nullable),
            "spans": spans,
            "confidence": 1.0,
            "min_token_prob": 1.0,
            "finish": "deterministic",
            "ids": [],
            "route": "deterministic_duration_derived",
        }

    if convention == "elapsed_instants":
        if not (isinstance(start_val, datetime) and isinstance(end_val, datetime)):
            return {
                "value": None,
                "state": "ambiguous",
                "valid": False,
                "spans": spans,
                "confidence": 1.0,
                "min_token_prob": 1.0,
                "finish": "deterministic",
                "ids": [],
                "route": "deterministic_duration_derived",
            }
        # Require explicit timezone on BOTH instants for verified elapsed duration (DST/TZ safety!)
        if not (start_tz and end_tz):
            return {
                "value": None,
                "state": "ambiguous",
                "valid": False,
                "spans": spans,
                "confidence": 1.0,
                "min_token_prob": 1.0,
                "finish": "deterministic",
                "ids": [],
                "route": "deterministic_duration_derived",
                "reason": "missing_timezone_operand",
            }
        delta_s = int(
            round((end_val.astimezone(timezone.utc) - start_val.astimezone(timezone.utc)).total_seconds())
        )
        if delta_s < 0:
            return {
                "value": None,
                "state": "ambiguous",
                "valid": False,
                "spans": spans,
                "confidence": 1.0,
                "min_token_prob": 1.0,
                "finish": "deterministic",
                "ids": [],
                "route": "deterministic_duration_derived",
                "reason": "end_before_start",
            }
        hours, rem = divmod(delta_s, 3600)
        minutes, secs = divmod(rem, 60)
        dur = NormalizedDuration(hours=Decimal(hours), minutes=Decimal(minutes), seconds=Decimal(secs))
    elif convention in {"calendar_days_exclusive", "calendar_days_inclusive"}:
        d1 = start_val.date() if isinstance(start_val, datetime) else start_val
        d2 = end_val.date() if isinstance(end_val, datetime) else end_val
        delta_d = (d2 - d1).days + (1 if convention == "calendar_days_inclusive" else 0)
        if delta_d < 0:
            return {
                "value": None,
                "state": "ambiguous",
                "valid": False,
                "spans": spans,
                "confidence": 1.0,
                "min_token_prob": 1.0,
                "finish": "deterministic",
                "ids": [],
                "route": "deterministic_duration_derived",
                "reason": "end_before_start",
            }
        dur = NormalizedDuration(days=Decimal(delta_d))
    else:
        return {
            "value": None,
            "state": "unsupported",
            "valid": False,
            "spans": spans,
            "confidence": 1.0,
            "min_token_prob": 1.0,
            "finish": "deterministic",
            "ids": [],
            "route": "deterministic_duration_derived",
        }

    status, value = format_duration_for_spec(dur, spec)
    return {
        "value": value,
        "state": status,
        "valid": status == "present",
        "spans": spans if status == "present" else [],
        "confidence": 1.0,
        "min_token_prob": 1.0,
        "finish": "deterministic",
        "ids": [],
        "route": "deterministic_duration_derived",
    }


def is_exhaustive_scoped_duration(spec: FieldSpec) -> bool:
    """Return True iff `spec` declares an exhaustive deterministic duration contract."""
    if spec.type.value != "duration":
        return False
    cfg = spec.constraints.get("duration_contract")
    if not isinstance(cfg, dict):
        return False
    return bool(cfg.get("exhaustive") is True and ("scope" in cfg or "derived_interval" in cfg))


def extract_scoped_duration(
    record: CanonicalRecord,
    spec: FieldSpec,
) -> dict[str, Any] | None:
    """Execute deterministic scoped duration extraction iff contract is exhaustive."""
    if not is_exhaustive_scoped_duration(spec):
        return None
    cfg = spec.constraints["duration_contract"]
    if "derived_interval" in cfg:
        return derive_duration_from_timestamps(record.document_text, spec, cfg["derived_interval"])

    resolved, segments = _resolve_scope_segments(record.document_text, cfg.get("scope"))
    if not resolved:
        return {
            "value": None,
            "state": "missing",
            "valid": bool(spec.nullable),
            "spans": [],
            "confidence": 1.0,
            "min_token_prob": 1.0,
            "finish": "deterministic",
            "ids": [],
            "route": "deterministic_duration",
        }

    all_cands: list[DurationCandidate] = []
    has_approx = False
    has_ambig_bare_m = False
    for seg in segments:
        if _APPROX_OR_RANGE_RE.search(seg.text):
            has_approx = True
        if _AMBIGUOUS_BARE_M_RE.search(seg.text):
            has_ambig_bare_m = True
        all_cands.extend(extract_duration_candidates(seg.text, char_offset=seg.char_offset))

    if has_approx or any(c.is_approximate_or_range for c in all_cands):
        return {
            "value": None,
            "state": "ambiguous",
            "valid": False,
            "spans": [],
            "confidence": 1.0,
            "min_token_prob": 1.0,
            "finish": "deterministic",
            "ids": [],
            "route": "deterministic_duration",
        }

    if any(c.is_business_days for c in all_cands):
        return {
            "value": None,
            "state": "unsupported",
            "valid": False,
            "spans": [],
            "confidence": 1.0,
            "min_token_prob": 1.0,
            "finish": "deterministic",
            "ids": [],
            "route": "deterministic_duration",
        }

    if not all_cands:
        if has_ambig_bare_m:
            return {
                "value": None,
                "state": "ambiguous",
                "valid": False,
                "spans": [],
                "confidence": 1.0,
                "min_token_prob": 1.0,
                "finish": "deterministic",
                "ids": [],
                "route": "deterministic_duration",
            }
        return {
            "value": None,
            "state": "missing",
            "valid": bool(spec.nullable),
            "spans": [],
            "confidence": 1.0,
            "min_token_prob": 1.0,
            "finish": "deterministic",
            "ids": [],
            "route": "deterministic_duration",
        }

    # Format each candidate according to the requested schema representation
    formatted: list[tuple[str, Any, DurationCandidate]] = [
        (*format_duration_for_spec(c.duration, spec), c) for c in all_cands
    ]
    unique_present = list(dict.fromkeys(v for st, v, _ in formatted if st == "present"))
    if not unique_present:
        first_st = formatted[0][0]
        return {
            "value": None,
            "state": first_st,
            "valid": False,
            "spans": [],
            "confidence": 1.0,
            "min_token_prob": 1.0,
            "finish": "deterministic",
            "ids": [],
            "route": "deterministic_duration",
        }
    if len(unique_present) > 1:
        return {
            "value": None,
            "state": "ambiguous",
            "valid": False,
            "spans": [],
            "confidence": 1.0,
            "min_token_prob": 1.0,
            "finish": "deterministic",
            "ids": [],
            "route": "deterministic_duration",
        }

    winner = unique_present[0]
    spans = [(c.char_start, c.char_end) for st, v, c in formatted if st == "present" and v == winner]
    return {
        "value": winner,
        "state": "present",
        "valid": True,
        "spans": spans,
        "confidence": 1.0,
        "min_token_prob": 1.0,
        "finish": "deterministic",
        "ids": [],
        "route": "deterministic_duration",
    }


def extract_duration_finite_candidates(
    record: CanonicalRecord,
    spec: FieldSpec,
    *,
    max_candidates: int = 16,
) -> list[Any]:
    """Extract deduplicated normalized duration candidates from whole document + optional null."""
    cands = extract_duration_candidates(record.document_text)
    vals: list[Any] = []
    for c in cands:
        if c.is_approximate_or_range or c.is_business_days:
            continue
        st, val = format_duration_for_spec(c.duration, spec)
        if st == "present" and val not in vals:
            vals.append(val)
    vals = vals[:max_candidates]
    if spec.nullable and None not in vals:
        vals.append(None)
    return vals


def normalize_surface_duration_for_spec(raw_value: Any, spec: FieldSpec) -> tuple[str, Any]:
    """Normalize a Flash surface duration string or numeric output under `spec`."""
    if raw_value is None:
        return "missing", None
    if isinstance(raw_value, bool):
        return "invalid", None
    if isinstance(raw_value, (int, float)):
        if not math.isfinite(float(raw_value)):
            return "invalid", None
        cfg = spec.constraints.get("duration_contract", {}) if isinstance(spec.constraints, dict) else {}
        unit_raw = str(cfg.get("unit") or spec.unit or "days").strip().casefold()
        unit = _UNIT_ALIASES.get(unit_raw, "days")
        dur = NormalizedDuration(**{unit: Decimal(str(raw_value))})
        return format_duration_for_spec(dur, spec)
    if isinstance(raw_value, str):
        s = raw_value.strip()
        if not s:
            return "missing", None
        if _APPROX_OR_RANGE_RE.search(s):
            return "ambiguous", None
        if _BUSINESS_DAYS_RE.search(s):
            return "unsupported", None
        dur = parse_surface_duration(s)
        if dur is None:
            # Handle bare numeric string when numeric unit contract is specified
            try:
                num = Decimal(s.replace(",", "."))
                cfg = spec.constraints.get("duration_contract", {}) if isinstance(spec.constraints, dict) else {}
                unit_raw = str(cfg.get("unit") or spec.unit or "").strip().casefold()
                unit = _UNIT_ALIASES.get(unit_raw)
                if unit:
                    dur = NormalizedDuration(**{unit: num})
            except InvalidOperation:
                dur = None
        if dur is None:
            return "invalid", None
        return format_duration_for_spec(dur, spec)
    return "invalid", None


def _to_normalized_duration(value: Any, spec: FieldSpec) -> NormalizedDuration | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        cfg = spec.constraints.get("duration_contract", {}) if isinstance(spec.constraints, dict) else {}
        unit_raw = str(cfg.get("unit") or spec.unit or "days").strip().casefold()
        unit = _UNIT_ALIASES.get(unit_raw, "days")
        return NormalizedDuration(**{unit: Decimal(str(value))})
    if isinstance(value, str):
        return parse_surface_duration(value)
    return None


def durations_equal(spec: FieldSpec, target: Any, pred: Any) -> bool:
    """Dedicated semantic duration comparator (strictly distinguishing elapsed vs calendar)."""
    if target is None or pred is None:
        return target is pred
    d_t = _to_normalized_duration(target, spec)
    d_p = _to_normalized_duration(pred, spec)
    if d_t is None or d_p is None:
        return False
    if d_t.is_zero and d_p.is_zero:
        return True
    # Exact calendar Y/M equality (never equating 1M with 30D or 1Y with 365D!)
    if d_t.years * Decimal(12) + d_t.months != d_p.years * Decimal(12) + d_p.months:
        return False
    # Exact week/day equality (1W == 7D)
    if d_t.weeks * Decimal(7) + d_t.days != d_p.weeks * Decimal(7) + d_p.days:
        return False
    # Exact elapsed seconds equality (1H == 60M == 3600S)
    s_t = d_t.hours * Decimal(3600) + d_t.minutes * Decimal(60) + d_t.seconds
    s_p = d_p.hours * Decimal(3600) + d_p.minutes * Decimal(60) + d_p.seconds
    return s_t == s_p


def find_duration_evidence_offsets(
    record: CanonicalRecord,
    spec: FieldSpec,
    value: Any,
) -> list[tuple[int, int]]:
    """Locate source spans in `record.document_text` matching the normalized duration value."""
    if value is None:
        return []
    spans: list[tuple[int, int]] = []
    for cand in extract_duration_candidates(record.document_text):
        st, norm_v = format_duration_for_spec(cand.duration, spec)
        if st == "present" and durations_equal(spec, value, norm_v):
            spans.append((cand.char_start, cand.char_end))
    return list(dict.fromkeys(spans))
