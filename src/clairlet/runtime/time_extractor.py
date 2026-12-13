"""Versioned extraction and normalization for wall-clock times.

This module deliberately does not convert wall-clock times to timestamps or
elapsed durations. Numeric candidates are selected only when their field scope
is unique; conflicting candidates remain ambiguous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import time

TIME_CONTRACT_VERSION = "1.0.0"

_TIME_RE = re.compile(
    r"(?<![\w/])(?P<hour>\d{1,2})\s*[:h.：]\s*(?P<minute>\d{2})"
    r"(?:\s*[:：]\s*(?P<second>\d{2})(?:[.,](?P<fraction>\d{1,9}))?)?"
    r"\s*(?P<ampm>a\.?m\.?|p\.?m\.?|am|pm)?"
    r"\s*(?P<offset>Z|UTC|GMT|[+-]\d{2}:?\d{2})?(?!\w)(?!\.\d{2,4})",
    re.IGNORECASE,
)
_MIDDAY_RE = re.compile(r"\b(noon|midday|mediod[ií]a|mezzogiorno|midi)\b", re.I)
_MIDNIGHT_RE = re.compile(r"\b(midnight|minuit|medianoche|mezzanotte)\b", re.I)


@dataclass(frozen=True)
class TimeCandidate:
    value: str
    start: int
    end: int
    raw: str


def _format_time(match: re.Match[str], text: str) -> str | None:
    hour = int(match.group("hour"))
    minute = int(match.group("minute"))
    second = int(match.group("second") or 0)
    fraction = match.group("fraction") or ""
    ampm = (match.group("ampm") or "").replace(".", "").lower()
    if minute > 59 or second > 59:
        return None
    if ampm:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if ampm == "pm" else 0)
    elif hour > 23:
        return None
    try:
        time(hour, minute, second)
    except ValueError:
        return None
    value = f"{hour:02d}:{minute:02d}"
    if second or fraction:
        value += f":{second:02d}"
    if fraction:
        value += "." + fraction.rstrip("0")
        if value.endswith("."):
            value = value[:-1]
    offset = match.group("offset")
    if offset:
        if offset.upper() in {"Z", "UTC", "GMT"}:
            value += "+00:00"
        else:
            digits = offset[1:].replace(":", "")
            oh, om = int(digits[:2]), int(digits[2:])
            if oh > 23 or om > 59:
                return None
            sign = "+" if offset[0] == "+" else "-"
            value += f"{sign}{oh:02d}:{om:02d}"
    return value


def extract_time_candidates(text: str) -> list[TimeCandidate]:
    """Return normalized numeric wall-clock candidates with exact source offsets."""
    candidates: list[TimeCandidate] = []
    occupied: list[tuple[int, int]] = []
    for match in _TIME_RE.finditer(text):
        value = _format_time(match, text)
        if value is not None:
            start, end = match.start(), match.end()
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            candidates.append(TimeCandidate(value, start, end, text[start:end]))
            occupied.append((start, end))
    for rx, value in ((_MIDDAY_RE, "12:00"), (_MIDNIGHT_RE, "00:00")):
        for match in rx.finditer(text):
            if any(
                start <= match.start() < end
                or start - 8 <= match.start() <= end + 8
                for start, end in occupied
            ):
                continue
            candidates.append(TimeCandidate(value, match.start(), match.end(), match.group()))
    candidates.sort(key=lambda c: (c.start, c.end))
    return candidates


def normalize_time_value(raw: object) -> tuple[str, str | None]:
    """Normalize one explicit time value; return a status and normalized value."""
    if isinstance(raw, time):
        return "present", raw.isoformat(timespec="auto")
    if not isinstance(raw, str) or not raw.strip():
        return "invalid", None
    candidates = extract_time_candidates(raw.strip())
    if len(candidates) != 1:
        return ("ambiguous", None) if len(candidates) > 1 else ("invalid", None)
    return "present", candidates[0].value


def select_time_candidate(text: str, field_name: str, *, timezone_required: bool = False) -> dict[str, object] | None:
    """Select an explicitly scoped time candidate, preserving ambiguity and evidence."""
    candidates = extract_time_candidates(text)
    if not candidates:
        return None
    field_tokens = set(re.split(r"[_\W]+", field_name.casefold()))
    aliases = [token for token in field_tokens if len(token) > 2]
    aliases.extend(
        alias
        for key, alias in {
            "departure": "departure|depart|boarding|embarque|salida|départ",
            "arrival": "arrival|arrive|llegada|arrivée|ankunft",
            "start": "start|begin|inicio|début|début",
            "end": "end|finish|termina|fin",
            "deadline": "deadline|cutoff|límite|échéance",
            "time": "time|hora|heure|orario|uhrzeit",
        }.items()
        if key in field_tokens
    )
    scored: list[tuple[int, TimeCandidate]] = []
    previous_end = 0
    for candidate in candidates:
        left = max(previous_end, text.rfind("\n", 0, candidate.start) + 1)
        for delimiter in (";", "|", "•"):
            left = max(left, text.rfind(delimiter, 0, candidate.start) + 1)
        context = text[left : candidate.end].casefold()
        score = 0
        for alias in aliases:
            if "|" in alias:
                if re.search(r"(?:" + alias + r")", context, re.I):
                    score = max(score, 2)
            elif alias and alias.casefold() in context:
                score = max(score, 3)
        scored.append((score, candidate))
        previous_end = candidate.end
    best = max(score for score, _ in scored)
    winners = [candidate for score, candidate in scored if score == best]
    if best == 0 or len({candidate.value for candidate in winners}) != 1:
        return {
            "value": None,
            "state": "ambiguous",
            "valid": False,
            "spans": [],
            "confidence": None,
            "finish": "deterministic",
            "route": "time_ambiguous",
        }
    winner = winners[0]
    if timezone_required and not re.search(r"(?:Z|UTC|GMT|[+-]\d{2}:?\d{2})$", winner.raw, re.I):
        return {
            "value": None,
            "state": "ambiguous",
            "valid": False,
            "spans": [],
            "confidence": None,
            "finish": "deterministic",
            "route": "time_missing_timezone",
        }
    return {
        "value": winner.value,
        "state": "present",
        "valid": True,
            "spans": [(winner.start, winner.end)],
        "confidence": 1.0,
        "finish": "deterministic",
        "route": "time_scoped_deterministic",
    }
