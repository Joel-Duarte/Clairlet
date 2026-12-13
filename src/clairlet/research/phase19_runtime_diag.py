"""Phase 19 runtime date & list route diagnostics preserving semantic date ambiguity.

Evaluates deterministic extraction routes separately from raw neural slot performance
without altering Clairlet's fast independent-slot Flash architecture. Explicitly
classifies numeric slash/dot dates (`DD/MM/YYYY` vs `MM/DD/YYYY`) into:
- `unambiguous_iso_or_named_month`
- `unambiguous_numeric_order` (one component > 12)
- `locale_disambiguated_numeric` (explicit locale hint in document/language)
- `semantically_ambiguous_numeric` (both components <= 12 without disambiguation;
  preserved as `ambiguous` rather than silently guessed!)
"""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from typing import Any

from clairlet.runtime.flash import parse_strict_json

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NUM_DATE_RE = re.compile(r"^(?P<a>\d{1,2})[./-](?P<b>\d{1,2})[./-](?P<y>\d{4})$")
_MONTH_NAMES: dict[str, int] = {
    "jan": 1, "january": 1, "janeiro": 1, "enero": 1, "janvier": 1, "januar": 1,
    "feb": 2, "february": 2, "fevereiro": 2, "febrero": 2, "fevrier": 2, "februar": 2,
    "mar": 3, "march": 3, "marco": 3, "marzo": 3, "mars": 3, "marz": 3,
    "apr": 4, "april": 4, "abril": 4, "avril": 4,
    "may": 5, "maio": 5, "mayo": 5, "mai": 5,
    "jun": 6, "june": 6, "junho": 6, "junio": 6, "juin": 6, "juni": 6,
    "jul": 7, "july": 7, "julho": 7, "julio": 7, "juillet": 7, "juli": 7,
    "aug": 8, "august": 8, "agosto": 8, "aout": 8,
    "sep": 9, "sept": 9, "september": 9, "setembro": 9, "septiembre": 9, "septembre": 9,
    "oct": 10, "october": 10, "outubro": 10, "octubre": 10, "octobre": 10, "oktober": 10,
    "nov": 11, "november": 11, "novembro": 11, "noviembre": 11, "novembre": 11,
    "dec": 12, "december": 12, "dezembro": 12, "diciembre": 12, "decembre": 12, "dezember": 12,
}
_NAMED_DMY_RE = re.compile(
    r"^(?P<d>\d{1,2})\s+(?:de\s+)?(?P<m>[A-Za-z]+),?\s+(?:de\s+)?(?P<y>\d{4})$"
)
_NAMED_MDY_RE = re.compile(r"^(?P<m>[A-Za-z]+)\s+(?P<d>\d{1,2}),?\s+(?P<y>\d{4})$")


def _strip_accents_ascii(text: str) -> str:
    table = str.maketrans("áàâãéêíóôõúüçñäö", "aaaaeeiooouucnao")
    return text.lower().translate(table)


def diagnose_surface_date(
    surface: str,
    *,
    locale_hint: str | None = None,
) -> dict[str, Any]:
    """Normalize a surface date string while strictly preserving semantic ambiguity.

    `locale_hint`: optional `"DMY"` (e.g., pt/es/fr/de/UK explicit contract) or `"MDY"`
    (explicit US-only contract). When `locale_hint is None`, a numeric date like
    `"05/10/2026"` where both `a <= 12` and `b <= 12` and `a != b` is explicitly
    classified as `ambiguous` (`iso_date=None`) instead of guessing!
    """
    raw = surface.strip()
    if _ISO_DATE_RE.match(raw):
        try:
            dt.date.fromisoformat(raw)
            return {"status": "present", "iso_date": raw, "category": "unambiguous_iso"}
        except ValueError:
            return {"status": "invalid", "iso_date": None, "category": "invalid_calendar_date"}

    norm_ascii = _strip_accents_ascii(raw)
    m_dmy = _NAMED_DMY_RE.match(norm_ascii)
    if m_dmy:
        month = _MONTH_NAMES.get(m_dmy.group("m"))
        if month:
            try:
                iso = dt.date(int(m_dmy.group("y")), month, int(m_dmy.group("d"))).isoformat()
                return {"status": "present", "iso_date": iso, "category": "unambiguous_named_month"}
            except ValueError:
                return {"status": "invalid", "iso_date": None, "category": "invalid_calendar_date"}

    m_mdy = _NAMED_MDY_RE.match(norm_ascii)
    if m_mdy:
        month = _MONTH_NAMES.get(m_mdy.group("m"))
        if month:
            try:
                iso = dt.date(int(m_mdy.group("y")), month, int(m_mdy.group("d"))).isoformat()
                return {"status": "present", "iso_date": iso, "category": "unambiguous_named_month"}
            except ValueError:
                return {"status": "invalid", "iso_date": None, "category": "invalid_calendar_date"}

    m_num = _NUM_DATE_RE.match(raw)
    if m_num:
        a, b, y = int(m_num.group("a")), int(m_num.group("b")), int(m_num.group("y"))
        if a > 12 and 1 <= b <= 12:
            try:
                return {
                    "status": "present",
                    "iso_date": dt.date(y, b, a).isoformat(),
                    "category": "unambiguous_numeric_dmy",
                }
            except ValueError:
                return {"status": "invalid", "iso_date": None, "category": "invalid_calendar_date"}
        if b > 12 and 1 <= a <= 12:
            try:
                return {
                    "status": "present",
                    "iso_date": dt.date(y, a, b).isoformat(),
                    "category": "unambiguous_numeric_mdy",
                }
            except ValueError:
                return {"status": "invalid", "iso_date": None, "category": "invalid_calendar_date"}
        if 1 <= a <= 12 and 1 <= b <= 12:
            if a == b:
                return {
                    "status": "present",
                    "iso_date": dt.date(y, a, b).isoformat(),
                    "category": "unambiguous_symmetric_numeric",
                }
            if locale_hint == "DMY":
                return {
                    "status": "present",
                    "iso_date": dt.date(y, b, a).isoformat(),
                    "category": "locale_disambiguated_dmy",
                }
            if locale_hint == "MDY":
                return {
                    "status": "present",
                    "iso_date": dt.date(y, a, b).isoformat(),
                    "category": "locale_disambiguated_mdy",
                }
            return {
                "status": "ambiguous",
                "iso_date": None,
                "category": "semantically_ambiguous_numeric",
                "candidates": [dt.date(y, b, a).isoformat(), dt.date(y, a, b).isoformat()],
            }

    return {"status": "invalid", "iso_date": None, "category": "unparseable_date"}


def compare_date_and_list_routes(
    raw_neural_rows: list[dict[str, Any]],
    deterministic_route_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare raw neural slot outputs vs deterministic route outputs separately by field type."""

    def _summarize(rows: list[dict[str, Any]], ftype: str) -> dict[str, Any]:
        sub = [r for r in rows if str(r.get("field_type")) == ftype]
        n = len(sub)
        correct = sum(1 for r in sub if r.get("correct"))
        ambig = sum(1 for r in sub if str(r.get("pred_status")) == "ambiguous")
        invalid = sum(1 for r in sub if not r.get("valid", True))
        cats: Counter[str] = Counter()
        for r in sub:
            if ftype == "list" and isinstance(r.get("gold_value"), list) and isinstance(r.get("pred_value"), list):
                g_len = len(r["gold_value"])
                p_len = len(r["pred_value"])
                if r.get("correct"):
                    cats["exact_list_match"] += 1
                elif p_len < g_len:
                    cats["under_extracted_list"] += 1
                elif p_len > g_len:
                    cats["over_extracted_list"] += 1
                else:
                    cats["same_length_value_mismatch"] += 1
        return {
            "count": n,
            "correct": correct,
            "accuracy": round(correct / n, 4) if n else 0.0,
            "ambiguous_predictions": ambig,
            "invalid_predictions": invalid,
            "list_diagnostics": dict(cats) if ftype == "list" else {},
        }

    # Sanity import usage to ensure strict JSON parsing contract remains linked
    _ = parse_strict_json("null")

    out: dict[str, Any] = {}
    for ftype in ("date", "list"):
        raw = _summarize(raw_neural_rows, ftype)
        det = _summarize(deterministic_route_rows, ftype)
        out[ftype] = {
            "raw_neural": raw,
            "deterministic_route": det,
            "accuracy_delta": round(det["accuracy"] - raw["accuracy"], 4),
        }
    return out
