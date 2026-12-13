"""Deterministic multilingual candidate scanner and strict typed normalizer for System 1 extraction."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any

from clairlet.schemas.canonical import FieldLabel, FieldSpec, FieldType, ValueStatus

# ---------------------------------------------------------------------------
# Multilingual month tables (lowercase, accent-stripped keys)
# ---------------------------------------------------------------------------

_MONTH_NAMES: dict[str, int] = {
    # English
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
    # Portuguese
    "janeiro": 1,
    "fevereiro": 2, "fev": 2,
    "marco": 3,
    "abril": 4, "abr": 4,
    "maio": 5, "mai": 5,
    "junho": 6,
    "julho": 7,
    "agosto": 8, "ago": 8,
    "setembro": 9, "set": 9,
    "outubro": 10, "out": 10,
    "novembro": 11,
    "dezembro": 12, "dez": 12,
    # Spanish
    "enero": 1, "ene": 1,
    "febrero": 2,
    "marzo": 3,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "septiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12, "dic": 12,
    # French
    "janvier": 1, "janv": 1,
    "fevrier": 2, "fevr": 2,
    "mars": 3,
    "avril": 4, "avr": 4,
    "juin": 6,
    "juillet": 7, "juil": 7,
    "aout": 8,
    "septembre": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12,
    # Italian
    "gennaio": 1, "gen": 1,
    "febbraio": 2,
    "aprile": 4,
    "maggio": 5, "mag": 5,
    "giugno": 6, "giu": 6,
    "luglio": 7, "lug": 7,
    "settembre": 9,
    "ottobre": 10, "ott": 10,
    "dicembre": 12,
    # German
    "januar": 1, "jaenner": 1,
    "februar": 2,
    "marz": 3, "maerz": 3,
    "juni": 6,
    "juli": 7,
    "oktober": 10, "okt": 10,
    "dezember": 12,
    # Indonesian / Malay / Dutch / Polish common forms
    "januari": 1, "februari": 2, "maret": 3, "mei": 5, "agustus": 8, "desember": 12,
    "stycznia": 1, "lutego": 2, "marca": 3, "kwietnia": 4, "maja": 5, "czerwca": 6,
    "lipca": 7, "sierpnia": 8, "wrzesnia": 9, "pazdziernika": 10, "listopada": 11, "grudnia": 12,
}

# Canonical unit conversion factors to SI/standard base within compatible dimensions
_UNIT_CANONICAL: dict[str, tuple[str, Decimal]] = {
    # Mass (base: g)
    "mg": ("mass", Decimal("0.001")),
    "milligram": ("mass", Decimal("0.001")),
    "milligrams": ("mass", Decimal("0.001")),
    "miligrama": ("mass", Decimal("0.001")),
    "miligramas": ("mass", Decimal("0.001")),
    "g": ("mass", Decimal("1")),
    "gr": ("mass", Decimal("1")),
    "gram": ("mass", Decimal("1")),
    "grams": ("mass", Decimal("1")),
    "grama": ("mass", Decimal("1")),
    "gramas": ("mass", Decimal("1")),
    "kg": ("mass", Decimal("1000")),
    "kilogram": ("mass", Decimal("1000")),
    "kilograms": ("mass", Decimal("1000")),
    "quilograma": ("mass", Decimal("1000")),
    "quilogramas": ("mass", Decimal("1000")),
    "t": ("mass", Decimal("1000000")),
    "ton": ("mass", Decimal("1000000")),
    "tons": ("mass", Decimal("1000000")),
    "tonelada": ("mass", Decimal("1000000")),
    "toneladas": ("mass", Decimal("1000000")),
    # Length (base: m)
    "mm": ("length", Decimal("0.001")),
    "cm": ("length", Decimal("0.01")),
    "m": ("length", Decimal("1")),
    "meter": ("length", Decimal("1")),
    "meters": ("length", Decimal("1")),
    "metro": ("length", Decimal("1")),
    "metros": ("length", Decimal("1")),
    "km": ("length", Decimal("1000")),
    "kilometer": ("length", Decimal("1000")),
    "kilometers": ("length", Decimal("1000")),
    "quilometro": ("length", Decimal("1000")),
    "quilometros": ("length", Decimal("1000")),
    # Duration (base: s)
    "ms": ("duration", Decimal("0.001")),
    "s": ("duration", Decimal("1")),
    "sec": ("duration", Decimal("1")),
    "second": ("duration", Decimal("1")),
    "seconds": ("duration", Decimal("1")),
    "segundo": ("duration", Decimal("1")),
    "segundos": ("duration", Decimal("1")),
    "min": ("duration", Decimal("60")),
    "minute": ("duration", Decimal("60")),
    "minutes": ("duration", Decimal("60")),
    "minuto": ("duration", Decimal("60")),
    "minutos": ("duration", Decimal("60")),
    "h": ("duration", Decimal("3600")),
    "hr": ("duration", Decimal("3600")),
    "hrs": ("duration", Decimal("3600")),
    "hour": ("duration", Decimal("3600")),
    "hours": ("duration", Decimal("3600")),
    "hora": ("duration", Decimal("3600")),
    "horas": ("duration", Decimal("3600")),
    "day": ("duration", Decimal("86400")),
    "days": ("duration", Decimal("86400")),
    "dia": ("duration", Decimal("86400")),
    "dias": ("duration", Decimal("86400")),
    "week": ("duration", Decimal("604800")),
    "weeks": ("duration", Decimal("604800")),
    "semana": ("duration", Decimal("604800")),
    "semanas": ("duration", Decimal("604800")),
    # Data size (base: MB)
    "kb": ("data", Decimal("0.001")),
    "mb": ("data", Decimal("1")),
    "gb": ("data", Decimal("1000")),
    "tb": ("data", Decimal("1000000")),
}

_CURRENCY_PREFIX_RE = re.compile(
    r"(?:R\$|US\$|CA\$|AU\$|HK\$|NT\$|S\$|[$€£¥₹₩฿]|(?:USD|EUR|GBP|BRL|JPY|CNY|RMB|KRW|THB|ZAR|CAD|AUD|CHF|MXN|INR)\b)\s*",
    re.IGNORECASE,
)
_CURRENCY_SUFFIX_RE = re.compile(
    r"^\s*(?:USD|EUR|GBP|BRL|JPY|CNY|RMB|KRW|THB|ZAR|CAD|AUD|CHF|MXN|INR|元|円|원|บาท)(?![A-Za-z])",
    re.IGNORECASE,
)
_UNIT_SUFFIX_RE = re.compile(
    r"^\s*(%|pct\b|percent\b|bps\b|milligrams?\b|miligramas?\b|kilograms?\b|quilogramas?\b|grams?\b|gramas?\b|mg\b|kg\b|gr\b|g\b|toneladas?\b|tons?\b|kilometers?\b|quil[oô]metros?\b|meters?\b|metros?\b|km\b|cm\b|mm\b|hours?\b|horas?\b|hrs?\b|minutes?\b|minutos?\b|min\b|days?\b|dias?\b|weeks?\b|semanas?\b|seconds?\b|segundos?\b|sec\b|ms\b|bar\b|kPa\b|TB\b|GB\b|MB\b|KB\b)",
    re.IGNORECASE,
)

# Number regex supporting signed numbers, grouped thousands (comma, dot, space, NBSP, apostrophe),
# decimals, and scientific notation. Avoids \w boundaries so CJK/currency suffixes like "18.5元" match.
_NUM_SIMPLE_RE = re.compile(
    r"(?<![0-9.])"
    r"(?P<sign>[+−-])?"
    r"(?P<body>"
    r"\d{1,3}(?:,\d{3})+(?:\.\d+)?"
    r"|\d{1,3}(?:\.\d{3})+(?:,\d+)?"
    r"|\d{1,3}(?:[ \u00a0\u202f']\d{3})+(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?"
    r")"
    r"(?P<exp>[eE][+-]?\d+)?"
    r"(?![0-9])"
)

_EU_LOCALE_HINT_RE = re.compile(
    r"european\s*\(comma\s+decimal|europeia\s*\(v[íi]rgula\s+decimal|comma\s+decimal|v[íi]rgula\s+decimal",
    re.IGNORECASE,
)
_US_LOCALE_HINT_RE = re.compile(
    r"\bus\s*\(dot\s+decimal|americana\s*\(ponto\s+decimal|dot\s+decimal|ponto\s+decimal",
    re.IGNORECASE,
)

# Date patterns
_ISO_DATE_RE = re.compile(r"(?<!\d)(?P<y>(?:19|20|25)\d{2})[-/.](?P<m>\d{1,2})[-/.](?P<d>\d{1,2})(?!\d)")
_DMY_SLASH_RE = re.compile(r"(?<!\d)(?P<p1>\d{1,2})/(?P<p2>\d{1,2})/(?P<y>(?:19|20|25)\d{2})(?!\d)")
_DMY_DOT_RE = re.compile(r"(?<!\d)(?P<p1>\d{1,2})\.(?P<p2>\d{1,2})\.(?P<y>(?:19|20|25)\d{2})(?!\d)")
_DMY_DASH_RE = re.compile(r"(?<!\d)(?P<p1>\d{1,2})-(?P<p2>\d{1,2})-(?P<y>(?:19|20|25)\d{2})(?!\d)")
_CJK_YMD_RE = re.compile(r"(?P<y>(?:19|20)\d{2})\s*年\s*(?P<m>\d{1,2})\s*月\s*(?P<d>\d{1,2})\s*日")
_CJK_MD_RE = re.compile(r"(?<!\d)(?<!年)(?P<m>\d{1,2})\s*月\s*(?P<d>\d{1,2})\s*日")
_KOREAN_YMD_RE = re.compile(r"(?P<y>(?:19|20)\d{2})\s*년\s*(?P<m>\d{1,2})\s*월\s*(?P<d>\d{1,2})\s*일")
_KOREAN_MD_RE = re.compile(r"(?<!\d)(?P<m>\d{1,2})\s*월\s*(?P<d>\d{1,2})\s*일")

# Written month patterns: "Month DD, YYYY" or "DD [de] Month [de] YYYY"
_WORD_MONTH_ALT = "|".join(sorted(_MONTH_NAMES.keys(), key=len, reverse=True))
# Unicode letter class for month tokens (accented characters handled via strip_accents)
_MONTH_TOKEN = r"[A-Za-zÀ-ÖØ-öø-ÿ]{3,15}\.?"
_WRITTEN_MDY_RE = re.compile(
    rf"(?<!\w)(?P<mon>{_MONTH_TOKEN})\s+(?P<d>\d{{1,2}})(?:st|nd|rd|th)?(?:\s*,\s*|\s+)(?P<y>(?:19|20)\d{{2}})(?!\d)"
)
_WRITTEN_DMY_RE = re.compile(
    rf"(?<!\d)(?P<d>\d{{1,2}})(?:st|nd|rd|th|\.|º|°)?\s+(?:de\s+|d['’])?(?P<mon>{_MONTH_TOKEN})\s*,?\s*(?:de\s+|del\s+)?(?P<y>(?:19|20)\d{{2}})(?!\d)",
    re.IGNORECASE,
)

# Relative date patterns anchored to reference_date
_REL_DAYS_EN_RE = re.compile(
    r"(?P<n>\d{1,4})\s+(?:(?:calendar|business|working)\s+)?(?P<unit>days?|weeks?)\s+(?P<dir>after|before|from|prior\s+to)\b",
    re.IGNORECASE,
)
_REL_DAYS_PT_RE = re.compile(
    r"(?P<n>\d{1,4})\s+(?P<unit>dias?|semanas?)\s+(?:(?:corridos|úteis|uteis)\s+)?(?P<dir>após|apos|depois|antes)\b",
    re.IGNORECASE,
)
_REL_SIMPLE_RE = re.compile(r"\b(?P<kw>yesterday|tomorrow|today|ontem|amanhã|amanha|hoje)\b", re.IGNORECASE)


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _lookup_month(token: str) -> int | None:
    clean = _strip_accents(token.rstrip(".")).lower()
    return _MONTH_NAMES.get(clean)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _normalize_unit_key(unit: str | None) -> str | None:
    if not unit:
        return None
    u = _strip_accents(unit.strip().lower()).rstrip(".")
    return u or None


def convert_unit_decimal(val: Decimal, from_unit: str | None, to_unit: str | None) -> Decimal | None:
    """Deterministically convert Decimal between compatible SI/time/data units."""
    fk = _normalize_unit_key(from_unit)
    tk = _normalize_unit_key(to_unit)
    if not fk or not tk or fk == tk:
        return None
    f_info = _UNIT_CANONICAL.get(fk)
    t_info = _UNIT_CANONICAL.get(tk)
    if f_info is None or t_info is None or f_info[0] != t_info[0]:
        return None
    return (val * f_info[1]) / t_info[1]


def detect_document_number_locale(doc_text: str, language: str = "en") -> str:
    """Detect document-level numeric convention ('us', 'eu', or 'unknown')."""
    if _EU_LOCALE_HINT_RE.search(doc_text):
        return "eu"
    if _US_LOCALE_HINT_RE.search(doc_text):
        return "us"
    # Check unambiguous mixed-separator numbers
    eu_votes = len(re.findall(r"\d\.\d{3},\d{1,4}(?!\d)", doc_text))
    us_votes = len(re.findall(r"\d,\d{3}\.\d{1,4}(?!\d)", doc_text))
    if eu_votes > us_votes:
        return "eu"
    if us_votes > eu_votes:
        return "us"
    # Check unambiguous 2-decimal comma vs dot patterns
    if language in {"pt", "de", "fr", "it", "es", "id", "vi", "pl"}:
        comma_dec = len(re.findall(r"(?<!\d)\d+,\d{2}(?!\d)", doc_text))
        dot_dec = len(re.findall(r"(?<!\d)\d+\.\d{2}(?!\d)", doc_text))
        if comma_dec > dot_dec:
            return "eu"
    return "unknown"


def parse_number_string(
    raw: str,
    *,
    locale_hint: str = "unknown",
) -> tuple[Decimal | None, bool, str | None]:
    """Parse a numeric string into (Decimal, locale_ambiguous, error).

    Handles US (1,234.56), EU (1.234,56), space/apostrophe thousands (12 999.50),
    signed numbers (+, -, Unicode minus), and scientific notation.
    """
    s = raw.strip().replace("−", "-")
    s = _CURRENCY_PREFIX_RE.sub("", s)
    s = _CURRENCY_SUFFIX_RE.sub("", s)
    s = s.strip().rstrip("%").strip()
    if not s:
        return None, False, "empty_number"

    # Preserve sign
    sign = ""
    if s[0] in "+-":
        sign = s[0]
        s = s[1:].strip()

    # Handle exponent separately
    exp_part = ""
    exp_m = re.search(r"([eE][+-]?\d+)$", s)
    if exp_m:
        exp_part = exp_m.group(1)
        s = s[: exp_m.start()]

    # Remove space / NBSP / apostrophe thousands separators
    s = re.sub(r"[\u00a0\u202f' ]", "", s)
    if not s:
        return None, False, "empty_number_body"

    locale_ambiguous = False
    has_comma = "," in s
    has_dot = "." in s

    if has_comma and has_dot:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif has_comma:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3 and parts[0] != "0":
            # Genuine ambiguity: e.g., "1,234" could be 1234 (US) or 1.234 (EU)
            if locale_hint == "eu":
                s = s.replace(",", ".")
            elif locale_hint == "us":
                s = s.replace(",", "")
            else:
                locale_ambiguous = True
                s = s.replace(",", "")
        elif len(parts) == 2 and len(parts[1]) != 3:
            s = s.replace(",", ".")
        elif all(len(p) == 3 for p in parts[1:]):
            s = s.replace(",", "")
        else:
            return None, False, f"invalid_comma_grouping:{raw!r}"
    elif has_dot:
        parts = s.split(".")
        if len(parts) > 2:
            if all(len(p) == 3 for p in parts[1:]):
                s = s.replace(".", "")
            else:
                return None, False, f"invalid_dot_grouping:{raw!r}"
        elif len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3 and parts[0] != "0":
            if locale_hint == "eu":
                s = s.replace(".", "")
            elif locale_hint == "us":
                pass
            else:
                locale_ambiguous = True

    try:
        dec = Decimal(f"{sign}{s}{exp_part}")
    except InvalidOperation:
        return None, False, f"invalid_decimal:{raw!r}"
    return dec, locale_ambiguous, None


@dataclass(frozen=True)
class CandidateRecord:
    """A single grounded typed candidate extracted deterministically from document text."""

    kind: str  # "number" | "date"
    char_start: int
    char_end: int
    surface: str
    normalized_value: str  # Decimal string (normalized) or ISO YYYY-MM-DD
    transform: str = "direct"  # "direct" | "unit_convert:..." | "relative_date" | "buddhist_era" | "year_inferred" | "locale_alt"
    unit: str | None = None
    currency: str | None = None
    is_ambiguous: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def _canonical_decimal_str(dec: Decimal) -> str:
    """Stable canonical string for Decimal equality (e.g. 250.00 -> '250', 0.250 -> '0.25')."""
    if dec == 0:
        return "0"
    norm = dec.normalize()
    s = format(norm, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


def extract_number_candidates(
    doc_text: str,
    *,
    language: str = "en",
    target_unit: str | None = None,
    decimals: int | None = None,
    allow_unit_conversion: bool = True,
) -> list[CandidateRecord]:
    """Deterministically detect all grounded numeric candidates in document text."""
    locale_hint = detect_document_number_locale(doc_text, language=language)
    candidates: list[CandidateRecord] = []
    seen: set[tuple[int, int, str, str]] = set()

    for m in _NUM_SIMPLE_RE.finditer(doc_text):
        c0, c1 = m.start(), m.end()
        # Skip numbers embedded inside identifier tokens like "B-6594", "HV-88213", "NS-20260426"
        # EXCEPT keep negative signs when preceded by whitespace/colon/paren/currency
        raw = m.group(0)
        # Check if preceded by an ASCII letter immediately (e.g., "HC-200" or "v2" or "B6594")
        if c0 > 0 and doc_text[c0 - 1].isascii() and doc_text[c0 - 1].isalpha():
            # Allow currency code right before number without space? Rarely happens, skip alpha-glued IDs
            # unless preceded by currency code like USD100
            prefix3 = doc_text[max(0, c0 - 3) : c0].upper()
            if prefix3 not in {"USD", "EUR", "GBP", "BRL", "JPY", "CNY", "RMB", "KRW", "THB", "CAD", "AUD", "CHF"}:
                continue
        # If matched sign is '-' and preceded directly by alnum (e.g. "2025-04-30" or "KH-8841207"), strip leading '-'
        if raw.startswith("-") and c0 > 0 and doc_text[c0 - 1].isalnum():
            raw = raw[1:]
            c0 += 1

        # Detect currency right before or after
        currency: str | None = None
        pre_window = doc_text[max(0, c0 - 6) : c0]
        cur_pre = _CURRENCY_PREFIX_RE.search(pre_window)
        if cur_pre and cur_pre.end() == len(pre_window):
            currency = cur_pre.group(0).strip()
        post_window = doc_text[c1 : min(len(doc_text), c1 + 24)]
        cur_post = _CURRENCY_SUFFIX_RE.match(post_window)
        if cur_post and currency is None:
            currency = cur_post.group(0).strip()

        # Detect unit right after
        unit_m = _UNIT_SUFFIX_RE.match(post_window)
        unit = unit_m.group(1).strip() if unit_m else None

        dec, is_ambig, err = parse_number_string(raw, locale_hint=locale_hint)
        if err is not None or dec is None:
            continue

        if decimals is not None:
            try:
                dec_q = dec.quantize(Decimal(10) ** -decimals)
            except InvalidOperation:
                dec_q = dec
        else:
            dec_q = dec

        norm_s = _canonical_decimal_str(dec_q)
        key = (c0, c1, norm_s, "direct")
        if key not in seen:
            seen.add(key)
            candidates.append(
                CandidateRecord(
                    kind="number",
                    char_start=c0,
                    char_end=c1,
                    surface=doc_text[c0:c1],
                    normalized_value=norm_s,
                    transform="direct",
                    unit=unit,
                    currency=currency,
                    is_ambiguous=is_ambig,
                    metadata={"locale_hint": locale_hint},
                )
            )

        # If locale was genuinely ambiguous (e.g. "1,234" without doc locale cue), also record EU/US alternate
        if is_ambig:
            alt_locale = "eu" if locale_hint != "eu" else "us"
            alt_dec, _, alt_err = parse_number_string(raw, locale_hint=alt_locale)
            if alt_err is None and alt_dec is not None:
                alt_s = _canonical_decimal_str(alt_dec)
                if alt_s != norm_s:
                    alt_key = (c0, c1, alt_s, "locale_alt")
                    if alt_key not in seen:
                        seen.add(alt_key)
                        candidates.append(
                            CandidateRecord(
                                kind="number",
                                char_start=c0,
                                char_end=c1,
                                surface=doc_text[c0:c1],
                                normalized_value=alt_s,
                                transform="locale_alt",
                                unit=unit,
                                currency=currency,
                                is_ambiguous=True,
                                metadata={"locale_hint": alt_locale},
                            )
                        )

        # Explicit unit conversion when target_unit is declared on the field schema
        if allow_unit_conversion and unit and target_unit:
            conv = convert_unit_decimal(dec, unit, target_unit)
            if conv is not None:
                if decimals is not None:
                    try:
                        conv = conv.quantize(Decimal(10) ** -decimals)
                    except InvalidOperation:
                        pass
                conv_s = _canonical_decimal_str(conv)
                conv_transform = f"unit_convert:{_normalize_unit_key(unit)}->{_normalize_unit_key(target_unit)}"
                ckey = (c0, c1, conv_s, conv_transform)
                if ckey not in seen:
                    seen.add(ckey)
                    candidates.append(
                        CandidateRecord(
                            kind="number",
                            char_start=c0,
                            char_end=c1,
                            surface=doc_text[c0:c1],
                            normalized_value=conv_s,
                            transform=conv_transform,
                            unit=target_unit,
                            currency=currency,
                            is_ambiguous=is_ambig,
                            metadata={"source_unit": unit, "source_value": norm_s},
                        )
                    )

    candidates.sort(key=lambda c: (c.char_start, c.char_end, c.transform))
    return candidates


def select_explicit_date_for_field(
    doc_text: str,
    field_name: str,
    *,
    language: str = "en",
    reference_date: str | None = None,
) -> CandidateRecord | None:
    """Select a uniquely field-scoped, unambiguous explicit date candidate.

    Ambiguous numeric date order remains unresolved. This is a safe fast path for
    labelled dates when the candidate parser can establish an unambiguous value.
    """
    pool = [
        candidate
        for candidate in extract_date_candidates(
            doc_text,
            language=language,
            reference_date=reference_date,
            allow_relative=False,
            allow_year_inferred=False,
        )
        if not candidate.is_ambiguous and candidate.transform != "locale_alt"
    ]
    if not pool:
        return None

    name = field_name.casefold()
    aliases = {
        "issue": ("issue", "issued", "issuance"),
        "loss": ("loss",),
        "departure": ("departure", "depart"),
        "arrival": ("arrival", "arrive"),
        "inspection": ("inspection", "inspected"),
        "audit": ("audit",),
        "commencement": ("commencement", "commence", "start"),
        "priority": ("priority",),
        "service": ("service", "serviced"),
        "approval": ("approval", "approved"),
        "filing": ("filing", "filed"),
        "effective": ("effective",),
        "expiry": ("expiry", "expiration", "expires"),
        "due": ("due", "deadline"),
    }
    cues = next((values for key, values in aliases.items() if key in name), ())
    scored: list[tuple[int, CandidateRecord]] = []
    for candidate in pool:
        line_start = max(doc_text.rfind("\n", 0, candidate.char_start) + 1, 0)
        for delimiter in (";", "|", "•"):
            line_start = max(line_start, doc_text.rfind(delimiter, 0, candidate.char_start) + 1)
        context = doc_text[line_start : candidate.char_end].casefold()
        score = 0
        if cues and any(re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", context) for cue in cues):
            score = 3
        elif re.search(r"(?<!\w)(date|dated|fecha|data|datum)(?!\w)\s*[:=]", context):
            score = 1
        scored.append((score, candidate))

    best = max(score for score, _ in scored)
    winners = [candidate for score, candidate in scored if score == best]
    if best == 0 or len(winners) != 1:
        return None
    return winners[0]


def _infer_doc_reference_year(doc_text: str, reference_date: str | None) -> int | None:
    if reference_date:
        m = re.match(r"^(\d{4})-\d{2}-\d{2}", reference_date.strip())
        if m:
            return int(m.group(1))
    m_yr = re.search(r"\b(20\d{2}|19\d{2})\b", doc_text)
    if m_yr:
        return int(m_yr.group(1))
    m_cjk = re.search(r"(20\d{2}|19\d{2})\s*[년年]", doc_text)
    if m_cjk:
        return int(m_cjk.group(1))
    return None


def _parse_reference_date(reference_date: str | None) -> date | None:
    if not reference_date:
        return None
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", reference_date.strip())
    if not m:
        return None
    return _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _detect_doc_date_order_hint(doc_text: str, language: str) -> str | None:
    """Detect whether unambiguous numeric dates in the doc use dayfirst or monthfirst."""
    dayfirst_votes = 0
    monthfirst_votes = 0
    for m in _DMY_SLASH_RE.finditer(doc_text):
        p1, p2 = int(m.group("p1")), int(m.group("p2"))
        if p1 > 12 and p2 <= 12:
            dayfirst_votes += 1
        elif p2 > 12 and p1 <= 12:
            monthfirst_votes += 1
    if dayfirst_votes > monthfirst_votes:
        return "dayfirst"
    if monthfirst_votes > dayfirst_votes:
        return "monthfirst"
    if language in {"pt", "it", "fr", "es", "de", "th", "id", "vi", "pl", "hi"}:
        return "dayfirst"
    return None


def extract_date_candidates(
    doc_text: str,
    *,
    language: str = "en",
    reference_date: str | None = None,
    allow_relative: bool = True,
    allow_year_inferred: bool = True,
    date_order_policy: str | None = None,  # None (auto/flag ambiguous), "dayfirst", "monthfirst"
) -> list[CandidateRecord]:
    """Deterministically extract grounded date candidates across multilingual formats."""
    candidates: list[CandidateRecord] = []
    seen: set[tuple[int, int, str, str]] = set()
    ref_dt = _parse_reference_date(reference_date)
    doc_year = _infer_doc_reference_year(doc_text, reference_date)
    order_hint = date_order_policy or _detect_doc_date_order_hint(doc_text, language)

    def _add(
        c0: int,
        c1: int,
        dt: date | None,
        transform: str = "direct",
        is_ambiguous: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> None:
        if dt is None:
            return
        iso = dt.isoformat()
        key = (c0, c1, iso, transform)
        if key in seen:
            return
        seen.add(key)
        candidates.append(
            CandidateRecord(
                kind="date",
                char_start=c0,
                char_end=c1,
                surface=doc_text[c0:c1],
                normalized_value=iso,
                transform=transform,
                is_ambiguous=is_ambiguous,
                metadata=meta or {},
            )
        )

    def _convert_year(y: int) -> tuple[int, str]:
        if 2400 <= y <= 2700:
            return y - 543, "buddhist_era"
        return y, "direct"

    # 1. ISO YYYY-MM-DD, YYYY/MM/DD, YYYY.MM.DD
    for m in _ISO_DATE_RE.finditer(doc_text):
        y, tf = _convert_year(int(m.group("y")))
        _add(m.start(), m.end(), _safe_date(y, int(m.group("m")), int(m.group("d"))), transform=tf)

    # 2. CJK YYYY年M月D日 and Korean YYYY년 M월 D일
    for pat in (_CJK_YMD_RE, _KOREAN_YMD_RE):
        for m in pat.finditer(doc_text):
            _add(m.start(), m.end(), _safe_date(int(m.group("y")), int(m.group("m")), int(m.group("d"))))

    # 3. CJK/Korean M月D日 / M월 D일 using inferred year
    if allow_year_inferred and doc_year is not None:
        existing_ranges = [(c.char_start, c.char_end) for c in candidates]
        for pat in (_CJK_MD_RE, _KOREAN_MD_RE):
            for m in pat.finditer(doc_text):
                if any(s <= m.start() and m.end() <= e for s, e in existing_ranges):
                    continue
                _add(
                    m.start(),
                    m.end(),
                    _safe_date(doc_year, int(m.group("m")), int(m.group("d"))),
                    transform="year_inferred",
                    meta={"inferred_year": doc_year},
                )

    # 4. Written month names (MDY and DMY across EN/PT/ES/FR/IT/DE/ID/PL)
    for m in _WRITTEN_MDY_RE.finditer(doc_text):
        mon = _lookup_month(m.group("mon"))
        if mon is not None:
            _add(m.start(), m.end(), _safe_date(int(m.group("y")), mon, int(m.group("d"))))
    for m in _WRITTEN_DMY_RE.finditer(doc_text):
        mon = _lookup_month(m.group("mon"))
        if mon is not None:
            _add(m.start(), m.end(), _safe_date(int(m.group("y")), mon, int(m.group("d"))))

    # 5. Slash, dot, and dash DMY/MDY dates
    for sep_kind, pat in (("slash", _DMY_SLASH_RE), ("dot", _DMY_DOT_RE), ("dash", _DMY_DASH_RE)):
        for m in pat.finditer(doc_text):
            p1, p2 = int(m.group("p1")), int(m.group("p2"))
            y, tf = _convert_year(int(m.group("y")))
            if p1 > 12 and p2 <= 12:
                _add(m.start(), m.end(), _safe_date(y, p2, p1), transform=tf, meta={"order": "dmy"})
            elif p2 > 12 and p1 <= 12:
                _add(m.start(), m.end(), _safe_date(y, p1, p2), transform=tf, meta={"order": "mdy"})
            elif p1 == p2 and p1 <= 12:
                _add(m.start(), m.end(), _safe_date(y, p1, p2), transform=tf, meta={"order": "symmetric"})
            elif p1 <= 12 and p2 <= 12:
                # Ambiguous numeric date (e.g. 05/03/2026)
                if sep_kind == "dot" or tf == "buddhist_era":
                    # Dot dates (DD.MM.YYYY) and Thai Buddhist dates are strongly DMY
                    _add(
                        m.start(),
                        m.end(),
                        _safe_date(y, p2, p1),
                        transform=tf,
                        is_ambiguous=False,
                        meta={"order": "dmy_convention"},
                    )
                elif date_order_policy == "dayfirst":
                    _add(m.start(), m.end(), _safe_date(y, p2, p1), transform=tf, is_ambiguous=False)
                elif date_order_policy == "monthfirst":
                    _add(m.start(), m.end(), _safe_date(y, p1, p2), transform=tf, is_ambiguous=False)
                else:
                    # Emit ambiguous candidate(s) explicitly marked is_ambiguous=True
                    primary_dmy = order_hint == "dayfirst"
                    d_dmy = _safe_date(y, p2, p1)
                    d_mdy = _safe_date(y, p1, p2)
                    if primary_dmy:
                        _add(m.start(), m.end(), d_dmy, transform=tf, is_ambiguous=True, meta={"order": "dmy_ambiguous"})
                        _add(m.start(), m.end(), d_mdy, transform="locale_alt", is_ambiguous=True, meta={"order": "mdy_ambiguous"})
                    else:
                        _add(m.start(), m.end(), d_mdy, transform=tf, is_ambiguous=True, meta={"order": "mdy_ambiguous"})
                        _add(m.start(), m.end(), d_dmy, transform="locale_alt", is_ambiguous=True, meta={"order": "dmy_ambiguous"})

    # 6. Relative date expressions (requires explicit reference_date)
    if allow_relative and ref_dt is not None:
        for pat in (_REL_DAYS_EN_RE, _REL_DAYS_PT_RE):
            for m in pat.finditer(doc_text):
                n = int(m.group("n"))
                unit = _strip_accents(m.group("unit")).lower()
                direction = _strip_accents(m.group("dir")).lower()
                mult = 7 if unit.startswith(("week", "semana")) else 1
                sign = -1 if direction.startswith(("before", "prior", "antes")) else 1
                target_dt = ref_dt + timedelta(days=sign * n * mult)
                _add(
                    m.start(),
                    m.end(),
                    target_dt,
                    transform="relative_date",
                    meta={"reference_date": ref_dt.isoformat(), "offset_days": sign * n * mult},
                )
        for m in _REL_SIMPLE_RE.finditer(doc_text):
            kw = _strip_accents(m.group("kw")).lower()
            offset = -1 if kw in {"yesterday", "ontem"} else (1 if kw in {"tomorrow", "amanha"} else 0)
            _add(
                m.start(),
                m.end(),
                ref_dt + timedelta(days=offset),
                transform="relative_date",
                meta={"reference_date": ref_dt.isoformat(), "offset_days": offset},
            )

    candidates.sort(key=lambda c: (c.char_start, c.char_end, c.transform))
    return candidates


def normalize_target_number(raw: Any, decimals: int | None = None) -> tuple[str | None, str | None]:
    """Normalize a ground-truth or predicted numeric value into canonical Decimal string."""
    if isinstance(raw, bool):
        return None, "boolean_not_number"
    if isinstance(raw, (int, Decimal)):
        d = Decimal(raw)
    elif isinstance(raw, float):
        d = Decimal(str(raw))
    elif isinstance(raw, str):
        d, _, err = parse_number_string(raw)
        if err is not None or d is None:
            return None, err or "invalid_number"
    else:
        return None, "unsupported_number_type"
    if decimals is not None:
        try:
            d = d.quantize(Decimal(10) ** -decimals)
        except InvalidOperation:
            pass
    return _canonical_decimal_str(d), None


def normalize_target_date(raw: Any, reference_date: str | None = None) -> tuple[str | None, str | None]:
    """Normalize a ground-truth or predicted date into ISO YYYY-MM-DD."""
    if isinstance(raw, date):
        return raw.isoformat(), None
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty_date"
    text = raw.strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ].*)?$", text)
    if m:
        dt = _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if dt is not None:
            return dt.isoformat(), None
    cands = extract_date_candidates(text, reference_date=reference_date, allow_relative=True)
    if not cands:
        return None, f"unparseable_date:{text!r}"
    if cands[0].is_ambiguous:
        return None, f"ambiguous_date:{text!r}"
    return cands[0].normalized_value, None


def infer_unit_from_spec(spec: FieldSpec) -> str | None:
    """Return explicit spec.unit or infer a deterministic target unit from field name/instructions."""
    if spec.unit:
        return spec.unit
    name_low = spec.name.lower()
    if name_low.endswith("_kg"):
        return "kg"
    if name_low.endswith("_grams") or name_low.endswith("_g"):
        return "g"
    if name_low.endswith("_days"):
        return "days"
    if name_low.endswith("_hours"):
        return "hours"
    instr_low = _strip_accents(spec.instructions.lower())
    if "to kilograms" in instr_low or "in kilograms" in instr_low or "em quilogramas" in instr_low:
        return "kg"
    if "in days" in instr_low or "em dias" in instr_low:
        return "days"
    return None


def strict_values_match(
    spec: FieldSpec,
    expected: FieldLabel,
    predicted: Any,
    pred_status: ValueStatus,
    *,
    reference_date: str | None = None,
    abstained: bool = False,
    exact_decimal: bool = True,
) -> bool:
    """Strict System 1 matcher: never conflates AMBIGUOUS with MISSING/NULL, never credits abstention as present."""
    if abstained:
        return False
    if pred_status in {ValueStatus.FAILED_EXTRACTION, ValueStatus.UNSUPPORTED}:
        return False

    # Ambiguous is a distinct state from missing/explicit_null
    if expected.status == ValueStatus.AMBIGUOUS:
        return pred_status == ValueStatus.AMBIGUOUS
    if pred_status == ValueStatus.AMBIGUOUS:
        return False

    exp_absent = expected.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or expected.value is None
    pred_absent = pred_status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or predicted is None
    if exp_absent and pred_absent:
        return True
    if exp_absent != pred_absent:
        return False

    if spec.type == FieldType.NUMBER:
        e_str, e_err = normalize_target_number(expected.value, decimals=spec.decimals)
        p_str, p_err = normalize_target_number(predicted, decimals=spec.decimals)
        if e_err or p_err or e_str is None or p_str is None:
            return False
        if exact_decimal:
            return Decimal(e_str) == Decimal(p_str)
        return abs(Decimal(e_str) - Decimal(p_str)) <= Decimal("0.01")

    if spec.type == FieldType.DATE:
        e_iso, e_err = normalize_target_date(expected.value, reference_date=reference_date)
        p_iso, p_err = normalize_target_date(predicted, reference_date=reference_date)
        return not e_err and not p_err and e_iso == p_iso

    if spec.type == FieldType.BOOLEAN:
        if isinstance(expected.value, bool) and isinstance(predicted, bool):
            return expected.value is predicted
        return str(expected.value).strip().lower() == str(predicted).strip().lower()

    if spec.type == FieldType.ENUM:
        exp_cands = [expected.value, *expected.accepted_alternatives]
        p_norm = " ".join(str(predicted).split()).casefold()
        return any(" ".join(str(c).split()).casefold() == p_norm for c in exp_cands if c is not None)

    if spec.type == FieldType.TEXT:
        exp_cands = [expected.value, *expected.accepted_alternatives]
        p_norm = " ".join(str(predicted).split()).casefold()
        return any(" ".join(str(c).split()).casefold() == p_norm for c in exp_cands if c is not None)

    return False
