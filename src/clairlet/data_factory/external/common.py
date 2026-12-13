"""Shared utilities, historical eval screening, and deterministic evidence verification
for Clairlet Phase 19 external dataset acquisition and conversion.

Safety invariants:
- Never accesses sealed canonical test files (`canonical.*`, `test_*.jsonl`).
- All IDs, hashes, and sampling are deterministic.
- Pure-Python at import time; optional HF/pyarrow imports happen lazily when reading remote/parquet data.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import is_valid_iso_date, validate_slot_semantics
from clairlet.data_factory.schema import (
    EvidenceSpanRecord,
    Phase19SlotRecord,
    infer_observability_state,
)
from clairlet.research.manifest_audit import (
    audit_historical_lineage,
    normalize_doc_text,
)

# Forbidden filenames we must never open under any circumstance
FORBIDDEN_SEALED_NAMES: frozenset[str] = frozenset(
    {
        "canonical.parquet",
        "canonical.jsonl",
        "test_sft.jsonl",
        "test_distill.jsonl",
        "test_field_level.jsonl",
        "test_head_targets.jsonl",
    }
)

HTML_TAG_RE = re.compile(r"<\s*/?\s*[A-Za-z][^>]*>")
SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")
WORD_RE = re.compile(r"[A-Za-z0-9]+")
NUMBER_SURFACE_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?![A-Za-z0-9_])"
)

MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

NUMBER_WORDS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "thousand": 1000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "with",
        "by",
        "from",
        "as",
        "about",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "between",
        "under",
        "over",
        "out",
        "up",
        "down",
        "off",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "they",
        "them",
        "their",
        "there",
        "he",
        "him",
        "his",
        "she",
        "her",
        "we",
        "us",
        "our",
        "you",
        "your",
        "who",
        "whom",
        "which",
        "what",
        "when",
        "where",
        "why",
        "how",
        "not",
        "no",
        "yes",
        "same",
        "still",
        "ever",
        "any",
        "all",
        "both",
        "each",
        "some",
        "more",
        "most",
        "other",
        "such",
        "only",
        "own",
        "so",
        "very",
        "just",
    }
)


def make_stable_id(*parts: str) -> str:
    """Deterministic SHA-256 hex ID from ordered string parts."""
    payload = "\x1f".join(str(p) for p in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def make_doc_id(source_dataset: str, language: str, key: str, document_text: str) -> str:
    """Deterministic source-qualified document ID."""
    digest = hashlib.sha256(f"{source_dataset}:{language}:{key}:{document_text}".encode("utf-8")).hexdigest()
    return f"{source_dataset}:{digest}"


def slugify_field_name(raw: str, *, fallback: str = "field") -> str:
    """Normalize arbitrary schema/column name to a safe snake_case Flash field identifier."""
    cleaned = SLUG_RE.sub("_", unicodedata.normalize("NFKC", str(raw))).strip("_").lower()
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = f"f_{cleaned}"
    return cleaned[:48]


def normalize_title_key(title: str) -> str:
    """Normalize a Wikipedia or document title for cross-dataset family/eval screening."""
    text = unicodedata.normalize("NFKC", str(title)).replace("_", " ").casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def content_tokens(text: str, *, min_len: int = 3) -> set[str]:
    """Extract lowercase alphanumeric non-stopword content tokens."""
    out: set[str] = set()
    for tok in WORD_RE.findall(unicodedata.normalize("NFKC", text).casefold()):
        if len(tok) >= min_len and tok not in STOPWORDS:
            out.add(tok)
    return out


def has_html_markup(text: str) -> bool:
    """Return True if text appears to contain raw HTML tags."""
    return bool(HTML_TAG_RE.search(text))


def find_evidence_span(
    document_text: str,
    target_text: str,
    *,
    case_insensitive: bool = True,
    start_from: int = 0,
    prefer_near: int | None = None,
) -> EvidenceSpanRecord | None:
    """Find an exact character span in `document_text` matching `target_text`.

    Always returns `EvidenceSpanRecord` whose `.text == document_text[start:end]`.
    """
    needle = str(target_text).strip()
    if not needle:
        return None

    # 1. Exact case-sensitive match(es)
    matches: list[int] = []
    pos = document_text.find(needle, start_from)
    while pos != -1:
        matches.append(pos)
        pos = document_text.find(needle, pos + 1)

    if matches:
        chosen = (
            min(matches, key=lambda idx: abs(idx - prefer_near))
            if prefer_near is not None
            else matches[0]
        )
        end = chosen + len(needle)
        return EvidenceSpanRecord(start=chosen, end=end, text=document_text[chosen:end])

    # 2. Case-insensitive exact-length fallback (preserves original document casing in span.text)
    if case_insensitive:
        doc_lower = document_text.lower()
        needle_lower = needle.lower()
        if len(doc_lower) == len(document_text):
            ci_matches: list[int] = []
            pos = doc_lower.find(needle_lower, start_from)
            while pos != -1:
                ci_matches.append(pos)
                pos = doc_lower.find(needle_lower, pos + 1)
            if ci_matches:
                chosen = (
                    min(ci_matches, key=lambda idx: abs(idx - prefer_near))
                    if prefer_near is not None
                    else ci_matches[0]
                )
                end = chosen + len(needle_lower)
                return EvidenceSpanRecord(start=chosen, end=end, text=document_text[chosen:end])

    # 3. Whitespace-collapsed regex match (e.g., multi-space OCR/detokenization differences)
    parts = needle.split()
    if len(parts) >= 2:
        pattern = r"\s+".join(re.escape(p) for p in parts)
        flags = re.IGNORECASE if case_insensitive else 0
        m = re.search(pattern, document_text[start_from:], flags=flags)
        if m is not None:
            s = start_from + m.start()
            e = start_from + m.end()
            return EvidenceSpanRecord(start=s, end=e, text=document_text[s:e])

    return None


def extract_numeric_mentions(document_text: str) -> list[tuple[float, EvidenceSpanRecord]]:
    """Extract explicit numeric values (digits and standalone number words) with exact spans."""
    mentions: list[tuple[float, EvidenceSpanRecord]] = []
    for m in NUMBER_SURFACE_RE.finditer(document_text):
        raw = m.group(1)
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        if math.isfinite(val):
            mentions.append(
                (val, EvidenceSpanRecord(start=m.start(1), end=m.end(1), text=document_text[m.start(1) : m.end(1)]))
            )

    # Also capture simple standalone number words (zero..ninety)
    word_pat = re.compile(
        r"\b(" + "|".join(sorted(k for k, v in NUMBER_WORDS.items() if v <= 90)) + r")\b",
        re.IGNORECASE,
    )
    for m in word_pat.finditer(document_text):
        w = m.group(1).lower()
        val = float(NUMBER_WORDS[w])
        mentions.append(
            (val, EvidenceSpanRecord(start=m.start(1), end=m.end(1), text=document_text[m.start(1) : m.end(1)]))
        )
    return mentions


def find_numeric_evidence_span(
    document_text: str,
    target_value: int | float,
    *,
    tol: float = 1e-6,
) -> EvidenceSpanRecord | None:
    """Find an explicit numeric mention in `document_text` matching `target_value`."""
    if isinstance(target_value, bool) or not math.isfinite(float(target_value)):
        return None
    target_f = float(target_value)
    for val, span in extract_numeric_mentions(document_text):
        if abs(val - target_f) <= tol:
            return span
    return None


def parse_surface_date_to_iso(raw: str) -> str | None:
    """Parse an unambiguous calendar date string (with year, month, and day) to YYYY-MM-DD."""
    s = unicodedata.normalize("NFKC", str(raw)).strip()
    if not s:
        return None
    if is_valid_iso_date(s):
        return s

    # ISO timestamp prefix YYYY-MM-DD[T ]...
    m_iso = re.match(r"^(\d{4}-\d{2}-\d{2})(?:[T\s].*)?$", s)
    if m_iso and is_valid_iso_date(m_iso.group(1)):
        return m_iso.group(1)

    # Month Day, Year (e.g., "May 14, 1998" or "May 14 1998")
    m_mdy = re.match(r"^([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})$", s)
    if m_mdy:
        month = MONTH_MAP.get(m_mdy.group(1).lower())
        if month is not None:
            try:
                return dt.date(int(m_mdy.group(3)), month, int(m_mdy.group(2))).isoformat()
            except ValueError:
                return None

    # Day Month Year (e.g., "14 May 1998" or "14 May, 1998")
    m_dmy = re.match(r"^(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\.?,?\s+(\d{4})$", s)
    if m_dmy:
        month = MONTH_MAP.get(m_dmy.group(2).lower())
        if month is not None:
            try:
                return dt.date(int(m_dmy.group(3)), month, int(m_dmy.group(1))).isoformat()
            except ValueError:
                return None

    return None


def find_date_evidence_span(document_text: str, iso_date: str) -> EvidenceSpanRecord | None:
    """Verify an ISO YYYY-MM-DD date against explicit calendar mentions in `document_text`."""
    if not is_valid_iso_date(iso_date):
        return None
    direct = find_evidence_span(document_text, iso_date, case_insensitive=False)
    if direct is not None:
        return direct

    parsed = dt.date.fromisoformat(iso_date)
    year = str(parsed.year)
    day = str(parsed.day)
    day_padded = f"{parsed.day:02d}"
    month_names = [k for k, v in MONTH_MAP.items() if v == parsed.month]
    month_alt = "|".join(re.escape(m) for m in sorted(month_names, key=len, reverse=True))
    day_alt = f"(?:{re.escape(day_padded)}|{re.escape(day)})(?:st|nd|rd|th)?"
    patterns = [
        rf"\b(?:{month_alt})\.?\s+{day_alt},?\s+{year}\b",
        rf"\b{day_alt}\s+(?:{month_alt})\.?,?\s+{year}\b",
        rf"\b{year}[/-]{parsed.month:02d}[/-]{parsed.day:02d}\b",
    ]
    for pat in patterns:
        m = re.search(pat, document_text, re.IGNORECASE)
        if m is not None:
            return EvidenceSpanRecord(start=m.start(), end=m.end(), text=document_text[m.start() : m.end()])
    return None


@dataclass
class HistoricalEvalScreen:
    """Screens external candidate records against historical evaluation documents and Wikipedia titles.

    Never reads sealed canonical test files.
    """

    eval_normalized_texts: set[str] = field(default_factory=set)
    eval_record_ids: set[str] = field(default_factory=set)
    eval_document_ids: set[str] = field(default_factory=set)
    eval_title_keys: set[str] = field(default_factory=set)
    eval_text_prefixes: set[str] = field(default_factory=set)
    audited_files: list[str] = field(default_factory=list)

    @classmethod
    def from_repo(cls, repo_root: Path) -> HistoricalEvalScreen:
        """Build complete historical eval screen from repo artifacts (strictly non-test)."""
        screen = cls()

        # 1. Historical lineage (Phases 4–12 non-test)
        try:
            lineage = audit_historical_lineage(repo_root)
            screen.eval_normalized_texts.update(lineage.normalized_texts)
            screen.eval_record_ids.update(lineage.record_ids)
            screen.eval_document_ids.update(lineage.document_ids)
            for rec in lineage.records_by_id.values():
                title = rec.provenance.get("source_title")
                if title:
                    tk = normalize_title_key(str(title))
                    if tk:
                        screen.eval_title_keys.add(tk)
                norm = normalize_doc_text(rec.document_text)
                if len(norm) >= 80:
                    screen.eval_text_prefixes.add(norm[:120])
            screen.audited_files.append("audit_historical_lineage(non-test)")
        except Exception as exc:  # noqa: BLE001
            # Record cleanly if running in isolated test fixture directory without full repo artifacts
            screen.audited_files.append(f"audit_historical_lineage_skipped:{type(exc).__name__}")

        # 2. Phase 16 eval splits (search, calibration, confirmation — NEVER test)
        eval_jsonl_paths = [
            repo_root / "data/phase16/splits/search.jsonl",
            repo_root / "data/phase16/splits/calibration.jsonl",
            repo_root / "data/phase16/splits/confirmation.jsonl",
            repo_root / "data/phase18/pools/squad_confirmation.jsonl",
            repo_root / "data/phase18/pools/mining_probe.jsonl",
        ]
        for path in eval_jsonl_paths:
            if path.name in FORBIDDEN_SEALED_NAMES or path.name.startswith("test_"):
                raise ValueError(f"Refusing to access forbidden sealed test artifact: {path}")
            if not path.is_file():
                continue
            screen.audited_files.append(str(path.relative_to(repo_root)))
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("split") == "test":
                        raise ValueError(f"Sealed test record encountered in {path}")
                    rid = row.get("record_id")
                    did = row.get("document_id")
                    if rid:
                        screen.eval_record_ids.add(str(rid))
                    if did:
                        screen.eval_document_ids.add(str(did))
                    doc = row.get("document_text")
                    if isinstance(doc, str) and doc.strip():
                        norm = normalize_doc_text(doc)
                        screen.eval_normalized_texts.add(norm)
                        if len(norm) >= 80:
                            screen.eval_text_prefixes.add(norm[:120])
                    prov = row.get("provenance") or {}
                    title = prov.get("source_title") if isinstance(prov, dict) else None
                    if title:
                        tk = normalize_title_key(str(title))
                        if tk:
                            screen.eval_title_keys.add(tk)
                    sg = row.get("split_group_id") or row.get("family_key")
                    if isinstance(sg, str) and ":" in sg:
                        tail = sg.rsplit(":", 1)[-1]
                        tk = normalize_title_key(tail)
                        if tk and (len(tk) >= 4 or (len(tk) >= 2 and not tk.isascii())):
                            screen.eval_title_keys.add(tk)

        return screen

    def overlap_reason(
        self,
        *,
        document_text: str,
        title: str | None = None,
        record_id: str | None = None,
        document_id: str | None = None,
        check_title: bool = True,
    ) -> str | None:
        """Return a concrete rejection reason if the candidate overlaps historical eval data."""
        if record_id and record_id in self.eval_record_ids:
            return "historical_eval_record_id_overlap"
        if document_id and document_id in self.eval_document_ids:
            return "historical_eval_document_id_overlap"
        norm = normalize_doc_text(document_text)
        if norm in self.eval_normalized_texts:
            return "historical_eval_document_text_overlap"
        if len(norm) >= 80 and norm[:120] in self.eval_text_prefixes:
            return "historical_eval_document_prefix_overlap"
        if check_title and title:
            tk = normalize_title_key(title)
            if tk and (len(tk) >= 4 or (len(tk) >= 2 and not tk.isascii())) and tk in self.eval_title_keys:
                return f"historical_eval_title_family_overlap:{tk}"
        return None


@dataclass
class SourceConversionStats:
    """Accounting metrics for one external dataset source."""

    source_key: str
    source_dataset: str
    source_revision: str
    source_split: str
    source_license: str
    commercial_allowed: bool
    redistribution_allowed: bool
    rights_notes: str
    downloaded: int = 0
    candidate: int = 0
    admitted: int = 0
    quarantined: int = 0
    rejected: int = 0
    eval_screened_out: int = 0
    rejection_reasons: dict[str, int] = field(default_factory=dict)
    quarantine_reasons: dict[str, int] = field(default_factory=dict)

    def note_reject(self, reason: str) -> None:
        self.rejected += 1
        self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1

    def note_quarantine(self, reason: str) -> None:
        self.quarantined += 1
        self.quarantine_reasons[reason] = self.quarantine_reasons.get(reason, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_key": self.source_key,
            "source_dataset": self.source_dataset,
            "source_revision": self.source_revision,
            "source_split": self.source_split,
            "source_license": self.source_license,
            "commercial_allowed": self.commercial_allowed,
            "redistribution_allowed": self.redistribution_allowed,
            "rights_notes": self.rights_notes,
            "downloaded": self.downloaded,
            "candidate": self.candidate,
            "admitted": self.admitted,
            "quarantined": self.quarantined,
            "rejected": self.rejected,
            "eval_screened_out": self.eval_screened_out,
            "rejection_reasons": dict(sorted(self.rejection_reasons.items())),
            "quarantine_reasons": dict(sorted(self.quarantine_reasons.items())),
        }


@dataclass
class ExternalSourceResult:
    """Complete output of converting one external dataset source."""

    stats: SourceConversionStats
    admitted: list[dict[str, Any]] = field(default_factory=list)
    quarantined: list[dict[str, Any]] = field(default_factory=list)
    rejected: list[dict[str, Any]] = field(default_factory=list)


def build_slot_dict(
    *,
    record_id: str,
    document_id: str,
    source_record_id: str,
    source_dataset: str,
    source_revision: str,
    source_split: str,
    source_license: str,
    commercial_allowed: bool,
    redistribution_allowed: bool,
    document_text: str,
    field_name: str,
    field_type: str,
    field_instructions: str,
    field_spec: dict[str, Any],
    expected_status: str,
    expected_value: Any,
    evidence_spans: list[EvidenceSpanRecord],
    language: str,
    document_genre: str,
    semantic_skill: str,
    semantic_skills: list[str] | None = None,
    schema_family: str,
    family_key: str,
    annotation_provenance: str,
    admission_tier: str,
    verification_method: str,
    verification_tier: str,
    reservoir_category: str,
    pool_origin: str,
    partition_role: str = "train",
    difficulty: str = "medium",
    accepted_alternatives: list[Any] | None = None,
    reference_date: str | None = None,
    quarantine_reason: str | None = None,
    rejection_reason: str | None = None,
    provenance: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Construct and semantically validate a canonical Phase19SlotRecord dict."""
    obs = infer_observability_state(
        field_type=field_type,
        expected_status=expected_status,
        expected_value=expected_value,
    )
    rec = Phase19SlotRecord(
        record_id=record_id,
        document_id=document_id,
        source_record_id=source_record_id,
        source_dataset=source_dataset,
        source_revision=source_revision,
        source_split=source_split,
        source_license=source_license,
        commercial_allowed=commercial_allowed,
        redistribution_allowed=redistribution_allowed,
        document_text=document_text,
        reference_date=reference_date,
        field_name=field_name,
        field_type=field_type,
        field_instructions=field_instructions,
        field_spec=field_spec,
        expected_status=expected_status,
        expected_value=expected_value,
        observability_state=obs,
        accepted_alternatives=accepted_alternatives or [],
        evidence_spans=evidence_spans,
        language=language,
        document_genre=document_genre,
        semantic_skill=semantic_skill,
        semantic_skills=semantic_skills or [semantic_skill],
        schema_family=schema_family,
        source_family=family_key,
        family_key=family_key,
        difficulty=difficulty,
        annotation_provenance=annotation_provenance,
        admission_tier=admission_tier,
        verification_method=verification_method,
        verification_tier=verification_tier,
        partition_role=partition_role,
        reservoir_category=reservoir_category,
        pool_origin=pool_origin,
        quarantine_reason=quarantine_reason,
        rejection_reason=rejection_reason,
        provenance=provenance or {},
    )
    errors = validate_slot_semantics(rec)
    if errors:
        return None, errors
    return rec.to_slot_dict(), []
