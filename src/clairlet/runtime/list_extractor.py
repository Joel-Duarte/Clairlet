"""General deterministic explicit-pattern list extraction governed by machine-readable contracts.

Deterministic routing is permitted ONLY when `FieldSpec.constraints["explicit_pattern_list"]`
explicitly sets `"exhaustive": True` and supplies a safe, validated contract specifying
pattern, case sensitivity, boundaries, optional source scope, ordering/duplicate semantics,
and empty-list vs. missing behavior.

Never hardcodes historical benchmark field names or infers patterns from labels.
Semantic list extraction (without an exhaustive explicit-pattern contract) remains on
the independent Flash slot route.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from clairlet.schemas.canonical import CanonicalRecord, FieldSpec

EXPLICIT_LIST_CONTRACT_VERSION = "1.0"
MAX_PATTERN_LENGTH = 256
MAX_SCAN_CHARS = 250_000
DEFAULT_MAX_MATCHES = 256

try:
    import re._parser as _re_parser  # Python 3.11+
except ImportError:  # pragma: no cover
    import sre_parse as _re_parser  # type: ignore[no-redef]


class UnsafeRegexError(ValueError):
    """Raised when a declared regex pattern violates safety / ReDoS guardrails."""


def _ast_has_nested_quantifier(parsed: Any, *, inside_repeat: bool = False) -> bool:
    """Walk parsed regex AST to reject nested quantifiers or backreferences."""
    for op, av in parsed:
        op_name = str(op).split(".")[-1].upper()
        if op_name in {"GROUPREF", "GROUPREF_EXISTS"}:
            raise UnsafeRegexError("Backreferences are forbidden in explicit-pattern list regexes")
        if op_name in {"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"}:
            min_r, max_r, sub = av
            is_unbounded_or_multi = max_r is None or (isinstance(max_r, int) and max_r > 1) or str(max_r) == "MAXREPEAT"
            if inside_repeat and is_unbounded_or_multi:
                return True
            if _ast_has_nested_quantifier(sub, inside_repeat=inside_repeat or is_unbounded_or_multi):
                return True
        elif op_name == "SUBPATTERN":
            # av = (group, add_flags, del_flags, subpattern)
            sub = av[3]
            if _ast_has_nested_quantifier(sub, inside_repeat=inside_repeat):
                return True
        elif op_name == "BRANCH":
            # av = (None, [branch1, branch2, ...])
            for branch in av[1]:
                if _ast_has_nested_quantifier(branch, inside_repeat=inside_repeat):
                    return True
        elif op_name in {"ASSERT", "ASSERT_NOT"}:
            if _ast_has_nested_quantifier(av[1], inside_repeat=inside_repeat):
                return True
    return False


def validate_safe_regex_pattern(pattern: str) -> None:
    """Validate regex length, syntax, and absence of catastrophic backtracking constructs."""
    if not isinstance(pattern, str) or not pattern.strip():
        raise UnsafeRegexError("Pattern must be a non-empty string")
    if len(pattern) > MAX_PATTERN_LENGTH:
        raise UnsafeRegexError(
            f"Pattern length {len(pattern)} exceeds safety limit {MAX_PATTERN_LENGTH}"
        )
    try:
        parsed = _re_parser.parse(pattern)
    except re.error as exc:
        raise UnsafeRegexError(f"Invalid regex syntax: {exc}") from exc
    if _ast_has_nested_quantifier(parsed):
        raise UnsafeRegexError(
            f"Nested quantifier detected in regex pattern (ReDoS risk): {pattern!r}"
        )


def is_exhaustive_explicit_pattern_list(spec: FieldSpec) -> bool:
    """Return True iff `spec` declares a trusted exhaustive explicit-pattern list contract."""
    if spec.type.value != "list":
        return False
    cfg = spec.constraints.get("explicit_pattern_list")
    if not isinstance(cfg, dict):
        return False
    return bool(cfg.get("exhaustive") is True and isinstance(cfg.get("pattern"), str) and cfg["pattern"].strip())


@dataclass
class ScopeSegment:
    """A slice of `document_text` preserving exact character offsets."""

    text: str
    char_offset: int
    row_index: int | None = None


def _resolve_scope_segments(document: str, scope: dict[str, Any] | None) -> tuple[bool, list[ScopeSegment]]:
    """Resolve declared source scope to exact offset-preserving segments.

    Returns `(scope_resolved, segments)`. If a required structural scope
    (`section_header`, `table_column`) is absent in the document, returns `(False, [])`
    so the caller never silently falls back to whole-document scanning.
    """
    if not scope or scope.get("type", "full_document") == "full_document":
        return True, [ScopeSegment(text=document, char_offset=0)]

    stype = str(scope["type"])
    if stype == "section_header":
        start_header = str(scope["start_header"])
        stop_headers = [str(h) for h in scope.get("stop_headers", [])]
        flags = 0 if scope.get("case_sensitive", True) else re.IGNORECASE
        m_start = re.search(re.escape(start_header), document, flags)
        if m_start is None:
            return False, []
        body_start = m_start.end()
        body_end = len(document)
        for sh in stop_headers:
            m_stop = re.search(re.escape(sh), document[body_start:], flags)
            if m_stop is not None:
                body_end = min(body_end, body_start + m_stop.start())
        return True, [ScopeSegment(text=document[body_start:body_end], char_offset=body_start)]

    if stype == "line_prefix":
        prefixes = [str(p) for p in scope.get("prefixes", [])]
        exclude_prefixes = [str(p) for p in scope.get("exclude_prefixes", [])]
        case_sens = bool(scope.get("case_sensitive", True))
        segments: list[ScopeSegment] = []
        cursor = 0
        for line in document.splitlines(keepends=True):
            stripped = line.lstrip()
            leading = len(line) - len(stripped)
            cmp_line = stripped if case_sens else stripped.casefold()
            excl = any(
                cmp_line.startswith(ep if case_sens else ep.casefold()) for ep in exclude_prefixes
            )
            if not excl:
                matched_pref = next(
                    (
                        p
                        for p in prefixes
                        if cmp_line.startswith(p if case_sens else p.casefold())
                    ),
                    None,
                )
                if matched_pref is not None:
                    content_start = cursor + leading + len(matched_pref)
                    segments.append(
                        ScopeSegment(
                            text=line[leading + len(matched_pref) :],
                            char_offset=content_start,
                        )
                    )
            cursor += len(line)
        return bool(segments), segments

    if stype == "table_column":
        target_col = str(scope["header"]).strip()
        filter_col = str(scope["filter_column"]).strip() if scope.get("filter_column") else None
        filter_eq = str(scope["filter_equals"]).strip() if scope.get("filter_equals") is not None else None
        case_sens = bool(scope.get("case_sensitive", True))

        lines = document.splitlines(keepends=True)
        offsets: list[int] = []
        pos = 0
        for line in lines:
            offsets.append(pos)
            pos += len(line)

        def _split_pipe_cells(line: str, line_offset: int) -> list[tuple[str, int]]:
            # Return [(cell_text, absolute_char_start_of_cell_text)]
            parts: list[tuple[str, int]] = []
            pipe_positions = [i for i, ch in enumerate(line) if ch == "|"]
            if len(pipe_positions) < 2:
                return []
            for a, b in zip(pipe_positions[:-1], pipe_positions[1:], strict=True):
                raw_cell = line[a + 1 : b]
                lead = len(raw_cell) - len(raw_cell.lstrip())
                parts.append((raw_cell.strip(), line_offset + a + 1 + lead))
            return parts

        header_idx: int | None = None
        target_col_idx: int | None = None
        filter_col_idx: int | None = None

        for i, line in enumerate(lines):
            if "|" not in line:
                continue
            cells = _split_pipe_cells(line, offsets[i])
            if not cells:
                continue
            headers = [c[0] if case_sens else c[0].casefold() for c in cells]
            t_key = target_col if case_sens else target_col.casefold()
            if t_key in headers:
                header_idx = i
                target_col_idx = headers.index(t_key)
                if filter_col is not None:
                    f_key = filter_col if case_sens else filter_col.casefold()
                    if f_key not in headers:
                        return False, []
                    filter_col_idx = headers.index(f_key)
                break

        if header_idx is None or target_col_idx is None:
            return False, []

        segments = []
        row_num = 0
        for j in range(header_idx + 1, len(lines)):
            line = lines[j]
            if "|" not in line:
                if segments:
                    break
                continue
            cells = _split_pipe_cells(line, offsets[j])
            if not cells:
                continue
            # Skip markdown separator rows like | --- | --- |
            if all(re.fullmatch(r"[:\-\s]+", c[0]) for c in cells if c[0]):
                continue
            if target_col_idx >= len(cells):
                continue
            if filter_col_idx is not None:
                if filter_col_idx >= len(cells):
                    continue
                cell_val = cells[filter_col_idx][0]
                lhs = cell_val if case_sens else cell_val.casefold()
                rhs = filter_eq if case_sens else (filter_eq.casefold() if filter_eq is not None else "")
                if lhs != rhs:
                    row_num += 1
                    continue
            cell_text, cell_offset = cells[target_col_idx]
            segments.append(ScopeSegment(text=cell_text, char_offset=cell_offset, row_index=row_num))
            row_num += 1
        return True, segments

    raise ValueError(f"Unsupported explicit-pattern list scope type: {stype!r}")


def _compile_contract_regex(cfg: dict[str, Any]) -> re.Pattern[str]:
    body = str(cfg["pattern"])
    validate_safe_regex_pattern(body)

    boundary = str(cfg.get("boundary", "unicode_word"))
    if boundary == "unicode_word":
        prefix_b, suffix_b = r"(?<!\w)", r"(?!\w)"
    elif boundary == "ascii_word":
        prefix_b, suffix_b = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_])"
    elif boundary == "none":
        prefix_b, suffix_b = "", ""
    else:
        raise ValueError(f"Unsupported boundary mode: {boundary!r}")

    forbid_pre = cfg.get("forbid_preceding")
    forbid_post = cfg.get("forbid_following")
    if forbid_pre is not None:
        validate_safe_regex_pattern(str(forbid_pre))
        prefix_b = f"(?<!{forbid_pre})" + prefix_b
    if forbid_post is not None:
        validate_safe_regex_pattern(str(forbid_post))
        suffix_b = suffix_b + f"(?!{forbid_post})"

    flags = 0 if cfg.get("case_sensitive", True) else re.IGNORECASE
    return re.compile(f"{prefix_b}(?:{body}){suffix_b}", flags)


def extract_explicit_pattern_list(
    record: CanonicalRecord,
    spec: FieldSpec,
) -> dict[str, Any] | None:
    """Execute deterministic explicit-pattern list extraction if contract is exhaustive.

    Returns None when the field does NOT declare an exhaustive explicit-pattern contract
    (or when a required scope cannot be resolved and `fallback_on_unresolved_scope=True`),
    signaling the runtime to route the field through the independent Flash slot path.
    """
    if not is_exhaustive_explicit_pattern_list(spec):
        return None
    cfg = spec.constraints["explicit_pattern_list"]
    doc = record.document_text
    if len(doc) > MAX_SCAN_CHARS:
        raise ValueError(
            f"Document length {len(doc)} exceeds deterministic regex scan cap {MAX_SCAN_CHARS}"
        )

    compiled = _compile_contract_regex(cfg)
    scope = cfg.get("scope")
    resolved, segments = _resolve_scope_segments(doc, scope)
    if not resolved:
        if cfg.get("fallback_on_unresolved_scope", False):
            return None
        empty_behavior = str(cfg.get("empty_behavior", "null"))
        if empty_behavior == "empty_list":
            return {
                "value": [],
                "state": "present",
                "valid": True,
                "spans": [],
                "confidence": 1.0,
                "min_token_prob": 1.0,
                "finish": "deterministic",
                "ids": [],
                "route": "deterministic_explicit_list",
                "scope_resolved": False,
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
            "route": "deterministic_explicit_list",
            "scope_resolved": False,
        }

    delimiter = cfg.get("delimiter")
    validate_cal_date = bool(cfg.get("validate_calendar_date", False))
    deduplicate = bool(cfg.get("deduplicate", False))
    max_matches = int(cfg.get("max_matches", DEFAULT_MAX_MATCHES))
    if spec.max_items is not None:
        max_matches = min(max_matches, int(spec.max_items))

    values: list[str] = []
    spans: list[tuple[int, int]] = []
    row_indices: list[int | None] = []
    seen: set[str] = set()

    for seg in segments:
        if delimiter:
            # Scan delimiter-separated tokens while tracking exact offsets
            cursor = 0
            for raw_piece in seg.text.split(str(delimiter)):
                piece_start = seg.char_offset + cursor
                cursor += len(raw_piece) + len(str(delimiter))
                for m in compiled.finditer(raw_piece):
                    val = m.group(0)
                    if validate_cal_date:
                        try:
                            date.fromisoformat(val)
                        except ValueError:
                            continue
                    if deduplicate and val in seen:
                        continue
                    seen.add(val)
                    values.append(val)
                    spans.append((piece_start + m.start(), piece_start + m.end()))
                    row_indices.append(seg.row_index)
                    if len(values) >= max_matches:
                        break
                if len(values) >= max_matches:
                    break
        else:
            for m in compiled.finditer(seg.text):
                val = m.group(0)
                if validate_cal_date:
                    try:
                        date.fromisoformat(val)
                    except ValueError:
                        continue
                if deduplicate and val in seen:
                    continue
                seen.add(val)
                values.append(val)
                spans.append((seg.char_offset + m.start(), seg.char_offset + m.end()))
                row_indices.append(seg.row_index)
                if len(values) >= max_matches:
                    break
        if len(values) >= max_matches:
            break

    if not values:
        empty_behavior = str(cfg.get("empty_behavior", "null"))
        if empty_behavior == "empty_list":
            return {
                "value": [],
                "state": "present",
                "valid": True,
                "spans": [],
                "confidence": 1.0,
                "min_token_prob": 1.0,
                "finish": "deterministic",
                "ids": [],
                "route": "deterministic_explicit_list",
                "scope_resolved": True,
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
            "route": "deterministic_explicit_list",
            "scope_resolved": True,
        }

    return {
        "value": values,
        "state": "present",
        "valid": True,
        "spans": spans,
        "row_indices": row_indices,
        "confidence": 1.0,
        "min_token_prob": 1.0,
        "finish": "deterministic",
        "ids": [],
        "route": "deterministic_explicit_list",
        "scope_resolved": True,
    }


def extract_list_oracle_candidates(record: CanonicalRecord, spec: FieldSpec) -> list[tuple[str, tuple[int, int]]]:
    """Extract whole-document unscoped regex occurrences for candidate-reach oracle diagnosis only."""
    cfg = spec.constraints.get("explicit_pattern_list")
    if not isinstance(cfg, dict) or not cfg.get("pattern"):
        return []
    compiled = _compile_contract_regex(cfg)
    validate_cal_date = bool(cfg.get("validate_calendar_date", False))
    out: list[tuple[str, tuple[int, int]]] = []
    for m in compiled.finditer(record.document_text):
        val = m.group(0)
        if validate_cal_date:
            try:
                date.fromisoformat(val)
            except ValueError:
                continue
        out.append((val, (m.start(), m.end())))
    return out
