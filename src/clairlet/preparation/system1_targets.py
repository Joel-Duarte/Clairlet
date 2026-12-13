"""Schema compiler, typed target compiler, and batch collator for System 1 Architecture A."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from decimal import Decimal
from enum import IntEnum
from typing import Any

from clairlet.preparation.system1_candidates import (
    CandidateRecord,
    extract_date_candidates,
    extract_number_candidates,
    infer_unit_from_spec,
    normalize_target_date,
    normalize_target_number,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    FieldType,
    ValueStatus,
)

SYSTEM1_SUPPORTED_TYPES: frozenset[FieldType] = frozenset(
    {
        FieldType.TEXT,
        FieldType.NUMBER,
        FieldType.DATE,
        FieldType.BOOLEAN,
        FieldType.ENUM,
    }
)

ROUTE_BY_TYPE: dict[FieldType, str] = {
    FieldType.TEXT: "native_text",
    FieldType.NUMBER: "native_number",
    FieldType.DATE: "native_date",
    FieldType.BOOLEAN: "native_boolean",
    FieldType.ENUM: "native_enum",
}


class ObservabilityClass(IntEnum):
    OBSERVED = 0
    ABSENT = 1
    AMBIGUOUS = 2


@dataclass(frozen=True)
class EnumOptionSpec:
    option_id: str
    label: str
    description: str
    query_text: str


@dataclass(frozen=True)
class SchemaCompilePolicy:
    allow_unit_conversion: bool = True
    allow_relative_dates: bool = True
    allow_year_inferred_dates: bool = True
    date_order_policy: str | None = None
    max_fields: int = 32
    max_span_width: int = 48
    max_candidates: int = 64
    max_enum_options: int = 32


@dataclass(frozen=True)
class CompiledField:
    name: str
    field_id: str
    field_type: FieldType
    supported: bool
    supported_route: str
    instructions: str
    query_text: str
    nullable: bool
    unit: str | None = None
    decimals: int | None = None
    integer: bool | None = None
    minimum: float | None = None
    maximum: float | None = None
    source_only: bool | None = None
    enum_options: tuple[EnumOptionSpec, ...] = ()
    dependencies: tuple[str, ...] = ()
    spec: FieldSpec | None = None


@dataclass(frozen=True)
class CompiledSchema:
    schema_id: str
    fields: tuple[CompiledField, ...]
    by_name: dict[str, CompiledField]
    policy: SchemaCompilePolicy
    dependency_order: tuple[str, ...]
    dependency_errors: dict[str, str] = field(default_factory=dict)

    @property
    def requested_count(self) -> int:
        return len(self.fields)

    @property
    def supported_count(self) -> int:
        return sum(1 for f in self.fields if f.supported)


def _format_enum_options(spec: FieldSpec) -> tuple[EnumOptionSpec, ...]:
    if not spec.enum:
        return ()
    out: list[EnumOptionSpec] = []
    for idx, raw_opt in enumerate(spec.enum):
        if isinstance(raw_opt, dict):
            opt_id = str(raw_opt.get("id", raw_opt.get("value", idx)))
            label = str(raw_opt.get("label", opt_id))
            desc = str(raw_opt.get("description", "")).strip()
        else:
            opt_id = str(raw_opt)
            label = opt_id
            desc = ""
        q = f"{label}: {desc}" if desc else label
        out.append(EnumOptionSpec(option_id=opt_id, label=label, description=desc, query_text=q))
    return tuple(out)


def _build_independent_query_text(spec: FieldSpec, unit: str | None) -> str:
    """Serialize one field query completely independently of sibling fields or field order."""
    parts = [f"field: {spec.name.replace('_', ' ')}", f"type: {spec.type.value}"]
    if spec.instructions.strip():
        parts.append(f"instruction: {spec.instructions.strip()}")
    if unit:
        parts.append(f"unit: {unit}")
    if spec.integer is True:
        parts.append("integer: true")
    if spec.decimals is not None:
        parts.append(f"decimals: {spec.decimals}")
    if spec.minimum is not None:
        parts.append(f"min: {spec.minimum}")
    if spec.maximum is not None:
        parts.append(f"max: {spec.maximum}")
    if not spec.nullable:
        parts.append("nullable: false")
    return " | ".join(parts)


def _stable_field_hash(spec: FieldSpec, query_text: str, enum_opts: tuple[EnumOptionSpec, ...]) -> str:
    payload = {
        "name": spec.name,
        "type": spec.type.value,
        "query_text": query_text,
        "options": [(o.option_id, o.label, o.description) for o in enum_opts],
        "constraints": spec.constraints,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _resolve_dependencies(
    field_names: list[str],
    deps_by_name: dict[str, tuple[str, ...]],
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Topologically sort declared dependencies and detect cycles or unresolved operands."""
    known = set(field_names)
    errors: dict[str, str] = {}
    for fn, deps in deps_by_name.items():
        for dep in deps:
            if dep not in known:
                errors[fn] = f"unresolved_dependency:{dep}"

    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=visited
    order: list[str] = []

    def _dfs(node: str, stack: list[str]) -> bool:
        st = state.get(node, 0)
        if st == 1:
            for item in stack[stack.index(node) :]:
                errors.setdefault(item, f"cyclic_dependency:{node}")
            return False
        if st == 2:
            return True
        state[node] = 1
        ok = True
        for dep in deps_by_name.get(node, ()):
            if dep in known:
                if not _dfs(dep, [*stack, node]):
                    ok = False
        state[node] = 2
        order.append(node)
        return ok

    for fn in field_names:
        if state.get(fn, 0) == 0:
            _dfs(fn, [])

    return tuple(order), errors


def compile_schema(
    fields: dict[str, FieldSpec],
    policy: SchemaCompilePolicy | None = None,
) -> CompiledSchema:
    """Compile caller field specs into an order-independent CompiledSchema."""
    pol = policy or SchemaCompilePolicy()
    compiled: list[CompiledField] = []
    deps_by_name: dict[str, tuple[str, ...]] = {}

    for name, spec in fields.items():
        unit = infer_unit_from_spec(spec) if spec.type == FieldType.NUMBER else spec.unit
        enum_opts = _format_enum_options(spec) if spec.type == FieldType.ENUM else ()
        qtext = _build_independent_query_text(spec, unit)
        fid = _stable_field_hash(spec, qtext, enum_opts)
        raw_deps = spec.constraints.get("depends_on", []) if isinstance(spec.constraints, dict) else []
        deps = tuple(str(d) for d in raw_deps) if isinstance(raw_deps, (list, tuple)) else ()
        deps_by_name[name] = deps

        supported = spec.type in SYSTEM1_SUPPORTED_TYPES
        if spec.type == FieldType.ENUM and len(enum_opts) == 0:
            supported = False
        route = ROUTE_BY_TYPE.get(spec.type, "unsupported") if supported else "unsupported"
        compiled.append(
            CompiledField(
                name=name,
                field_id=fid,
                field_type=spec.type,
                supported=supported,
                supported_route=route,
                instructions=spec.instructions,
                query_text=qtext,
                nullable=spec.nullable,
                unit=unit,
                decimals=spec.decimals,
                integer=spec.integer,
                minimum=spec.minimum,
                maximum=spec.maximum,
                source_only=spec.source_only,
                enum_options=enum_opts,
                dependencies=deps,
                spec=spec,
            )
        )

    dep_order, dep_errors = _resolve_dependencies([f.name for f in compiled], deps_by_name)
    # Schema ID is order-independent (sorted by field_id)
    schema_hash = hashlib.sha256(
        "|".join(sorted(f.field_id for f in compiled)).encode("utf-8")
    ).hexdigest()[:16]
    return CompiledSchema(
        schema_id=schema_hash,
        fields=tuple(compiled),
        by_name={f.name: f for f in compiled},
        policy=pol,
        dependency_order=dep_order,
        dependency_errors=dep_errors,
    )


@dataclass(frozen=True)
class TargetAdmissionPolicy:
    max_doc_tokens: int = 512
    max_query_tokens: int = 64
    max_option_tokens: int = 32
    max_span_width: int = 48
    max_candidates: int = 64
    allow_train_positive_injection: bool = False


@dataclass(frozen=True)
class AlignedCandidate:
    candidate: CandidateRecord
    tok_start: int
    tok_end: int
    in_window: bool


@dataclass
class TypedFieldTarget:
    field_name: str
    field_id: str
    field_type: FieldType
    supported: bool
    query_ids: list[int]
    query_mask: list[int]
    option_ids: list[list[int]] = field(default_factory=list)
    option_masks: list[list[int]] = field(default_factory=list)
    option_labels: list[str] = field(default_factory=list)
    option_lex_feats: list[list[float]] = field(default_factory=list)
    candidates: list[AlignedCandidate] = field(default_factory=list)

    # Supervision targets (-100 = masked / not supervised)
    observability_target: int = -100
    gold_span_pairs: list[tuple[int, int]] = field(default_factory=list)
    gold_candidate_indices: list[int] = field(default_factory=list)
    bool_target: int = -100
    gold_option_indices: list[int] = field(default_factory=list)

    # Diagnostics & provenance
    expected_status: str = "unlabeled"
    expected_value: Any = None
    reach_status: str = "unavailable_annotation"
    has_gold_span_annotation: bool = False
    ambiguous_evidence: bool = False
    out_of_window: bool = False
    over_width_cap: bool = False
    over_candidate_cap: bool = False
    injected_train_positive: bool = False


@dataclass
class TypedExample:
    record_id: str
    document_id: str
    source_dataset: str
    language: str
    split: str
    document_text: str
    reference_date: str | None
    doc_ids: list[int]
    doc_mask: list[int]
    doc_offsets: list[tuple[int, int]]
    doc_truncated: bool
    compiled_schema: CompiledSchema
    field_targets: list[TypedFieldTarget]
    doc_table_pos: list[list[float]] = field(default_factory=list)


def char_span_to_token_span(
    char_start: int,
    char_end: int,
    offsets: list[tuple[int, int]],
    doc_mask: list[int],
) -> tuple[int, int] | None:
    """Map Unicode character span [char_start, char_end) to inclusive token indices (tok_s, tok_e)."""
    if char_end <= char_start:
        return None
    tok_start: int | None = None
    tok_end: int | None = None
    for idx, ((ts, te), mask_val) in enumerate(zip(offsets, doc_mask, strict=True)):
        if mask_val == 0 or te <= ts:
            continue
        if te > char_start and ts < char_end:
            if tok_start is None:
                tok_start = idx
            tok_end = idx
    if tok_start is None or tok_end is None:
        return None
    return tok_start, tok_end


def _find_literal_char_spans(doc_text: str, value: str) -> list[tuple[int, int]]:
    """Find all lawful verbatim/casefold occurrences of value in doc_text with clean boundaries."""
    needle = value.strip()
    if not needle:
        return []
    # 1. Exact substring occurrences first
    escaped = re.escape(needle)
    starts_alnum = needle[0].isalnum()
    ends_alnum = needle[-1].isalnum()
    prefix = r"(?<![0-9A-Za-z_])" if (starts_alnum and needle[0].isascii()) else ""
    suffix = r"(?![0-9A-Za-z_])" if (ends_alnum and needle[-1].isascii()) else ""
    pat = re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)
    spans = [(m.start(), m.end()) for m in pat.finditer(doc_text)]
    if spans:
        return spans
    # 2. Flexible whitespace match
    tokens = needle.split()
    if len(tokens) > 1:
        ws_pat = re.compile(
            f"{prefix}" + r"\s+".join(re.escape(t) for t in tokens) + f"{suffix}",
            re.IGNORECASE,
        )
        spans = [(m.start(), m.end()) for m in ws_pat.finditer(doc_text)]
        if spans:
            return spans
    # 3. Direct casefold substring fallback (for punctuation/non-ASCII boundaries)
    low_doc = doc_text.lower()
    low_n = needle.lower()
    pos = 0
    while True:
        idx = low_doc.find(low_n, pos)
        if idx < 0:
            break
        spans.append((idx, idx + len(low_n)))
        pos = idx + 1
    return spans


def tokenize_with_offsets(
    tokenizer: Any,
    text: str,
    max_length: int,
) -> tuple[list[int], list[int], list[tuple[int, int]], bool]:
    """Tokenize text preserving exact character offsets and reporting truncation."""
    if hasattr(tokenizer, "__call__"):
        try:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
                add_special_tokens=True,
            )
            ids = [int(x) for x in enc["input_ids"]]
            mask = [int(x) for x in enc["attention_mask"]]
            raw_offsets = enc["offset_mapping"]
            offsets = [(int(a), int(b)) for a, b in raw_offsets]
            # Check whether truncation dropped trailing characters
            max_char = max((b for _, b in offsets), default=0)
            truncated = max_char < len(text.rstrip())
            return ids, mask, offsets, truncated
        except TypeError:
            pass
    # Deterministic whitespace fallback tokenizer for unit tests without HF tokenizer
    ids = [2]
    mask = [1]
    offsets = [(0, 0)]
    for m in re.finditer(r"\S+", text):
        if len(ids) >= max_length - 1:
            break
        tok_str = m.group(0)
        tid = (int(hashlib.md5(tok_str.encode("utf-8")).hexdigest()[:6], 16) % 30000) + 10
        ids.append(tid)
        mask.append(1)
        offsets.append((m.start(), m.end()))
    ids.append(1)
    mask.append(1)
    offsets.append((0, 0))
    max_char = max((b for _, b in offsets), default=0)
    truncated = max_char < len(text.rstrip())
    return ids, mask, offsets, truncated


def tokenize_short(tokenizer: Any, text: str, max_length: int) -> tuple[list[int], list[int]]:
    """Tokenize a single independent query or enum option with positions reset."""
    if hasattr(tokenizer, "__call__"):
        try:
            enc = tokenizer(
                text,
                truncation=True,
                max_length=max_length,
                add_special_tokens=True,
            )
            return [int(x) for x in enc["input_ids"]], [int(x) for x in enc["attention_mask"]]
        except TypeError:
            pass
    ids, mask, _, _ = tokenize_with_offsets(tokenizer, text, max_length)
    return ids, mask


def _is_derived_arithmetic_label(spec: FieldSpec, label: FieldLabel) -> bool:
    if spec.type == FieldType.COMPUTE:
        return True
    instr = spec.instructions.lower()
    if any(k in instr for k in ("sum of", "difference between", "total minus", "computed as", "multiply")):
        return True
    if label.solver_name and "arithmetic" in label.solver_name.lower():
        return True
    return False


_NEGATION_OR_SUPERSEDE_RE = re.compile(
    r"\b(?:not|no|never|without|neither|declined|revoked|superseded|initially|previously|"
    r"formerly|originally|earlier|instead|não|nao|nunca|sem|revogado|anteriormente|"
    r"inicialmente|pas|nicht|non|sin)\b",
    re.IGNORECASE,
)


def _compute_doc_table_pos_features(
    doc_text: str,
    doc_offsets: list[tuple[int, int]],
    doc_mask: list[int],
) -> list[list[float]]:
    """Compute 4 deterministic structural coordinates per token: [rel_pos, rel_line, rel_col, after_delim]."""
    doc_len = max(1, len(doc_text))
    lines = doc_text.splitlines(keepends=True) or [doc_text]
    line_starts: list[int] = []
    line_lens: list[int] = []
    delim_pos: list[int] = []
    cursor = 0
    for ln in lines:
        line_starts.append(cursor)
        line_lens.append(max(1, len(ln)))
        # First key-value or table column delimiter on this line
        d_idx = -1
        for ch in (":", "|", "="):
            pos = ln.find(ch)
            if pos >= 0 and (d_idx < 0 or pos < d_idx):
                d_idx = pos
        delim_pos.append(d_idx)
        cursor += len(ln)
    n_lines = max(1, len(line_starts) - 1)

    feats: list[list[float]] = []
    l_ptr = 0
    for (c0, c1), m in zip(doc_offsets, doc_mask, strict=True):
        if m == 0 or c1 <= c0:
            feats.append([0.0, 0.0, 0.0, 0.0])
            continue
        while l_ptr + 1 < len(line_starts) and line_starts[l_ptr + 1] <= c0:
            l_ptr += 1
        col = max(0, c0 - line_starts[l_ptr])
        after_delim = 1.0 if (delim_pos[l_ptr] >= 0 and col > delim_pos[l_ptr]) else 0.0
        feats.append(
            [
                round(min(1.0, c0 / doc_len), 4),
                round(min(1.0, l_ptr / n_lines), 4),
                round(min(1.0, col / line_lens[l_ptr]), 4),
                after_delim,
            ]
        )
    return feats


def _compute_enum_option_lex_feats(doc_text: str, opt: EnumOptionSpec) -> list[float]:
    """Compute 6 order-independent lexical evidence features for one enum option against doc_text."""
    if not doc_text:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    doc_len = max(1, len(doc_text))
    low_doc = doc_text.casefold()

    forms = list(dict.fromkeys([opt.label.strip(), opt.option_id.strip()]))
    exact_spans: list[tuple[int, int]] = []
    norm_spans: list[tuple[int, int]] = []
    for form in forms:
        if not form:
            continue
        for s, e in _find_literal_char_spans(doc_text, form):
            exact_spans.append((s, e))
        norm_form = re.sub(r"[_-]+", " ", form).strip()
        if norm_form and norm_form.casefold() != form.casefold():
            for s, e in _find_literal_char_spans(doc_text, norm_form):
                norm_spans.append((s, e))

    all_spans = sorted(set(exact_spans + norm_spans))
    exact_flag = 1.0 if exact_spans else 0.0
    norm_flag = 1.0 if all_spans else 0.0

    # Token overlap over meaningful words in option label + description
    words = [
        w
        for w in re.findall(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]{3,}", f"{opt.label} {opt.description}".replace("_", " ").casefold())
    ]
    if words:
        tok_overlap = sum(1 for w in words if w in low_doc) / len(words)
    else:
        tok_overlap = 0.0

    count_log = min(1.0, math.log1p(len(all_spans)) / 3.0)
    last_rel_pos = (all_spans[-1][0] / doc_len) if all_spans else 0.0
    # Check if the last mention is preceded within the same clause (up to 48 chars) by a negation/supersession cue
    near_neg = 0.0
    if all_spans:
        s_last = all_spans[-1][0]
        pre = doc_text[max(0, s_last - 48) : s_last]
        clause_pre = re.split(r"[.;!?\n|,]", pre)[-1]
        if _NEGATION_OR_SUPERSEDE_RE.search(clause_pre):
            near_neg = 1.0

    return [
        exact_flag,
        norm_flag,
        round(tok_overlap, 4),
        round(count_log, 4),
        round(last_rel_pos, 4),
        near_neg,
    ]


def compile_targets(
    record: CanonicalRecord,
    tokenizer: Any,
    compiled_schema: CompiledSchema | None = None,
    admission: TargetAdmissionPolicy | None = None,
) -> TypedExample:
    """Compile one CanonicalRecord into a TypedExample with aligned spans, candidates, and strict reach diagnostics."""
    schema = compiled_schema or compile_schema(record.fields)
    adm = admission or TargetAdmissionPolicy()
    doc_text = record.document_text
    doc_ids, doc_mask, doc_offsets, doc_truncated = tokenize_with_offsets(
        tokenizer, doc_text, adm.max_doc_tokens
    )
    # Mark special tokens (0, 0) as non-content for span alignment while keeping doc_mask=1 for encoder attention
    content_mask = [1 if (m == 1 and te > ts) else 0 for m, (ts, te) in zip(doc_mask, doc_offsets, strict=True)]
    doc_table_pos = _compute_doc_table_pos_features(doc_text, doc_offsets, doc_mask)

    # Pre-scan shared date candidates once per document
    has_date_fields = any(cf.field_type == FieldType.DATE for cf in schema.fields)
    raw_date_cands = (
        extract_date_candidates(
            doc_text,
            language=record.language,
            reference_date=record.reference_date,
            allow_relative=schema.policy.allow_relative_dates,
            allow_year_inferred=schema.policy.allow_year_inferred_dates,
            date_order_policy=schema.policy.date_order_policy,
        )
        if has_date_fields
        else []
    )
    # Cache number candidates by (target_unit, decimals)
    num_cand_cache: dict[tuple[str | None, int | None], list[CandidateRecord]] = {}

    def _get_num_cands(unit: str | None, decimals: int | None) -> list[CandidateRecord]:
        key = (unit, decimals)
        if key not in num_cand_cache:
            num_cand_cache[key] = extract_number_candidates(
                doc_text,
                language=record.language,
                target_unit=unit,
                decimals=decimals,
                allow_unit_conversion=schema.policy.allow_unit_conversion,
            )
        return num_cand_cache[key]

    labels = record.effective_labels()
    field_targets: list[TypedFieldTarget] = []

    for cf in schema.fields:
        q_ids, q_mask = tokenize_short(tokenizer, cf.query_text, adm.max_query_tokens)
        opt_ids: list[list[int]] = []
        opt_masks: list[list[int]] = []
        opt_labels: list[str] = []
        opt_lex_feats: list[list[float]] = []
        if cf.field_type == FieldType.ENUM:
            for opt in cf.enum_options[: schema.policy.max_enum_options]:
                oids, omask = tokenize_short(tokenizer, opt.query_text, adm.max_option_tokens)
                opt_ids.append(oids)
                opt_masks.append(omask)
                opt_labels.append(opt.label)
                opt_lex_feats.append(_compute_enum_option_lex_feats(doc_text, opt))

        # Build aligned candidates for number / date
        aligned_cands: list[AlignedCandidate] = []
        over_cand_cap = False
        if cf.field_type in {FieldType.NUMBER, FieldType.DATE}:
            raw_cands = _get_num_cands(cf.unit, cf.decimals) if cf.field_type == FieldType.NUMBER else raw_date_cands
            for cand in raw_cands:
                tspan = char_span_to_token_span(cand.char_start, cand.char_end, doc_offsets, content_mask)
                if tspan is not None:
                    aligned_cands.append(AlignedCandidate(cand, tspan[0], tspan[1], True))
                else:
                    aligned_cands.append(AlignedCandidate(cand, -1, -1, False))
            in_win = [ac for ac in aligned_cands if ac.in_window]
            if len(in_win) > adm.max_candidates:
                over_cand_cap = True
            aligned_cands_capped = in_win[: adm.max_candidates]
        else:
            aligned_cands_capped = []

        ft = TypedFieldTarget(
            field_name=cf.name,
            field_id=cf.field_id,
            field_type=cf.field_type,
            supported=cf.supported,
            query_ids=q_ids,
            query_mask=q_mask,
            option_ids=opt_ids,
            option_masks=opt_masks,
            option_labels=opt_labels,
            option_lex_feats=opt_lex_feats,
            candidates=aligned_cands_capped,
            over_candidate_cap=over_cand_cap,
        )

        if not cf.supported:
            ft.reach_status = "unsupported_type"
            lbl = labels.get(cf.name)
            if lbl is not None:
                ft.expected_status = lbl.status.value
                ft.expected_value = lbl.value
            field_targets.append(ft)
            continue

        lbl = labels.get(cf.name)
        if lbl is None:
            ft.reach_status = "unavailable_annotation"
            field_targets.append(ft)
            continue

        ft.expected_status = lbl.status.value
        ft.expected_value = lbl.value
        valid_ev_spans = [
            sp
            for sp in lbl.evidence_spans
            if sp.page is None
            and sp.media_index is None
            and sp.start < sp.end <= len(doc_text)
            and doc_text[sp.start : sp.end] == sp.text
        ]
        ft.has_gold_span_annotation = bool(valid_ev_spans)

        # Status / observability supervision
        if lbl.status == ValueStatus.AMBIGUOUS:
            ft.observability_target = int(ObservabilityClass.AMBIGUOUS)
            ft.reach_status = "ambiguous_target"
            ft.ambiguous_evidence = True
            field_targets.append(ft)
            continue

        if lbl.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or lbl.value is None:
            ft.observability_target = int(ObservabilityClass.ABSENT)
            ft.reach_status = "genuine_absent"
            field_targets.append(ft)
            continue

        if lbl.status != ValueStatus.PRESENT:
            ft.reach_status = "unavailable_annotation"
            field_targets.append(ft)
            continue

        ft.observability_target = int(ObservabilityClass.OBSERVED)

        # Type-specific target alignment
        if cf.field_type == FieldType.TEXT:
            _compile_text_target(ft, doc_text, lbl, valid_ev_spans, doc_offsets, content_mask, adm)
        elif cf.field_type == FieldType.NUMBER:
            _compile_number_target(ft, cf, lbl, valid_ev_spans, aligned_cands, aligned_cands_capped)
        elif cf.field_type == FieldType.DATE:
            _compile_date_target(ft, record.reference_date, lbl, valid_ev_spans, aligned_cands, aligned_cands_capped)
        elif cf.field_type == FieldType.BOOLEAN:
            if isinstance(lbl.value, bool):
                ft.bool_target = 1 if lbl.value else 0
                ft.reach_status = "reachable_direct"
            elif str(lbl.value).strip().lower() in {"true", "yes", "sim", "1"}:
                ft.bool_target = 1
                ft.reach_status = "reachable_direct"
            elif str(lbl.value).strip().lower() in {"false", "no", "não", "nao", "0"}:
                ft.bool_target = 0
                ft.reach_status = "reachable_direct"
            else:
                ft.reach_status = "unreachable_positive"
        elif cf.field_type == FieldType.ENUM:
            accepted = [" ".join(str(v).split()).casefold() for v in [lbl.value, *lbl.accepted_alternatives] if v is not None]
            matched_opts = [
                idx
                for idx, opt in enumerate(cf.enum_options[: schema.policy.max_enum_options])
                if " ".join(opt.option_id.split()).casefold() in accepted
                or " ".join(opt.label.split()).casefold() in accepted
            ]
            ft.gold_option_indices = matched_opts
            ft.reach_status = "reachable_direct" if matched_opts else "unreachable_positive"

        field_targets.append(ft)

    return TypedExample(
        record_id=record.record_id,
        document_id=record.document_id,
        source_dataset=record.source_dataset,
        language=record.language,
        split=record.split.value,
        document_text=doc_text,
        reference_date=record.reference_date,
        doc_ids=doc_ids,
        doc_mask=doc_mask,
        doc_offsets=doc_offsets,
        doc_truncated=doc_truncated,
        compiled_schema=schema,
        field_targets=field_targets,
        doc_table_pos=doc_table_pos,
    )


def _compile_text_target(
    ft: TypedFieldTarget,
    doc_text: str,
    lbl: FieldLabel,
    valid_ev_spans: list[Any],
    doc_offsets: list[tuple[int, int]],
    content_mask: list[int],
    adm: TargetAdmissionPolicy,
) -> None:
    char_spans: list[tuple[int, int]] = []
    if valid_ev_spans:
        char_spans.extend((sp.start, sp.end) for sp in valid_ev_spans)
    else:
        for val in [lbl.value, *lbl.accepted_alternatives]:
            if isinstance(val, str) and val.strip():
                char_spans.extend(_find_literal_char_spans(doc_text, val))

    # Deduplicate char spans preserving order
    char_spans = list(dict.fromkeys(char_spans))
    if not char_spans:
        ft.reach_status = "non_extractive_derived"
        return

    if len(char_spans) > 1 and not valid_ev_spans:
        ft.ambiguous_evidence = True

    pairs: list[tuple[int, int]] = []
    any_in_window = False
    any_over_width = False
    for cs, ce in char_spans:
        tspan = char_span_to_token_span(cs, ce, doc_offsets, content_mask)
        if tspan is None:
            continue
        any_in_window = True
        ts, te = tspan
        if (te - ts) < adm.max_span_width:
            if (ts, te) not in pairs:
                pairs.append((ts, te))
        else:
            any_over_width = True

    ft.gold_span_pairs = pairs
    if pairs:
        ft.reach_status = "reachable_direct"
    elif not any_in_window:
        ft.out_of_window = True
        ft.reach_status = "out_of_window"
    elif any_over_width:
        ft.over_width_cap = True
        ft.reach_status = "over_width_cap"
    else:
        ft.reach_status = "unreachable_positive"


def _compile_number_target(
    ft: TypedFieldTarget,
    cf: CompiledField,
    lbl: FieldLabel,
    valid_ev_spans: list[Any],
    all_aligned: list[AlignedCandidate],
    capped_in_window: list[AlignedCandidate],
) -> None:
    accepted_decs: list[Decimal] = []
    for raw_v in [lbl.value, *lbl.accepted_alternatives]:
        if raw_v is None:
            continue
        ns, err = normalize_target_number(raw_v, decimals=cf.decimals)
        if err is None and ns is not None:
            accepted_decs.append(Decimal(ns))
    if not accepted_decs:
        ft.reach_status = "unreachable_positive"
        return

    def _matches_val(ac: AlignedCandidate) -> bool:
        try:
            d = Decimal(ac.candidate.normalized_value)
        except Exception:
            return False
        return any(d == acc for acc in accepted_decs)

    matched_indices = [idx for idx, ac in enumerate(capped_in_window) if _matches_val(ac)]
    # If explicit evidence spans exist and overlap a subset of matched candidates, prefer those
    if matched_indices and valid_ev_spans:
        ev_matched = [
            idx
            for idx in matched_indices
            if any(
                capped_in_window[idx].candidate.char_end > sp.start
                and capped_in_window[idx].candidate.char_start < sp.end
                for sp in valid_ev_spans
            )
        ]
        if ev_matched:
            matched_indices = ev_matched

    if matched_indices:
        ft.gold_candidate_indices = matched_indices
        if len(matched_indices) > 1 and not valid_ev_spans:
            ft.ambiguous_evidence = True
        transforms = {capped_in_window[i].candidate.transform for i in matched_indices}
        if "direct" in transforms:
            ft.reach_status = "reachable_direct"
        elif any(t.startswith("unit_convert:") for t in transforms):
            ft.reach_status = "reachable_unit_convert"
        else:
            ft.reach_status = "reachable_locale_alt"
        return

    # Diagnose why no capped in-window candidate matched
    all_matching = [ac for ac in all_aligned if _matches_val(ac)]
    if all_matching:
        if any(ac.in_window for ac in all_matching):
            ft.over_candidate_cap = True
            ft.reach_status = "over_candidate_cap"
        else:
            ft.out_of_window = True
            ft.reach_status = "out_of_window"
        return

    if cf.spec is not None and _is_derived_arithmetic_label(cf.spec, lbl):
        ft.reach_status = "non_extractive_derived"
    else:
        ft.reach_status = "unreachable_positive"


def _compile_date_target(
    ft: TypedFieldTarget,
    reference_date: str | None,
    lbl: FieldLabel,
    valid_ev_spans: list[Any],
    all_aligned: list[AlignedCandidate],
    capped_in_window: list[AlignedCandidate],
) -> None:
    accepted_isos: set[str] = set()
    for raw_v in [lbl.value, *lbl.accepted_alternatives]:
        if raw_v is None:
            continue
        iso, err = normalize_target_date(raw_v, reference_date=reference_date)
        if err is None and iso is not None:
            accepted_isos.add(iso)
    if not accepted_isos:
        ft.reach_status = "unreachable_positive"
        return

    matched_indices = [
        idx for idx, ac in enumerate(capped_in_window) if ac.candidate.normalized_value in accepted_isos
    ]
    if matched_indices and valid_ev_spans:
        ev_matched = [
            idx
            for idx in matched_indices
            if any(
                capped_in_window[idx].candidate.char_end > sp.start
                and capped_in_window[idx].candidate.char_start < sp.end
                for sp in valid_ev_spans
            )
        ]
        if ev_matched:
            matched_indices = ev_matched

    if matched_indices:
        ft.gold_candidate_indices = matched_indices
        if len(matched_indices) > 1 and not valid_ev_spans:
            ft.ambiguous_evidence = True
        transforms = {capped_in_window[i].candidate.transform for i in matched_indices}
        if "direct" in transforms or "buddhist_era" in transforms:
            ft.reach_status = "reachable_direct"
        elif "relative_date" in transforms:
            ft.reach_status = "reachable_relative_date"
        elif "year_inferred" in transforms:
            ft.reach_status = "reachable_year_inferred"
        else:
            ft.reach_status = "reachable_locale_alt"
        return

    all_matching = [ac for ac in all_aligned if ac.candidate.normalized_value in accepted_isos]
    if all_matching:
        if any(ac.in_window for ac in all_matching):
            ft.over_candidate_cap = True
            ft.reach_status = "over_candidate_cap"
        else:
            ft.out_of_window = True
            ft.reach_status = "out_of_window"
        return

    ft.reach_status = "unreachable_positive"


TYPE_TO_ID: dict[FieldType, int] = {
    FieldType.TEXT: 0,
    FieldType.NUMBER: 1,
    FieldType.DATE: 2,
    FieldType.BOOLEAN: 3,
    FieldType.ENUM: 4,
}


@dataclass
class TypedBatch:
    """Padded batch of TypedExamples ready for System 1 Architecture A forward/loss."""

    batch_size: int
    max_doc_len: int
    max_fields: int
    max_query_len: int
    max_options: int
    max_option_len: int
    max_candidates: int
    max_span_width: int

    doc_ids: list[list[int]]
    doc_mask: list[list[int]]
    doc_content_mask: list[list[int]]
    doc_table_pos: list[list[list[float]]]  # [B, T, 4]

    field_mask: list[list[int]]  # [B, F] 1 if valid supported field
    field_type_ids: list[list[int]]  # [B, F] 0..4, -1 if pad/unsupported
    query_ids: list[list[list[int]]]  # [B, F, S]
    query_mask: list[list[list[int]]]  # [B, F, S]

    option_ids: list[list[list[list[int]]]]  # [B, F, O, So]
    option_mask: list[list[list[list[int]]]]  # [B, F, O, So]
    option_valid: list[list[list[int]]]  # [B, F, O]
    option_lex_feats: list[list[list[list[float]]]]  # [B, F, O, 6]

    candidate_spans: list[list[list[list[int]]]]  # [B, F, K, 2]
    candidate_mask: list[list[list[int]]]  # [B, F, K]
    candidate_transform_ids: list[list[list[int]]]  # [B, F, K] 0=direct, 1=unit_convert, 2=relative, 3=other

    # Supervision masks & targets
    obs_targets: list[list[int]]  # [B, F] in {0,1,2,-100}
    bool_targets: list[list[int]]  # [B, F] in {0,1,-100}
    gold_span_pairs: list[list[list[tuple[int, int]]]]  # [B][F] list of (tok_s, tok_e)
    gold_candidate_indices: list[list[list[int]]]  # [B][F] list of cand indices
    gold_option_indices: list[list[list[int]]]  # [B][F] list of option indices
    examples: list[TypedExample]

    def to_torch(self, device: Any = "cpu") -> dict[str, Any]:
        import torch

        return {
            "doc_ids": torch.tensor(self.doc_ids, dtype=torch.long, device=device),
            "doc_mask": torch.tensor(self.doc_mask, dtype=torch.long, device=device),
            "doc_content_mask": torch.tensor(self.doc_content_mask, dtype=torch.bool, device=device),
            "doc_table_pos": torch.tensor(self.doc_table_pos, dtype=torch.float32, device=device),
            "field_mask": torch.tensor(self.field_mask, dtype=torch.bool, device=device),
            "field_type_ids": torch.tensor(self.field_type_ids, dtype=torch.long, device=device),
            "query_ids": torch.tensor(self.query_ids, dtype=torch.long, device=device),
            "query_mask": torch.tensor(self.query_mask, dtype=torch.long, device=device),
            "option_ids": torch.tensor(self.option_ids, dtype=torch.long, device=device),
            "option_mask": torch.tensor(self.option_mask, dtype=torch.long, device=device),
            "option_valid": torch.tensor(self.option_valid, dtype=torch.bool, device=device),
            "option_lex_feats": torch.tensor(self.option_lex_feats, dtype=torch.float32, device=device),
            "candidate_spans": torch.tensor(self.candidate_spans, dtype=torch.long, device=device),
            "candidate_mask": torch.tensor(self.candidate_mask, dtype=torch.bool, device=device),
            "candidate_transform_ids": torch.tensor(self.candidate_transform_ids, dtype=torch.long, device=device),
            "obs_targets": torch.tensor(self.obs_targets, dtype=torch.long, device=device),
            "bool_targets": torch.tensor(self.bool_targets, dtype=torch.long, device=device),
        }


def _transform_to_id(transform: str) -> int:
    if transform in {"direct", "buddhist_era"}:
        return 0
    if transform.startswith("unit_convert:"):
        return 1
    if transform == "relative_date":
        return 2
    return 3


def collate_typed(
    examples: list[TypedExample],
    *,
    pad_token_id: int = 0,
    max_span_width: int = 48,
) -> TypedBatch:
    """Collate variable-length TypedExamples into a right-padded TypedBatch."""
    if not examples:
        raise ValueError("collate_typed requires at least one TypedExample")

    bsz = len(examples)
    max_t = max(max(len(ex.doc_ids), 1) for ex in examples)
    max_f = max(max(len(ex.field_targets), 1) for ex in examples)
    max_s = max(
        max((len(ft.query_ids) for ex in examples for ft in ex.field_targets), default=1),
        1,
    )
    max_o = max(
        max((len(ft.option_ids) for ex in examples for ft in ex.field_targets), default=1),
        1,
    )
    max_so = max(
        max((len(oids) for ex in examples for ft in ex.field_targets for oids in ft.option_ids), default=1),
        1,
    )
    max_k = max(
        max((len(ft.candidates) for ex in examples for ft in ex.field_targets), default=1),
        1,
    )

    doc_ids: list[list[int]] = []
    doc_mask: list[list[int]] = []
    doc_content_mask: list[list[int]] = []
    doc_table_pos: list[list[list[float]]] = []
    field_mask: list[list[int]] = []
    field_type_ids: list[list[int]] = []
    query_ids: list[list[list[int]]] = []
    query_mask: list[list[list[int]]] = []
    option_ids: list[list[list[list[int]]]] = []
    option_mask: list[list[list[list[int]]]] = []
    option_valid: list[list[list[int]]] = []
    option_lex_feats: list[list[list[list[float]]]] = []
    cand_spans: list[list[list[list[int]]]] = []
    cand_mask: list[list[list[int]]] = []
    cand_tf_ids: list[list[list[int]]] = []
    obs_targets: list[list[int]] = []
    bool_targets: list[list[int]] = []
    gold_spans: list[list[list[tuple[int, int]]]] = []
    gold_cands: list[list[list[int]]] = []
    gold_opts: list[list[list[int]]] = []

    for ex in examples:
        pad_t = max_t - len(ex.doc_ids)
        doc_ids.append(ex.doc_ids + [pad_token_id] * pad_t)
        doc_mask.append(ex.doc_mask + [0] * pad_t)
        cmask = [1 if (m == 1 and te > ts) else 0 for m, (ts, te) in zip(ex.doc_mask, ex.doc_offsets, strict=True)]
        doc_content_mask.append(cmask + [0] * pad_t)
        tpos = ex.doc_table_pos if len(ex.doc_table_pos) == len(ex.doc_ids) else [[0.0, 0.0, 0.0, 0.0]] * len(ex.doc_ids)
        doc_table_pos.append(tpos + [[0.0, 0.0, 0.0, 0.0]] * pad_t)

        fm_row: list[int] = []
        ft_row: list[int] = []
        qi_row: list[list[int]] = []
        qm_row: list[list[int]] = []
        oi_row: list[list[list[int]]] = []
        om_row: list[list[list[int]]] = []
        ov_row: list[list[int]] = []
        ol_row: list[list[list[float]]] = []
        cs_row: list[list[list[int]]] = []
        cm_row: list[list[int]] = []
        ct_row: list[list[int]] = []
        obs_row: list[int] = []
        bool_row: list[int] = []
        gs_row: list[list[tuple[int, int]]] = []
        gc_row: list[list[int]] = []
        go_row: list[list[int]] = []

        for f_idx in range(max_f):
            if f_idx < len(ex.field_targets):
                ft = ex.field_targets[f_idx]
                fm_row.append(1 if ft.supported else 0)
                ft_row.append(TYPE_TO_ID.get(ft.field_type, -1) if ft.supported else -1)
                q_pad = max_s - len(ft.query_ids)
                qi_row.append(ft.query_ids + [pad_token_id] * q_pad)
                qm_row.append(ft.query_mask + [0] * q_pad)

                f_oi: list[list[int]] = []
                f_om: list[list[int]] = []
                f_ov: list[int] = []
                f_ol: list[list[float]] = []
                for o_idx in range(max_o):
                    if o_idx < len(ft.option_ids):
                        op = max_so - len(ft.option_ids[o_idx])
                        f_oi.append(ft.option_ids[o_idx] + [pad_token_id] * op)
                        f_om.append(ft.option_masks[o_idx] + [0] * op)
                        f_ov.append(1)
                        lf = ft.option_lex_feats[o_idx] if o_idx < len(ft.option_lex_feats) else [0.0] * 6
                        f_ol.append(lf)
                    else:
                        f_oi.append([pad_token_id] * max_so)
                        f_om.append([0] * max_so)
                        f_ov.append(0)
                        f_ol.append([0.0] * 6)
                oi_row.append(f_oi)
                om_row.append(f_om)
                ov_row.append(f_ov)
                ol_row.append(f_ol)

                f_cs: list[list[int]] = []
                f_cm: list[int] = []
                f_ct: list[int] = []
                for k_idx in range(max_k):
                    if k_idx < len(ft.candidates):
                        ac = ft.candidates[k_idx]
                        f_cs.append([ac.tok_start, ac.tok_end])
                        f_cm.append(1)
                        f_ct.append(_transform_to_id(ac.candidate.transform))
                    else:
                        f_cs.append([0, 0])
                        f_cm.append(0)
                        f_ct.append(0)
                cs_row.append(f_cs)
                cm_row.append(f_cm)
                ct_row.append(f_ct)

                obs_row.append(ft.observability_target)
                bool_row.append(ft.bool_target)
                gs_row.append(list(ft.gold_span_pairs))
                gc_row.append(list(ft.gold_candidate_indices))
                go_row.append(list(ft.gold_option_indices))
            else:
                fm_row.append(0)
                ft_row.append(-1)
                qi_row.append([pad_token_id] * max_s)
                qm_row.append([0] * max_s)
                oi_row.append([[pad_token_id] * max_so for _ in range(max_o)])
                om_row.append([[0] * max_so for _ in range(max_o)])
                ov_row.append([0] * max_o)
                ol_row.append([[0.0] * 6 for _ in range(max_o)])
                cs_row.append([[0, 0] for _ in range(max_k)])
                cm_row.append([0] * max_k)
                ct_row.append([0] * max_k)
                obs_row.append(-100)
                bool_row.append(-100)
                gs_row.append([])
                gc_row.append([])
                go_row.append([])

        field_mask.append(fm_row)
        field_type_ids.append(ft_row)
        query_ids.append(qi_row)
        query_mask.append(qm_row)
        option_ids.append(oi_row)
        option_mask.append(om_row)
        option_valid.append(ov_row)
        option_lex_feats.append(ol_row)
        cand_spans.append(cs_row)
        cand_mask.append(cm_row)
        cand_tf_ids.append(ct_row)
        obs_targets.append(obs_row)
        bool_targets.append(bool_row)
        gold_spans.append(gs_row)
        gold_cands.append(gc_row)
        gold_opts.append(go_row)

    return TypedBatch(
        batch_size=bsz,
        max_doc_len=max_t,
        max_fields=max_f,
        max_query_len=max_s,
        max_options=max_o,
        max_option_len=max_so,
        max_candidates=max_k,
        max_span_width=max_span_width,
        doc_ids=doc_ids,
        doc_mask=doc_mask,
        doc_content_mask=doc_content_mask,
        doc_table_pos=doc_table_pos,
        field_mask=field_mask,
        field_type_ids=field_type_ids,
        query_ids=query_ids,
        query_mask=query_mask,
        option_ids=option_ids,
        option_mask=option_mask,
        option_valid=option_valid,
        option_lex_feats=option_lex_feats,
        candidate_spans=cand_spans,
        candidate_mask=cand_mask,
        candidate_transform_ids=cand_tf_ids,
        obs_targets=obs_targets,
        bool_targets=bool_targets,
        gold_span_pairs=gold_spans,
        gold_candidate_indices=gold_cands,
        gold_option_indices=gold_opts,
        examples=examples,
    )
