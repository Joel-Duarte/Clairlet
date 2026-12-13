"""Independent record-level and batch-level verification for Clairlet Phase 19 QA.

Checks:
1. Canonical schema, semantic, date/time/duration, enum, number, boolean, list,
   and nested-object validity via `validate_slot_semantics`.
2. Source evidence completeness, exact substring replay, reading-order, and
   nested-object / line-item cross-row association heuristics.
3. Missingness semantics (`missing` != `false`, `zero` != `missing`, unknown-to-false
   collapse screening, and prompt/instruction annotation or gold-JSON leakage).
4. License & provenance verification enforcing strict separation of the 6 canonical
   admission tiers and blocking any claim of human adjudication when performed by
   automated or AI checks.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import (
    FlashContractChecker,
    iter_jsonl_streaming,
    validate_slot_semantics,
)
from clairlet.data_factory.schema import (
    ADMISSION_TIERS,
    ANNOTATION_PROVENANCES,
    Phase19SlotRecord,
    infer_observability_state,
)

LEGACY_ADMISSION_TIER_MAP: dict[str, str] = {
    "upstream_human_with_verified_conversion": "qualified_upstream_human",
    "automatically_verified_source_grounded": "source_verified_generated",
    "ai_independently_reviewed_source_label": "independently_ai_reviewed",
}

PROVENANCE_TO_DEFAULT_TIER: dict[str, str] = {
    "solver_verified_synthetic": "solver_verified_synthetic",
    "upstream_human_annotation": "qualified_upstream_human",
    "source_verified_generated": "source_verified_generated",
    "independently_ai_reviewed": "independently_ai_reviewed",
    "independently_human_adjudicated": "independently_human_adjudicated",
    "unverified": "quarantined",
}

TIER_TO_DEFAULT_PROVENANCE: dict[str, str] = {
    "solver_verified_synthetic": "solver_verified_synthetic",
    "qualified_upstream_human": "upstream_human_annotation",
    "source_verified_generated": "source_verified_generated",
    "independently_ai_reviewed": "independently_ai_reviewed",
    "independently_human_adjudicated": "independently_human_adjudicated",
    "quarantined": "unverified",
}

ALLOWED_PROVENANCE_FOR_TIER: dict[str, frozenset[str]] = {
    "solver_verified_synthetic": frozenset({"solver_verified_synthetic"}),
    "qualified_upstream_human": frozenset(
        {"upstream_human_annotation", "independently_human_adjudicated"}
    ),
    "source_verified_generated": frozenset(
        {
            "source_verified_generated",
            "solver_verified_synthetic",
            "upstream_human_annotation",
            "independently_ai_reviewed",
            "independently_human_adjudicated",
        }
    ),
    "independently_ai_reviewed": frozenset(
        {
            "independently_ai_reviewed",
            "independently_human_adjudicated",
            "upstream_human_annotation",
        }
    ),
    "independently_human_adjudicated": frozenset({"independently_human_adjudicated"}),
    "quarantined": frozenset(ANNOTATION_PROVENANCES),
}

FORBIDDEN_LICENSES: frozenset[str] = frozenset(
    {
        "",
        "unknown",
        "unspecified",
        "none",
        "null",
        "n/a",
        "proprietary",
        "all rights reserved",
        "restricted",
    }
)

NON_COMMERCIAL_LICENSE_RE = re.compile(
    r"(?:^|[^a-z])(?:nc|non[\s_-]?commercial|research[\s_-]?only|academic[\s_-]?only)(?:$|[^a-z])",
    re.IGNORECASE,
)

AUTOMATED_METHOD_RE = re.compile(
    r"(?:^|[\W_])(?:ai|llm|auto|automated|solver|heuristic|script|model|teacher|agent|"
    r"programmatic|regex|rule|gpt|claude|qwen|gemini|verifier|synthetic)(?:$|[\W_])",
    re.IGNORECASE,
)

PROMPT_LEAKAGE_MARKER_RE = re.compile(
    r"\b(?:expected_status|expected_value|observability_state|admission_tier|"
    r"verification_tier|annotation_provenance|quarantine_reason|rejection_reason|"
    r"counterfactual_expected_delta|gold_json|gold_answer|ground_truth)\b",
    re.IGNORECASE,
)

NEGATION_CUE_RE = re.compile(
    r"(?:^|[\W_])(?:"
    r"no|not|never|none|neither|nor|false|denied|deny|waived|waive|excluded|exclude|"
    r"disabled|disable|absent|without|prohibited|prohibit|forbidden|unavailable|"
    r"refused|refuse|declined|decline|exempt|ineligible|uninsured|unauthorized|"
    r"cancelled|canceled|revoked|terminated|rejected|inactive|opt[\s_-]?out|zero|"
    r"não|nao|nunca|nenhum|nenhuma|falso|negado|negada|isento|isenta|exclu[ií]do|"
    r"exclu[ií]da|desabilitado|desabilitada|desativado|sem|proibido|recusado|"
    r"inativo|cancelado|revogado|"
    r"non|aucun|jamais|faux|refus[eé]|"
    r"nein|nicht|kein|keine|niemals|falsch|"
    r"ning[uú]n|ninguno|ninguna|nunca|rechazado"
    r")(?:$|[\W_])",
    re.IGNORECASE,
)

ZERO_EVIDENCE_RE = re.compile(
    r"^(?:0+(?:\.0+)?|zero|pt0s|0\s*(?:days?|hours?|hrs?|minutes?|mins?|seconds?|secs?|weeks?|months?|years?|"
    r"dias?|horas?|minutos?|segundos?|semanas?|meses?|anos?))$",
    re.IGNORECASE,
)

CURRENCY_CODE_SURFACE_ALIASES: dict[str, tuple[str, ...]] = {
    "usd": ("$", "us$", "dollar", "dollars"),
    "gbp": ("£", "pound", "pounds", "sterling"),
    "eur": ("€", "euro", "euros"),
    "brl": ("r$", "real", "reais"),
    "jpy": ("¥", "yen"),
    "cad": ("c$", "ca$", "canadian dollar"),
    "aud": ("a$", "au$", "australian dollar"),
    "chf": ("fr.", "franc", "francs"),
}


def _norm_match_text(text: str) -> str:
    """Casefold + NFKC + collapsed whitespace for grounding checks."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def extract_prompt_metadata(prompt: str) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Extract raw `(document_text, reference_date, field_spec)` from a Flash slot prompt.

    Preserves exact character offsets inside `document_text` so evidence spans replay accurately.
    """
    doc_text: str | None = None
    ref_date: str | None = None
    field_spec: dict[str, Any] | None = None

    user_marker = "<|im_start|>user\n"
    if user_marker in prompt:
        user_body = prompt.partition(user_marker)[2].split("<|im_end|>", 1)[0]
        ref_match = re.search(r"\nReference date:\s*([^\n]+)$", user_body)
        if ref_match:
            ref_date = ref_match.group(1).strip()
            doc_text = user_body[: ref_match.start()]
        else:
            doc_text = user_body

    sys_marker = "<|im_start|>system\n"
    if sys_marker in prompt:
        sys_body = prompt.partition(sys_marker)[2].split("<|im_end|>", 1)[0]
        fields_idx = sys_body.rfind("Fields:\n")
        if fields_idx != -1:
            raw_json = sys_body[fields_idx + len("Fields:\n") :].strip()
            try:
                parsed = json.loads(raw_json)
                if isinstance(parsed, dict) and len(parsed) == 1:
                    fname, fdict = next(iter(parsed.items()))
                    if isinstance(fdict, dict):
                        spec = dict(fdict)
                        spec.setdefault("name", fname)
                        field_spec = spec
            except json.JSONDecodeError:
                pass

    return doc_text, ref_date, field_spec


def _normalize_admission_tier(raw_tier: Any) -> tuple[str, str | None]:
    """Map legacy Phase 18 tier strings to canonical Phase 19 tiers."""
    if raw_tier is None:
        return "quarantined", None
    s = str(raw_tier).strip()
    if s in ADMISSION_TIERS:
        return s, None
    if s in LEGACY_ADMISSION_TIER_MAP:
        return LEGACY_ADMISSION_TIER_MAP[s], s
    return "quarantined", s


def expand_canonical_doc_to_slots(
    raw: dict[str, Any],
    *,
    default_partition_role: str | None = None,
) -> list[dict[str, Any]]:
    """Expand a document-level `CanonicalRecord` dict into canonical Phase 19 slot dicts."""
    fields_map = raw.get("fields") or {}
    verified = raw.get("verified_labels") or {}
    original = raw.get("original_labels") or {}
    source_dataset = str(raw.get("source_dataset", ""))
    schema_family = str(raw.get("schema_family", "general"))
    v_method = str(raw.get("verification_method") or "pending")
    prov = dict(raw.get("provenance") or {})
    split_val = default_partition_role or str(raw.get("split") or "train")
    if split_val == "val":
        split_val = "adaptive_dev"

    slots: list[dict[str, Any]] = []
    for fname, fspec in fields_map.items():
        if not isinstance(fspec, dict):
            continue
        label = verified.get(fname) or original.get(fname) or {}
        status = str(label.get("status", "missing"))
        val = label.get("value")
        ftype = str(fspec.get("type", "text"))
        spans = list(label.get("evidence_spans") or [])
        accepted_alts = list(label.get("accepted_alternatives") or [])

        # Honest provenance inference without ever fabricating human adjudication
        if prov.get("human_adjudicated") is True and not AUTOMATED_METHOD_RE.search(v_method):
            ann_prov = "independently_human_adjudicated"
            adm_tier = "independently_human_adjudicated"
        elif "solver" in v_method.lower() or raw.get("generator_family"):
            ann_prov = "solver_verified_synthetic"
            adm_tier = "solver_verified_synthetic"
        elif v_method == "upstream_annotation_and_offset_replay" or source_dataset == "rajpurkar/squad_v2":
            if status == "missing" and not verified.get(fname):
                ann_prov = "unverified"
                adm_tier = "quarantined"
            else:
                ann_prov = "upstream_human_annotation"
                adm_tier = "qualified_upstream_human"
        elif "ai" in v_method.lower() or "teacher" in v_method.lower():
            ann_prov = "independently_ai_reviewed"
            adm_tier = "independently_ai_reviewed"
        else:
            ann_prov = "unverified"
            adm_tier = "quarantined"

        fk = str(raw.get("split_group_id") or f"{source_dataset}/{schema_family}")
        slot_dict: dict[str, Any] = {
            "record_id": str(raw["record_id"]),
            "document_id": str(raw["document_id"]),
            "source_record_id": str(raw.get("source_record_id", raw["record_id"])),
            "source_dataset": source_dataset,
            "source_revision": str(raw.get("source_revision", "")),
            "source_split": raw.get("source_split"),
            "source_license": str(raw.get("source_license", "")),
            "commercial_allowed": bool(raw.get("commercial_allowed", True)),
            "redistribution_allowed": bool(raw.get("redistribution_allowed", True)),
            "document_text": str(raw.get("document_text", "")),
            "reference_date": raw.get("reference_date"),
            "field_name": str(fname),
            "field_type": ftype,
            "field_instructions": str(fspec.get("instructions", "")),
            "field_spec": dict(fspec),
            "expected_status": status,
            "expected_value": val,
            "observability_state": infer_observability_state(
                field_type=ftype,
                expected_status=status,
                expected_value=val,
            ),
            "accepted_alternatives": accepted_alts,
            "evidence_spans": spans,
            "language": str(raw.get("language", "en")),
            "document_genre": str(raw.get("document_category", "general")),
            "semantic_skill": "extractive_qa" if schema_family == "extractive_qa" else "general_extraction",
            "schema_family": schema_family,
            "source_family": f"{source_dataset}/{schema_family}",
            "family_key": fk,
            "generator_family": raw.get("generator_family"),
            "generation_seed": raw.get("generation_seed"),
            "counterfactual_group": prov.get("cf_group") or prov.get("cf_group_id"),
            "difficulty": str(raw.get("difficulty", "medium")),
            "annotation_provenance": ann_prov,
            "admission_tier": adm_tier,
            "verification_method": v_method,
            "verification_tier": str(raw.get("verification_tier", "bronze")),
            "partition_role": split_val if split_val in {
                "train",
                "mining_probe",
                "mining_reserve",
                "adaptive_dev",
                "calibration",
                "confirmation",
                "unseen_family_eval",
                "authored_robustness",
                "quarantined",
                "rejected",
                "unsupported_state",
            } else "train",
            "reservoir_category": (
                "C_natural_upstream_human"
                if ann_prov == "upstream_human_annotation"
                else "A_historical_admitted"
            ),
            "quarantine_reason": raw.get("quarantine_reason"),
            "provenance": prov,
        }
        slots.append(slot_dict)
    return slots


def normalize_record_for_qa(
    raw: dict[str, Any],
    *,
    default_partition_role: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize a native Phase 19 slot row, legacy Phase 18 slot row, or doc-level CanonicalRecord."""
    if "field_name" not in raw and isinstance(raw.get("fields"), dict):
        return expand_canonical_doc_to_slots(raw, default_partition_role=default_partition_role)

    row = dict(raw)
    prov = dict(row.get("provenance") or {})

    # Reconstruct missing document_text / reference_date / field_spec from prompt (Phase 18 slots)
    prompt = row.get("prompt")
    if isinstance(prompt, str) and (
        not row.get("document_text") or not row.get("field_spec")
    ):
        extracted_doc, extracted_ref, extracted_spec = extract_prompt_metadata(prompt)
        if not row.get("document_text") and extracted_doc is not None:
            row["document_text"] = extracted_doc
        if row.get("reference_date") is None and extracted_ref is not None:
            row["reference_date"] = extracted_ref
        if not row.get("field_spec") and extracted_spec is not None:
            row["field_spec"] = extracted_spec
            if not row.get("field_instructions") and extracted_spec.get("instructions"):
                row["field_instructions"] = str(extracted_spec["instructions"])

    # Normalize legacy admission_tier strings without losing raw metadata
    raw_tier = row.get("admission_tier")
    norm_tier, legacy_tier = _normalize_admission_tier(raw_tier)
    if legacy_tier is not None:
        prov.setdefault("legacy_admission_tier", legacy_tier)
    row["admission_tier"] = norm_tier

    # Infer annotation_provenance if absent on legacy Phase 18 rows
    if not row.get("annotation_provenance"):
        row["annotation_provenance"] = TIER_TO_DEFAULT_PROVENANCE.get(norm_tier, "unverified")

    if default_partition_role and not row.get("partition_role"):
        row["partition_role"] = default_partition_role

    if not row.get("reservoir_category"):
        if norm_tier == "solver_verified_synthetic":
            row["reservoir_category"] = "A_historical_admitted"
        elif norm_tier == "qualified_upstream_human":
            row["reservoir_category"] = "C_natural_upstream_human"
        elif norm_tier in {"source_verified_generated", "independently_ai_reviewed"}:
            row["reservoir_category"] = "D_natural_verified_generated"
        else:
            row["reservoir_category"] = "A_historical_admitted"

    if not row.get("semantic_skill"):
        sf = str(row.get("schema_family", ""))
        if sf == "extractive_qa":
            row["semantic_skill"] = "extractive_qa"
        elif row.get("counterfactual_group"):
            row["semantic_skill"] = "counterfactual_change"
        else:
            row["semantic_skill"] = "general_extraction"

    row["provenance"] = prov
    return [row]


def _value_variants_for_grounding(val: Any) -> list[str]:
    """Generate normalized surface forms to test whether a scalar value appears in document text."""
    if val is None or isinstance(val, bool):
        return []
    if isinstance(val, str):
        s = _norm_match_text(val)
        if not s:
            return []
        out = [s]
        if s in CURRENCY_CODE_SURFACE_ALIASES:
            out.extend(CURRENCY_CODE_SURFACE_ALIASES[s])
        return out
    if isinstance(val, (int, float)) and math.isfinite(float(val)):
        fval = float(val)
        variants: list[str] = []
        if fval.is_integer():
            iv = int(fval)
            variants.extend([str(iv), f"{iv:,}", f"{iv:,}".replace(",", "."), f"{iv}.00", f"{iv},00"])
        else:
            s_dot = f"{fval:g}"
            s_2f = f"{fval:.2f}"
            variants.extend(
                [
                    s_dot,
                    s_dot.replace(".", ","),
                    s_2f,
                    s_2f.replace(".", ","),
                    f"{fval:,.2f}",
                    f"{fval:,.2f}".replace(",", "X").replace(".", ",").replace("X", "."),
                ]
            )
        return list(dict.fromkeys(v.casefold() for v in variants))
    return []


def _find_all_occurrences(haystack_norm: str, needle_norm: str) -> list[int]:
    if not needle_norm:
        return []
    hits: list[int] = []
    start = 0
    while True:
        idx = haystack_norm.find(needle_norm, start)
        if idx == -1:
            break
        hits.append(idx)
        start = idx + max(1, len(needle_norm))
    return hits


_ISO_DATE_GROUND_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_ISO_TIME_GROUND_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?$")
_LOCALIZED_MONTH_TOKENS: dict[int, tuple[str, ...]] = {
    1: ("jan", "ene", "janeiro", "enero", "janvier", "januar", "01"),
    2: ("feb", "fev", "fév", "february", "fevereiro", "febrero", "février", "februar", "02"),
    3: ("mar", "mär", "march", "março", "marzo", "mars", "märz", "03"),
    4: ("apr", "abr", "avr", "april", "abril", "avril", "04"),
    5: ("may", "mai", "mayo", "maio", "05"),
    6: ("jun", "juin", "june", "junho", "junio", "juni", "06"),
    7: ("jul", "juil", "july", "julho", "julio", "juillet", "juli", "07"),
    8: ("aug", "ago", "aoû", "august", "agosto", "août", "08"),
    9: ("sep", "set", "sept", "september", "setembro", "septiembre", "septembre", "09"),
    10: ("oct", "out", "okt", "october", "outubro", "octubre", "octobre", "oktober", "10"),
    11: ("nov", "november", "novembro", "noviembre", "novembre", "11"),
    12: ("dec", "dez", "dic", "déc", "december", "dezembro", "diciembre", "décembre", "dezember", "12"),
}


def _is_localized_date_or_time_grounded(doc_norm: str, val: str) -> bool:
    """Verify normalized ISO date/time strings against localized en/pt/es/fr/de surface forms."""
    s = val.strip()
    m_date = _ISO_DATE_GROUND_RE.match(s)
    if m_date:
        year, month_s, day_s = m_date.group(1), m_date.group(2), m_date.group(3)
        month_i, day_i = int(month_s), int(day_s)
        if year not in doc_norm:
            return False
        day_pat = rf"(?<!\d)0?{day_i}(?!\d)"
        if not re.search(day_pat, doc_norm):
            return False
        month_tokens = _LOCALIZED_MONTH_TOKENS.get(month_i, ())
        return any(
            (re.search(rf"(?<!\d)0?{month_i}(?!\d)", doc_norm) if tok.isdigit() else tok in doc_norm)
            for tok in month_tokens
        )

    m_time = _ISO_TIME_GROUND_RE.match(s)
    if m_time:
        hh, mm = int(m_time.group(1)), m_time.group(2)
        h12 = hh % 12 or 12
        ampm = "am" if hh < 12 else "pm"
        candidates = (
            f"{hh:02d}:{mm}",
            f"{hh}:{mm}",
            f"{hh:02d}h{mm}",
            f"{hh}h{mm}",
            f"{hh:02d}.{mm}",
            f"{hh:02d} uhr {mm}",
            f"{hh} uhr {mm}",
            f"{h12}:{mm} {ampm}",
            f"{h12:02d}:{mm} {ampm}",
            f"{h12}:{mm}{ampm}",
            f"{h12:02d}:{mm}{ampm}",
        )
        return any(c in doc_norm for c in candidates)
    return False


def _is_scalar_grounded(doc_norm: str, val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return True
    variants = _value_variants_for_grounding(val)
    if not variants:
        return True
    if any(v in doc_norm for v in variants):
        return True
    if isinstance(val, str) and _is_localized_date_or_time_grounded(doc_norm, val):
        return True
    # Relaxed numeric digit check (ignore formatting separators like spaces/commas)
    if isinstance(val, (int, float)):
        digits = re.sub(r"[^0-9]", "", f"{val:g}")
        doc_digits = re.sub(r"[^0-9]", "", doc_norm)
        if digits and digits in doc_digits:
            return True
    return False


def _collect_string_leaves(obj: Any) -> list[str]:
    leaves: list[str] = []
    if isinstance(obj, str):
        if obj.strip():
            leaves.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            leaves.extend(_collect_string_leaves(v))
    elif isinstance(obj, list):
        for item in obj:
            leaves.extend(_collect_string_leaves(item))
    return leaves


def _check_list_object_cross_row(doc: str, items: list[dict[str, Any]]) -> bool:
    """Detect obvious cross-row swaps when a list of objects maps to line-oriented rows.

    Returns True if a cross-row mismatch is detected.
    """
    lines = [_norm_match_text(ln) for ln in doc.splitlines() if ln.strip()]
    if len(lines) < 2 or len(items) < 2:
        return False

    # For each object, find unique line indices for its unambiguous string/numeric values.
    obj_line_sets: list[set[int]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        unique_lines: set[int] = set()
        for val in item.values():
            if isinstance(val, (bool, type(None), dict, list)):
                continue
            variants = _value_variants_for_grounding(val)
            # Only consider distinctive tokens (len >= 3) to avoid noisy 1-digit matches
            distinctive = [v for v in variants if len(v) >= 3]
            if not distinctive:
                continue
            matched_lines = [
                li for li, ln in enumerate(lines) if any(v in ln for v in distinctive)
            ]
            if len(matched_lines) == 1:
                unique_lines.add(matched_lines[0])
        obj_line_sets.append(unique_lines)

    # Flag cross-row mismatch if two objects both span multiple lines AND share at least
    # two lines in common (classic row-A key paired with row-B value and vice versa).
    for i in range(len(obj_line_sets)):
        if len(obj_line_sets[i]) < 2:
            continue
        for j in range(i + 1, len(obj_line_sets)):
            if len(obj_line_sets[j]) < 2:
                continue
            if len(obj_line_sets[i] & obj_line_sets[j]) >= 2:
                return True
    return False


def _check_prompt_leakage(slot: Phase19SlotRecord) -> list[str]:
    """Check prompt & field_instructions for leaked annotation categories or gold JSON."""
    issues: list[str] = []

    if slot.field_instructions and PROMPT_LEAKAGE_MARKER_RE.search(slot.field_instructions):
        issues.append("instruction_annotation_category_leakage")

    if not slot.prompt:
        return issues

    # Inspect everything before the assistant turn boundary
    assistant_marker = "<|im_start|>assistant"
    pre_assistant = (
        slot.prompt.split(assistant_marker, 1)[0]
        if assistant_marker in slot.prompt
        else slot.prompt
    )
    sys_part = ""
    if "<|im_start|>system\n" in pre_assistant:
        sys_part = pre_assistant.partition("<|im_start|>system\n")[2].split("<|im_end|>", 1)[0]

    if PROMPT_LEAKAGE_MARKER_RE.search(sys_part):
        issues.append("prompt_system_annotation_leakage")

    # Check if the complete gold JSON key-value pair was accidentally serialized into system/user prompt
    gold_val = slot.expected_value if slot.expected_status == "present" else None
    gold_pair_compact = f"{json.dumps(slot.field_name, ensure_ascii=False)}:{json.dumps(gold_val, ensure_ascii=False)}"
    gold_pair_spaced = f"{json.dumps(slot.field_name, ensure_ascii=False)}: {json.dumps(gold_val, ensure_ascii=False)}"
    if (
        f"{{{gold_pair_compact}}}" in pre_assistant
        or f"{{{gold_pair_spaced}}}" in pre_assistant
    ):
        issues.append("prompt_gold_json_leakage")

    return issues


def _check_license_and_provenance(slot: Phase19SlotRecord) -> tuple[list[str], list[str]]:
    """Audit license validity, source lineage, and anti-misrepresentation provenance rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if not slot.source_dataset.strip() or not slot.source_revision.strip() or not slot.source_record_id.strip():
        errors.append("missing_source_lineage")

    lic_norm = slot.source_license.strip().casefold()
    if lic_norm in FORBIDDEN_LICENSES:
        errors.append(f"invalid_or_missing_license:{slot.source_license!r}")
    elif slot.commercial_allowed and NON_COMMERCIAL_LICENSE_RE.search(slot.source_license):
        errors.append(f"license_commercial_mismatch:{slot.source_license!r}")

    prov = slot.provenance or {}
    v_method = str(slot.verification_method or "")

    # Critical anti-misrepresentation gate: NEVER label automated or AI checks as human adjudication
    claims_human = (
        slot.annotation_provenance == "independently_human_adjudicated"
        or slot.admission_tier == "independently_human_adjudicated"
    )
    if claims_human:
        if AUTOMATED_METHOD_RE.search(v_method):
            errors.append(f"false_human_adjudication_claim:verification_method={v_method!r}")
        if prov.get("ai_reviewed") is True or prov.get("automated_check") is True:
            errors.append("false_human_adjudication_claim:automated_flag_set")
        has_human_evidence = bool(
            prov.get("human_adjudicated") is True
            and (
                prov.get("human_adjudicator_id")
                or prov.get("human_review_batch_id")
                or prov.get("adjudication_protocol")
            )
        )
        if not has_human_evidence:
            errors.append("unsubstantiated_human_adjudication_claim")

    # Provenance <-> admission_tier alignment
    allowed_provs = ALLOWED_PROVENANCE_FOR_TIER.get(slot.admission_tier, frozenset())
    if slot.annotation_provenance not in allowed_provs:
        errors.append(
            f"provenance_tier_mismatch:tier={slot.admission_tier},provenance={slot.annotation_provenance}"
        )

    if slot.annotation_provenance == "unverified" and slot.admission_tier != "quarantined":
        errors.append("unverified_provenance_claimed_admitted")

    if slot.admission_tier == "independently_ai_reviewed" and not v_method:
        warnings.append("ai_reviewed_missing_verification_method")

    return errors, warnings


@dataclass
class RecordVerificationResult:
    """Outcome of independent verification on a single canonical slot record."""

    record_id: str
    field_name: str
    passed: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    admission_tier: str = "quarantined"
    annotation_provenance: str = "unverified"
    field_type: str = ""
    observability_state: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "field_name": self.field_name,
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "admission_tier": self.admission_tier,
            "annotation_provenance": self.annotation_provenance,
            "field_type": self.field_type,
            "observability_state": self.observability_state,
        }


def verify_record(
    record: Phase19SlotRecord | dict[str, Any],
    *,
    strict_evidence: bool = True,
    flash_checker: FlashContractChecker | None = None,
    check_grammar: bool = False,
) -> RecordVerificationResult:
    """Run all independent Phase 19 quality verification checks on one slot record."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        if isinstance(record, Phase19SlotRecord):
            slot = record
        else:
            norm_list = normalize_record_for_qa(record)
            slot = Phase19SlotRecord.model_validate(norm_list[0])
    except Exception as exc:  # noqa: BLE001
        rid = str(record.get("record_id", "<unknown>")) if isinstance(record, dict) else "<unknown>"
        fname = str(record.get("field_name", "<unknown>")) if isinstance(record, dict) else "<unknown>"
        return RecordVerificationResult(
            record_id=rid,
            field_name=fname,
            passed=False,
            errors=[f"schema_validation_error:{exc}"],
        )

    # 1. Core frozen contract semantics (schema, date/time/duration, enum, number, boolean, list, object, span replay)
    errors.extend(validate_slot_semantics(slot))

    doc = slot.document_text
    doc_norm = _norm_match_text(doc)

    # 2. Evidence completeness, sanity, and reading-order checks
    if slot.expected_status == "present":
        if not slot.evidence_spans:
            if slot.field_type == "text" and strict_evidence:
                errors.append("missing_evidence_for_present_text")
            else:
                warnings.append("missing_evidence_for_present_field")

    seen_spans: set[tuple[int, int, str]] = set()
    prev_start = -1
    for idx, sp in enumerate(slot.evidence_spans):
        if not sp.text.strip():
            errors.append(f"empty_evidence_span_text:{idx}")
        key = (sp.start, sp.end, sp.text)
        if key in seen_spans:
            warnings.append(f"duplicate_evidence_span:{idx}")
        seen_spans.add(key)
        if sp.start < prev_start:
            warnings.append(f"evidence_spans_out_of_reading_order:{idx}")
        prev_start = sp.start

    # 3. Grounding, reading-order, and nested-association heuristics
    val = slot.expected_value
    if slot.expected_status == "present":
        if slot.field_type == "text" and isinstance(val, str):
            val_norm = _norm_match_text(val)
            span_norms = [_norm_match_text(sp.text) for sp in slot.evidence_spans]
            if val_norm and val_norm not in doc_norm and all(val_norm not in sn for sn in span_norms):
                errors.append("present_text_not_grounded_in_document")

        elif slot.field_type == "list" and isinstance(val, list):
            ordered = bool(slot.field_spec.get("ordered", True))
            unique_positions: list[int] = []
            dict_items: list[dict[str, Any]] = []
            for item_idx, item in enumerate(val):
                if isinstance(item, dict):
                    dict_items.append(item)
                    for k, sub_v in item.items():
                        if isinstance(sub_v, str) and sub_v.strip() and not _is_scalar_grounded(doc_norm, sub_v):
                            errors.append(f"list_object_field_not_grounded:{item_idx}.{k}")
                elif isinstance(item, str) and item.strip():
                    item_norm = _norm_match_text(item)
                    hits = _find_all_occurrences(doc_norm, item_norm)
                    if not hits:
                        errors.append(f"list_member_not_grounded:{item_idx}")
                    elif len(hits) == 1:
                        unique_positions.append(hits[0])
                elif isinstance(item, (int, float)) and not isinstance(item, bool):
                    if not _is_scalar_grounded(doc_norm, item):
                        warnings.append(f"list_numeric_member_not_verbatim:{item_idx}")

            if ordered and len(unique_positions) >= 2:
                if any(unique_positions[i] > unique_positions[i + 1] for i in range(len(unique_positions) - 1)):
                    errors.append("list_reading_order_violation")

            if len(dict_items) >= 2 and _check_list_object_cross_row(doc, dict_items):
                errors.append("list_object_cross_row_mismatch")

        elif slot.field_type == "object" and isinstance(val, dict):
            for leaf in _collect_string_leaves(val):
                if not _is_scalar_grounded(doc_norm, leaf):
                    errors.append(f"object_field_not_grounded:{leaf[:40]!r}")

    # 4. Missingness semantics audit
    if slot.expected_status == "missing":
        if val is False:
            errors.append("missing_confused_with_false")
        elif (
            val == 0
            and not isinstance(val, bool)
        ) or val == "PT0S":
            errors.append("zero_confused_with_missing")
        if slot.field_type in {"number", "duration"} and slot.evidence_spans:
            if any(ZERO_EVIDENCE_RE.match(sp.text.strip()) for sp in slot.evidence_spans):
                errors.append("zero_collapsed_to_missing")

    if slot.field_type == "boolean" and slot.expected_status == "present" and val is False:
        span_has_neg = any(NEGATION_CUE_RE.search(sp.text) for sp in slot.evidence_spans)
        doc_has_neg = bool(NEGATION_CUE_RE.search(doc))
        if not slot.evidence_spans and not doc_has_neg:
            errors.append("suspected_unknown_to_false_collapse")
        elif not span_has_neg and not doc_has_neg:
            warnings.append("boolean_false_without_explicit_negation_cue")

    # 5. Prompt & instruction leakage checks
    errors.extend(_check_prompt_leakage(slot))

    # 6. License & provenance checks (including anti-misrepresentation human adjudication gate)
    lic_errors, lic_warnings = _check_license_and_provenance(slot)
    errors.extend(lic_errors)
    warnings.extend(lic_warnings)

    # 7. Optional Flash tokenizer / BPE / XGrammar contract check (for .venv-ml runs)
    if flash_checker is not None and slot.training_compatible and not errors:
        _, flash_errors = flash_checker.check_and_materialize(
            slot.to_slot_dict(),
            check_grammar=check_grammar,
        )
        errors.extend(flash_errors)

    # Deduplicate preserving order
    errors = list(dict.fromkeys(errors))
    warnings = list(dict.fromkeys(warnings))

    return RecordVerificationResult(
        record_id=slot.record_id,
        field_name=slot.field_name,
        passed=not errors,
        errors=errors,
        warnings=warnings,
        admission_tier=slot.admission_tier,
        annotation_provenance=slot.annotation_provenance,
        field_type=slot.field_type,
        observability_state=slot.observability_state or "",
    )


@dataclass
class BatchVerificationReport:
    """Aggregated verification report across a batch or JSONL dataset."""

    total_records: int = 0
    passed_records: int = 0
    failed_records: int = 0
    records_with_warnings: int = 0
    error_counts: dict[str, int] = field(default_factory=dict)
    warning_counts: dict[str, int] = field(default_factory=dict)
    sample_failures: list[dict[str, Any]] = field(default_factory=list)
    results: list[RecordVerificationResult] = field(default_factory=list)

    @property
    def error_rate(self) -> float:
        return (self.failed_records / self.total_records) if self.total_records else 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_records": self.total_records,
            "passed_records": self.passed_records,
            "failed_records": self.failed_records,
            "error_rate": round(self.error_rate, 6),
            "records_with_warnings": self.records_with_warnings,
            "error_counts": dict(sorted(self.error_counts.items())),
            "warning_counts": dict(sorted(self.warning_counts.items())),
            "sample_failures": list(self.sample_failures),
        }


def verify_records(
    records: Iterable[Phase19SlotRecord | dict[str, Any]],
    *,
    strict_evidence: bool = True,
    flash_checker: FlashContractChecker | None = None,
    check_grammar: bool = False,
    keep_results: bool = True,
    max_sample_failures: int = 25,
) -> BatchVerificationReport:
    """Verify an iterable of canonical slot records and aggregate error/warning statistics."""
    err_counter: Counter[str] = Counter()
    warn_counter: Counter[str] = Counter()
    report = BatchVerificationReport()

    for rec in records:
        res = verify_record(
            rec,
            strict_evidence=strict_evidence,
            flash_checker=flash_checker,
            check_grammar=check_grammar,
        )
        report.total_records += 1
        if res.passed:
            report.passed_records += 1
        else:
            report.failed_records += 1
            if len(report.sample_failures) < max_sample_failures:
                report.sample_failures.append(res.to_dict())
        if res.warnings:
            report.records_with_warnings += 1
        for err in res.errors:
            err_counter[err.split(":", 1)[0]] += 1
        for warn in res.warnings:
            warn_counter[warn.split(":", 1)[0]] += 1
        if keep_results:
            report.results.append(res)

    report.error_counts = dict(err_counter)
    report.warning_counts = dict(warn_counter)
    return report


def verify_jsonl_file(
    path: Path,
    *,
    default_partition_role: str | None = None,
    strict_evidence: bool = True,
    flash_checker: FlashContractChecker | None = None,
    check_grammar: bool = False,
) -> BatchVerificationReport:
    """Stream and verify all records in a JSONL file (Phase 19, legacy Phase 18, or CanonicalRecord)."""
    def _iter_slots() -> Iterable[dict[str, Any]]:
        for raw in iter_jsonl_streaming(path):
            yield from normalize_record_for_qa(raw, default_partition_role=default_partition_role)

    return verify_records(
        _iter_slots(),
        strict_evidence=strict_evidence,
        flash_checker=flash_checker,
        check_grammar=check_grammar,
        keep_results=False,
    )
