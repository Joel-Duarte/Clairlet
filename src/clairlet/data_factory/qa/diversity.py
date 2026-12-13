"""Corpus diversity, balance, template-concentration analyzer, and blind-review exporter.

Metrics computed:
- Distributions by `field_type`, `semantic_skill`, `language`, `document_genre`,
  `observability_state`, `admission_tier`, `annotation_provenance`, `source_dataset`.
- Template concentration: structural skeleton entropy (raw & normalized), top-1/top-5
  skeleton share, unique family counts, effective family diversity `exp(H)` and
  inverse Simpson index `1 / sum(p_i^2)`.
- Balance & format diversity: present/missing balance, boolean true/false/missing balance,
  list length distribution, nested object depth/completeness, number & date/time/duration
  format diversity.
- Stratified blind-review sample exporter writing target-stripped blind JSONL plus a
  separate keyed answer file.
"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import sha256_file, stable_hash, write_jsonl_streaming
from clairlet.data_factory.qa.leakage import extract_document_text, extract_family_keys
from clairlet.data_factory.schema import Phase19SlotRecord

ISO_DATE_TOKEN_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
SLASH_DATE_TOKEN_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
MONTH_NAME_RE = re.compile(
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"janeiro|fevereiro|mar[cç]o|abril|maio|junho|julho|agosto|setembro|outubro|novembro|dezembro)\b",
    re.IGNORECASE,
)
RELATIVE_DATE_RE = re.compile(
    r"\b(?:yesterday|today|tomorrow|last\s+(?:week|month|year|monday|tuesday|wednesday|thursday|friday)|"
    r"next\s+(?:week|month|year)|days?\s+ago|weeks?\s+ago|months?\s+ago|ontem|hoje|amanh[ãa]|semana\s+passada)\b",
    re.IGNORECASE,
)
TIME_TOKEN_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*(?:am|pm))?\b", re.IGNORECASE)
AMPM_TIME_RE = re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)\b", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
URL_RE = re.compile(r"https?://\S+")
CODE_TOKEN_RE = re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]{2,})+\b")
NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)*(?![A-Za-z])")
CURRENCY_RE = re.compile(r"(?:[$€£¥]|R\$|\b(?:USD|EUR|GBP|BRL|CAD|AUD|JPY)\b)", re.IGNORECASE)
PERCENT_RE = re.compile(r"%|\bpercent\b|\bpor\s*cento\b", re.IGNORECASE)
THOUSANDS_SEP_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b")
EURO_DECIMAL_RE = re.compile(r"\b\d+(?:\.\d{3})*,\d{1,4}\b")

BLIND_STRIPPED_FIELDS: frozenset[str] = frozenset(
    {
        "expected_value",
        "expected_status",
        "observability_state",
        "accepted_alternatives",
        "evidence_spans",
        "completion",
        "completion_no_eos",
        "supervised_tokens",
        "admission_tier",
        "annotation_provenance",
        "verification_method",
        "verification_tier",
        "quarantine_reason",
        "rejection_reason",
        "counterfactual_expected_delta",
        "prompt",
    }
)


def extract_structural_skeleton(text: str) -> str:
    """Replace variable values (dates, times, codes, numbers, URLs) with structural placeholders."""
    s = unicodedata.normalize("NFKC", text)
    s = URL_RE.sub("<URL>", s)
    s = EMAIL_RE.sub("<EMAIL>", s)
    s = ISO_DATE_TOKEN_RE.sub("<DATE>", s)
    s = SLASH_DATE_TOKEN_RE.sub("<DATE>", s)
    s = TIME_TOKEN_RE.sub("<TIME>", s)
    s = CODE_TOKEN_RE.sub("<CODE>", s)
    s = NUMBER_TOKEN_RE.sub("<NUM>", s)
    s = " ".join(s.casefold().split())
    return s


def _shannon_entropy_nats(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            h -= p * math.log(p)
    return h


def _inverse_simpson(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    sum_sq = sum((c / total) ** 2 for c in counts.values() if c > 0)
    return (1.0 / sum_sq) if sum_sq > 0 else 0.0


def _distribution_summary(counts: Counter[str], total: int) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, v in counts.most_common():
        out[k] = {
            "count": v,
            "share": round(v / total, 6) if total else 0.0,
        }
    return out


def _object_depth_and_completeness(obj: Any) -> tuple[int, int, int]:
    """Return `(max_depth, total_leaf_slots, non_null_leaf_slots)` for a nested object."""
    if isinstance(obj, dict):
        if not obj:
            return 1, 0, 0
        max_d = 1
        total_leaves = 0
        non_null_leaves = 0
        for v in obj.values():
            if isinstance(v, (dict, list)):
                d, tl, nn = _object_depth_and_completeness(v)
                max_d = max(max_d, 1 + d)
                total_leaves += tl
                non_null_leaves += nn
            else:
                total_leaves += 1
                if v is not None and v != "":
                    non_null_leaves += 1
        return max_d, total_leaves, non_null_leaves
    if isinstance(obj, list):
        if not obj:
            return 1, 0, 0
        max_d = 1
        total_leaves = 0
        non_null_leaves = 0
        for item in obj:
            if isinstance(item, (dict, list)):
                d, tl, nn = _object_depth_and_completeness(item)
                max_d = max(max_d, 1 + d)
                total_leaves += tl
                non_null_leaves += nn
            else:
                total_leaves += 1
                if item is not None and item != "":
                    non_null_leaves += 1
        return max_d, total_leaves, non_null_leaves
    return 0, 1, 0 if obj is None else 1


def _list_length_bucket(n: int) -> str:
    if n <= 3:
        return str(n)
    if n <= 5:
        return "4_5"
    return "6_plus"


def analyze_corpus_diversity(
    records: Iterable[Phase19SlotRecord | dict[str, Any]],
) -> dict[str, Any]:
    """Compute distributions, template concentration, balance, and format diversity metrics."""
    total_rows = 0
    by_field_type: Counter[str] = Counter()
    by_skill: Counter[str] = Counter()
    by_all_skills: Counter[str] = Counter()
    by_language: Counter[str] = Counter()
    by_genre: Counter[str] = Counter()
    by_obs: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    by_provenance: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    by_partition: Counter[str] = Counter()
    by_reservoir: Counter[str] = Counter()
    by_difficulty: Counter[str] = Counter()

    obs_by_type: dict[str, Counter[str]] = defaultdict(Counter)
    bool_counts: Counter[str] = Counter()
    list_lengths: list[int] = []
    list_len_hist: Counter[str] = Counter()
    obj_depths: Counter[str] = Counter()
    obj_completeness_ratios: list[float] = []
    number_formats: Counter[str] = Counter()
    date_time_formats: Counter[str] = Counter()

    # Document-level diversity & template concentration (deduplicated by document_id)
    seen_docs: set[str] = set()
    skeleton_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    source_family_counts: Counter[str] = Counter()
    gen_ren_counts: Counter[str] = Counter()

    for raw in records:
        row = raw.to_slot_dict() if isinstance(raw, Phase19SlotRecord) else dict(raw)
        total_rows += 1

        ft = str(row.get("field_type", "unknown"))
        obs = str(row.get("observability_state") or row.get("expected_status") or "unknown")
        skill = str(row.get("semantic_skill", "general_extraction"))
        skills = list(row.get("semantic_skills") or [skill])
        lang = str(row.get("language", "unknown"))
        genre = str(row.get("document_genre", "general"))
        tier = str(row.get("admission_tier", "quarantined"))
        prov = str(row.get("annotation_provenance", "unverified"))
        src = str(row.get("source_dataset", "unknown"))
        part = str(row.get("partition_role", "train"))
        res = str(row.get("reservoir_category", "unknown"))
        diff = str(row.get("difficulty", "medium"))

        by_field_type[ft] += 1
        by_skill[skill] += 1
        for sk in skills:
            by_all_skills[str(sk)] += 1
        by_language[lang] += 1
        by_genre[genre] += 1
        by_obs[obs] += 1
        by_tier[tier] += 1
        by_provenance[prov] += 1
        by_source[src] += 1
        by_partition[part] += 1
        by_reservoir[res] += 1
        by_difficulty[diff] += 1
        obs_by_type[ft][obs] += 1

        # Family counters (slot-level family exposure)
        fkeys = extract_family_keys(row)
        primary_fk = sorted(fkeys)[0] if fkeys else f"{src}/{row.get('schema_family', 'general')}"
        family_counts[primary_fk] += 1
        sf = str(row.get("source_family") or f"{src}/{row.get('schema_family', 'general')}")
        source_family_counts[sf] += 1
        gf = str(row.get("generator_family") or "none")
        rf = str(row.get("renderer_family") or "none")
        gen_ren_counts[f"{gf}::{rf}"] += 1

        # Unique-document structural skeleton
        doc_id = str(row.get("document_id") or row.get("record_id") or f"row_{total_rows}")
        doc_text = extract_document_text(row)
        if doc_id not in seen_docs:
            seen_docs.add(doc_id)
            if doc_text:
                skel_key = stable_hash(extract_structural_skeleton(doc_text))[:16]
                skeleton_counts[skel_key] += 1

        # Type-specific balance & format metrics
        status = str(row.get("expected_status", "missing"))
        val = row.get("expected_value")
        ev_text = " ".join(
            str(sp.get("text", "")) for sp in (row.get("evidence_spans") or []) if isinstance(sp, dict)
        )
        surface_ctx = ev_text or doc_text

        if ft == "boolean":
            if status == "missing":
                bool_counts["missing"] += 1
            elif status == "present" and val is True:
                bool_counts["true"] += 1
            elif status == "present" and val is False:
                bool_counts["false"] += 1
            else:
                bool_counts["other"] += 1

        elif ft == "list" and status == "present" and isinstance(val, list):
            n = len(val)
            list_lengths.append(n)
            list_len_hist[_list_length_bucket(n)] += 1

        elif ft == "object" and status == "present" and isinstance(val, dict):
            depth, tot_l, nn_l = _object_depth_and_completeness(val)
            obj_depths[str(depth)] += 1
            if tot_l > 0:
                obj_completeness_ratios.append(nn_l / tot_l)

        elif ft == "number" and status == "present" and isinstance(val, (int, float)) and not isinstance(val, bool):
            fval = float(val)
            if fval == 0.0:
                number_formats["zero"] += 1
            if fval < 0.0:
                number_formats["negative"] += 1
            if fval.is_integer():
                number_formats["integer_value"] += 1
            else:
                number_formats["decimal_value"] += 1
            if CURRENCY_RE.search(surface_ctx):
                number_formats["currency_surface"] += 1
            if PERCENT_RE.search(surface_ctx):
                number_formats["percent_surface"] += 1
            if THOUSANDS_SEP_RE.search(surface_ctx):
                number_formats["thousands_sep_surface"] += 1
            if EURO_DECIMAL_RE.search(surface_ctx):
                number_formats["comma_decimal_surface"] += 1

        elif ft in {"date", "time", "duration"} and status == "present":
            if ft == "date":
                if ISO_DATE_TOKEN_RE.search(surface_ctx):
                    date_time_formats["date_iso_surface"] += 1
                if SLASH_DATE_TOKEN_RE.search(surface_ctx):
                    date_time_formats["date_slash_or_dash_numeric_surface"] += 1
                if MONTH_NAME_RE.search(surface_ctx):
                    date_time_formats["date_named_month_surface"] += 1
                if RELATIVE_DATE_RE.search(surface_ctx):
                    date_time_formats["date_relative_surface"] += 1
            elif ft == "time":
                if AMPM_TIME_RE.search(surface_ctx):
                    date_time_formats["time_12h_ampm_surface"] += 1
                elif TIME_TOKEN_RE.search(surface_ctx):
                    date_time_formats["time_24h_surface"] += 1
            elif ft == "duration":
                if isinstance(val, str) and val.startswith("P"):
                    date_time_formats["duration_iso_target"] += 1
                elif isinstance(val, (int, float)):
                    date_time_formats["duration_numeric_target"] += 1

    # Template concentration metrics
    unique_docs = len(seen_docs)
    unique_skels = len(skeleton_counts)
    skel_total = sum(skeleton_counts.values())
    skel_h_nats = _shannon_entropy_nats(skeleton_counts)
    skel_h_bits = skel_h_nats / math.log(2) if skel_h_nats else 0.0
    max_h_skels = math.log(unique_skels) if unique_skels > 1 else 0.0
    max_h_docs = math.log(skel_total) if skel_total > 1 else 0.0
    top_skels = skeleton_counts.most_common(5)
    top1_share = (top_skels[0][1] / skel_total) if (top_skels and skel_total) else 0.0
    top5_share = (sum(c for _, c in top_skels) / skel_total) if (top_skels and skel_total) else 0.0

    # Family diversity metrics
    fam_h_nats = _shannon_entropy_nats(family_counts)
    eff_fam_exp_h = math.exp(fam_h_nats) if family_counts else 0.0
    eff_fam_inv_simpson = _inverse_simpson(family_counts)

    # Boolean balance
    bool_total = sum(bool_counts.values())
    bool_true = bool_counts.get("true", 0)
    bool_false = bool_counts.get("false", 0)
    bool_missing = bool_counts.get("missing", 0)

    return {
        "total_rows": total_rows,
        "unique_documents": unique_docs,
        "distributions": {
            "field_type": _distribution_summary(by_field_type, total_rows),
            "semantic_skill": _distribution_summary(by_skill, total_rows),
            "semantic_skills_all": _distribution_summary(by_all_skills, sum(by_all_skills.values())),
            "language": _distribution_summary(by_language, total_rows),
            "document_genre": _distribution_summary(by_genre, total_rows),
            "observability_state": _distribution_summary(by_obs, total_rows),
            "admission_tier": _distribution_summary(by_tier, total_rows),
            "annotation_provenance": _distribution_summary(by_provenance, total_rows),
            "source_dataset": _distribution_summary(by_source, total_rows),
            "partition_role": _distribution_summary(by_partition, total_rows),
            "reservoir_category": _distribution_summary(by_reservoir, total_rows),
            "difficulty": _distribution_summary(by_difficulty, total_rows),
        },
        "template_concentration": {
            "unique_documents_with_text": skel_total,
            "unique_structural_skeletons": unique_skels,
            "unique_skeleton_ratio": round(unique_skels / skel_total, 6) if skel_total else 0.0,
            "skeleton_entropy_nats": round(skel_h_nats, 6),
            "skeleton_entropy_bits": round(skel_h_bits, 6),
            "normalized_skeleton_entropy_vs_skeletons": (
                round(skel_h_nats / max_h_skels, 6) if max_h_skels > 0 else 0.0
            ),
            "normalized_skeleton_entropy_vs_docs": (
                round(skel_h_nats / max_h_docs, 6) if max_h_docs > 0 else 0.0
            ),
            "top1_skeleton_share": round(top1_share, 6),
            "top5_skeleton_share": round(top5_share, 6),
            "unique_family_keys": len(family_counts),
            "unique_source_families": len(source_family_counts),
            "unique_generator_renderer_pairs": len(gen_ren_counts),
            "effective_family_diversity_exp_h": round(eff_fam_exp_h, 4),
            "effective_family_diversity_inv_simpson": round(eff_fam_inv_simpson, 4),
        },
        "balance_and_formats": {
            "observability_by_field_type": {
                ft: dict(cnt) for ft, cnt in sorted(obs_by_type.items())
            },
            "boolean_balance": {
                "total": bool_total,
                "true": bool_true,
                "false": bool_false,
                "missing": bool_missing,
                "true_share": round(bool_true / bool_total, 6) if bool_total else 0.0,
                "false_share": round(bool_false / bool_total, 6) if bool_total else 0.0,
                "missing_share": round(bool_missing / bool_total, 6) if bool_total else 0.0,
                "true_to_false_ratio": (
                    round(bool_true / bool_false, 4) if bool_false > 0 else None
                ),
            },
            "list_length_distribution": {
                "count": len(list_lengths),
                "min": min(list_lengths) if list_lengths else None,
                "max": max(list_lengths) if list_lengths else None,
                "mean": round(statistics.fmean(list_lengths), 4) if list_lengths else None,
                "median": statistics.median(list_lengths) if list_lengths else None,
                "histogram": dict(sorted(list_len_hist.items())),
            },
            "object_depth_and_completeness": {
                "count": sum(obj_depths.values()),
                "depth_histogram": dict(sorted(obj_depths.items())),
                "mean_non_null_leaf_fraction": (
                    round(statistics.fmean(obj_completeness_ratios), 4)
                    if obj_completeness_ratios
                    else None
                ),
            },
            "number_format_diversity": dict(sorted(number_formats.items())),
            "date_time_duration_format_diversity": dict(sorted(date_time_formats.items())),
        },
    }


def export_blind_review_sample(
    records: Sequence[Phase19SlotRecord | dict[str, Any]],
    *,
    blind_path: Path,
    key_path: Path,
    sample_size: int = 50,
    seed: int = 19001,
    strata_fields: tuple[str, ...] = ("field_type", "observability_state", "language", "source_dataset"),
) -> dict[str, Any]:
    """Export stratified blind-review JSONL WITHOUT targets, paired with a separate key JSONL."""
    rows = [r.to_slot_dict() if isinstance(r, Phase19SlotRecord) else dict(r) for r in records]
    if not rows or sample_size <= 0:
        write_jsonl_streaming(blind_path, [])
        write_jsonl_streaming(key_path, [])
        return {
            "sample_count": 0,
            "blind_path": str(blind_path),
            "key_path": str(key_path),
            "blind_sha256": sha256_file(blind_path),
            "key_sha256": sha256_file(key_path),
            "strata_counts": {},
        }

    rng = random.Random(seed)
    strata: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = tuple(str(row.get(k, "")) for k in strata_fields)
        strata[key].append(row)

    # Deterministically shuffle within each stratum and round-robin draw for balanced coverage
    sorted_keys = sorted(strata.keys())
    for k in sorted_keys:
        # Sort by (record_id, field_name) first for order independence, then seeded shuffle
        strata[k].sort(key=lambda r: (str(r.get("record_id", "")), str(r.get("field_name", ""))))
        rng.shuffle(strata[k])

    target_n = min(sample_size, len(rows))
    selected: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    cursors = {k: 0 for k in sorted_keys}
    while len(selected) < target_n:
        progressed = False
        for k in sorted_keys:
            idx = cursors[k]
            if idx < len(strata[k]):
                selected.append((k, strata[k][idx]))
                cursors[k] = idx + 1
                progressed = True
                if len(selected) >= target_n:
                    break
        if not progressed:
            break

    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    strata_counter: Counter[str] = Counter()

    for i, (skey, row) in enumerate(selected, start=1):
        sample_id = f"blind_{seed}_{i:04d}"
        strata_label = "|".join(skey)
        strata_counter[strata_label] += 1

        blind_item = {
            "sample_id": sample_id,
            "record_id": row.get("record_id"),
            "document_id": row.get("document_id"),
            "source_dataset": row.get("source_dataset"),
            "source_revision": row.get("source_revision"),
            "source_license": row.get("source_license"),
            "language": row.get("language", "en"),
            "document_genre": row.get("document_genre", "general"),
            "schema_family": row.get("schema_family", "general"),
            "partition_role": row.get("partition_role", "train"),
            "document_text": extract_document_text(row),
            "reference_date": row.get("reference_date"),
            "field_name": row.get("field_name"),
            "field_type": row.get("field_type"),
            "field_instructions": row.get("field_instructions", ""),
            "field_spec": row.get("field_spec", {}),
            "reviewer_status": None,
            "reviewer_value": None,
            "reviewer_notes": "",
        }
        # Safety invariant: guarantee zero target/answer keys ever leak into blind_item
        for forbidden in BLIND_STRIPPED_FIELDS:
            blind_item.pop(forbidden, None)

        key_item = {
            "sample_id": sample_id,
            "stratum": strata_label,
            "record_id": row.get("record_id"),
            "document_id": row.get("document_id"),
            "field_name": row.get("field_name"),
            "field_type": row.get("field_type"),
            "expected_status": row.get("expected_status"),
            "expected_value": row.get("expected_value"),
            "observability_state": row.get("observability_state"),
            "accepted_alternatives": row.get("accepted_alternatives", []),
            "evidence_spans": row.get("evidence_spans", []),
            "admission_tier": row.get("admission_tier"),
            "annotation_provenance": row.get("annotation_provenance"),
            "verification_method": row.get("verification_method"),
        }
        blind_rows.append(blind_item)
        key_rows.append(key_item)

    write_jsonl_streaming(blind_path, blind_rows)
    blind_sha = sha256_file(blind_path)
    # Attach blind file checksum to key rows? Better keep key JSONL pure rows and return manifest.
    write_jsonl_streaming(key_path, key_rows)
    key_sha = sha256_file(key_path)

    return {
        "sample_count": len(blind_rows),
        "seed": seed,
        "blind_path": str(blind_path),
        "key_path": str(key_path),
        "blind_sha256": blind_sha,
        "key_sha256": key_sha,
        "strata_counts": dict(sorted(strata_counter.items())),
        "stripped_fields_verified": sorted(
            f for f in BLIND_STRIPPED_FIELDS if all(f not in item for item in blind_rows)
        ),
    }


def verify_blind_sample_is_target_free(blind_path: Path) -> list[str]:
    """Verify a blind-review JSONL file contains zero gold target or tier fields."""
    errors: list[str] = []
    with blind_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            leaked = sorted(set(obj.keys()) & BLIND_STRIPPED_FIELDS)
            if leaked:
                errors.append(f"line_{line_no}:leaked_fields={leaked}")
    return errors
