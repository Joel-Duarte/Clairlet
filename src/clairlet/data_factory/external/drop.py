"""Priority 3 converter: DROP (`ucinlp/drop`) direct & operand-verified extraction.

Key guarantees:
- Pinned commit SHA `95cda593fae71b60b5b19f82de3fcf3298c1239c` (`CC-BY-SA-4.0` + Wikipedia).
- Official TRAIN split ONLY (`data/train-00000-of-00001.parquet`).
- Screens against historical Wikipedia eval families (`HistoricalEvalScreen`).
- Cleanly separates:
  1. Directly extracted values (`date`, `list` of `text`, `number`, `text`) with verbatim passage span replay.
  2. Operand-verified computed numeric targets (`numeric_computation` / `numeric_comparison`) where
     explicit passage operands deterministically reproduce the target via difference or sum.
  3. Unverified computed targets -> QUARANTINED (never admitted into training pools!).
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from clairlet.data_factory.external.common import (
    ExternalSourceResult,
    HistoricalEvalScreen,
    SourceConversionStats,
    build_slot_dict,
    extract_numeric_mentions,
    find_date_evidence_span,
    find_evidence_span,
    find_numeric_evidence_span,
    make_doc_id,
    make_stable_id,
    normalize_title_key,
    parse_surface_date_to_iso,
)
from clairlet.data_factory.schema import EvidenceSpanRecord

DROP_DATASET = "ucinlp/drop"
DROP_REVISION = "95cda593fae71b60b5b19f82de3fcf3298c1239c"
DROP_LICENSE = "CC-BY-SA-4.0 (DROP annotations); Wikipedia source passages retain CC-BY-SA-3.0/GFDL terms"
DROP_TRAIN_FILE = "data/train-00000-of-00001.parquet"

_COMPARISON_Q_RE = re.compile(
    r"\b(?:longest|shortest|most|fewest|highest|lowest|largest|smallest|oldest|youngest|first|last|earliest|latest|greater|less|bigger|smaller|more|fewer)\b",
    re.IGNORECASE,
)
_DIFF_Q_RE = re.compile(
    r"\b(?:how many more|how many fewer|how much more|how much less|how many yards longer|how many yards shorter|"
    r"how many years|difference|margin|by how many|by how much|longer than|shorter than|older than|younger than|"
    r"more than|fewer than|less than|behind|ahead|remaining|left|not\b|percent(?:age)?.*not)\b",
    re.IGNORECASE,
)
_SUM_Q_RE = re.compile(
    r"\b(?:total|combined|altogether|sum|in all|both\b.*\band\b)\b",
    re.IGNORECASE,
)


def fetch_drop_train_rows(cache_path: Path) -> list[dict[str, Any]]:
    """Download/cache DROP official train parquet (10.3 MB) and return rows."""
    import pyarrow.parquet as pq

    if not cache_path.is_file():
        from huggingface_hub import hf_hub_download

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=DROP_DATASET,
                repo_type="dataset",
                revision=DROP_REVISION,
                filename=DROP_TRAIN_FILE,
            )
        )
        cache_path.write_bytes(downloaded.read_bytes())

    return pq.read_table(cache_path).to_pylist()


def _parse_number(raw: str) -> int | float | None:
    s = str(raw).strip().replace(",", "")
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    if val.is_integer():
        return int(val)
    return round(val, 6)


def _verify_binary_operands(
    passage: str,
    question: str,
    target: int | float,
) -> tuple[str, list[float], list[EvidenceSpanRecord]] | None:
    """Deterministically verify whether `target` equals a verified binary sum or difference of passage numbers."""
    mentions = extract_numeric_mentions(passage)
    if len(mentions) < 2 or len(mentions) > 60:
        return None

    target_f = float(target)
    wants_diff = bool(_DIFF_Q_RE.search(question))
    wants_sum = bool(_SUM_Q_RE.search(question)) and not wants_diff

    if not wants_diff and not wants_sum:
        return None

    # Deduplicate overlapping spans
    unique_mentions: list[tuple[float, EvidenceSpanRecord]] = []
    seen_pos: set[tuple[int, int]] = set()
    for val, sp in mentions:
        key = (sp.start, sp.end)
        if key not in seen_pos:
            seen_pos.add(key)
            unique_mentions.append((val, sp))

    n = len(unique_mentions)
    for i in range(n):
        a, sp_a = unique_mentions[i]
        for j in range(i + 1, n):
            b, sp_b = unique_mentions[j]
            if wants_diff:
                if abs(abs(a - b) - target_f) <= 1e-6 and a != 0 and b != 0:
                    return "difference", [a, b], [sp_a, sp_b]
                # Percentage complement (100 - a == target) when question asks "not ..."
                if "100" not in passage and "percent" in question.lower() and abs((100.0 - a) - target_f) <= 1e-6 and 0 < a < 100:
                    return "percent_complement", [100.0, a], [sp_a]
            if wants_sum:
                if abs((a + b) - target_f) <= 1e-6 and a != 0 and b != 0:
                    return "sum", [a, b], [sp_a, sp_b]
    return None


def _drop_family_key(section_id: str, passage: str) -> str:
    sec = str(section_id or "").strip()
    if sec:
        return f"drop:{normalize_title_key(sec).replace(' ', '_')[:48]}"
    return f"drop:{make_stable_id(passage[:160])[:12]}"


def convert_drop_records(
    raw_rows: Iterable[dict[str, Any]],
    *,
    eval_screen: HistoricalEvalScreen | None = None,
    max_direct_number: int = 800,
    max_computed_number: int = 500,
    max_date: int = 500,
    max_list: int = 600,
    max_text: int = 400,
    max_quarantined_sample: int = 250,
    seed: int = 1903,
) -> ExternalSourceResult:
    """Convert DROP official train rows with clean direct vs computed separation and quarantine."""
    stats = SourceConversionStats(
        source_key="drop",
        source_dataset=DROP_DATASET,
        source_revision=DROP_REVISION,
        source_split="train",
        source_license=DROP_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes="CC-BY-SA-4.0 share-alike attribution applies; Wikipedia passages screened against historical eval families.",
    )
    result = ExternalSourceResult(stats=stats)

    buckets: dict[str, list[dict[str, Any]]] = {
        "direct_number": [],
        "computed_number": [],
        "date": [],
        "list": [],
        "text": [],
    }
    quarantined_all: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        stats.downloaded += 1
        passage = str(row.get("passage", "")).strip()
        question = str(row.get("question", "")).strip()
        section_id = str(row.get("section_id", "")).strip()
        query_id = str(row.get("query_id") or f"drop_train_{idx}")

        if len(passage) < 50 or len(passage) > 6500 or not question:
            stats.note_reject("passage_or_question_out_of_bounds")
            continue

        if eval_screen is not None:
            # Infer Wikipedia topic from passage lead and section_id
            title_hint = section_id.replace("_", " ") if section_id and not section_id.startswith("nfl_") else None
            overlap = eval_screen.overlap_reason(document_text=passage, title=title_hint, check_title=bool(title_hint))
            if overlap is not None:
                stats.eval_screened_out += 1
                stats.note_reject(overlap)
                continue

        ans_blob = row.get("answers_spans") or {}
        spans = [str(s).strip() for s in (ans_blob.get("spans") or []) if str(s).strip()]
        types = [str(t).strip().lower() for t in (ans_blob.get("types") or [])]
        if not spans or not types:
            stats.note_reject("empty_answers_spans")
            continue

        fam_key = _drop_family_key(section_id, passage)
        doc_id = make_doc_id(DROP_DATASET, "en", section_id or query_id, passage)
        rec_id = make_stable_id(DROP_DATASET, DROP_REVISION, query_id)

        # Case 1: Multi-span list (len >= 2)
        if len(spans) >= 2:
            if len(spans) > 10:
                stats.note_reject("multi_span_too_many_items")
                continue
            ev_spans: list[EvidenceSpanRecord] = []
            ordered_vals: list[tuple[int, str, EvidenceSpanRecord]] = []
            all_ok = True
            for sp_txt in spans:
                found = find_evidence_span(passage, sp_txt, case_insensitive=True)
                if found is None:
                    all_ok = False
                    break
                ordered_vals.append((found.start, found.text, found))
            if not all_ok:
                stats.note_reject("multi_span_not_verbatim_in_passage")
                continue
            ordered_vals.sort(key=lambda t: t[0])
            val_list = [t[1] for t in ordered_vals]
            ev_spans = [t[2] for t in ordered_vals]
            instr = f"{question} Return all matching exact source spans as a list in source order."
            slot, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=query_id,
                source_dataset=DROP_DATASET,
                source_revision=DROP_REVISION,
                source_split="train",
                source_license=DROP_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=passage,
                field_name="answer_items",
                field_type="list",
                field_instructions=instr,
                field_spec={
                    "name": "answer_items",
                    "type": "list",
                    "items": "text",
                    "ordered": True,
                    "nullable": True,
                    "instructions": instr,
                },
                expected_status="present",
                expected_value=val_list,
                evidence_spans=ev_spans,
                language="en",
                document_genre="encyclopedic_article_excerpt",
                semantic_skill="multi_span_list",
                semantic_skills=["multi_span_list", "ordered_unordered_list"],
                schema_family="drop_multi_span",
                family_key=fam_key,
                annotation_provenance="upstream_human_annotation",
                admission_tier="qualified_upstream_human",
                verification_method="drop_direct_multi_span_replay",
                verification_tier="gold",
                reservoir_category="C_natural_upstream_human",
                pool_origin="external:drop",
                difficulty="hard",
                provenance={"section_id": section_id, "drop_answer_types": types, "is_computed": False},
            )
            stats.candidate += 1
            if errs or slot is None:
                stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            else:
                buckets["list"].append(slot)
            continue

        ans_text = spans[0]
        ans_type = types[0]

        # Case 2: Date (strict YYYY-MM-DD full date replaying in passage)
        if ans_type == "date":
            iso = parse_surface_date_to_iso(ans_text)
            if iso is None:
                stats.note_reject("drop_partial_or_unparseable_date")
                continue
            ev_date = find_date_evidence_span(passage, iso)
            if ev_date is None:
                stats.note_reject("drop_date_not_evidenced_in_passage")
                continue
            instr = f"{question} Return the date in YYYY-MM-DD format."
            slot, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=query_id,
                source_dataset=DROP_DATASET,
                source_revision=DROP_REVISION,
                source_split="train",
                source_license=DROP_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=passage,
                field_name="event_date",
                field_type="date",
                field_instructions=instr,
                field_spec={"name": "event_date", "type": "date", "nullable": True, "instructions": instr},
                expected_status="present",
                expected_value=iso,
                evidence_spans=[ev_date],
                language="en",
                document_genre="encyclopedic_article_excerpt",
                semantic_skill="temporal_relation",
                semantic_skills=["temporal_relation", "competing_dates"],
                schema_family="drop_date",
                family_key=fam_key,
                annotation_provenance="upstream_human_annotation",
                admission_tier="qualified_upstream_human",
                verification_method="drop_direct_date_span_replay",
                verification_tier="gold",
                reservoir_category="C_natural_upstream_human",
                pool_origin="external:drop",
                difficulty="medium",
                provenance={"section_id": section_id, "raw_date": ans_text, "is_computed": False},
            )
            stats.candidate += 1
            if errs or slot is None:
                stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            else:
                buckets["date"].append(slot)
            continue

        # Case 3: Number (direct vs operand-verified computed vs quarantined unverified computed)
        if ans_type == "number":
            num_val = _parse_number(ans_text)
            if num_val is None:
                stats.note_reject("drop_unparseable_number")
                continue

            direct_span = find_numeric_evidence_span(passage, num_val)
            if direct_span is not None:
                is_comp = bool(_COMPARISON_Q_RE.search(question))
                skill = "numeric_comparison" if is_comp else "competing_numbers"
                instr = f"{question} Return the answer as a JSON number."
                slot, errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=query_id,
                    source_dataset=DROP_DATASET,
                    source_revision=DROP_REVISION,
                    source_split="train",
                    source_license=DROP_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=passage,
                    field_name="answer_number",
                    field_type="number",
                    field_instructions=instr,
                    field_spec={"name": "answer_number", "type": "number", "nullable": True, "instructions": instr},
                    expected_status="present",
                    expected_value=num_val,
                    evidence_spans=[direct_span],
                    language="en",
                    document_genre="encyclopedic_article_excerpt",
                    semantic_skill=skill,
                    semantic_skills=[skill, "competing_numbers"],
                    schema_family="drop_direct_number",
                    family_key=fam_key,
                    annotation_provenance="upstream_human_annotation",
                    admission_tier="qualified_upstream_human",
                    verification_method="drop_direct_number_span_replay",
                    verification_tier="gold",
                    reservoir_category="C_natural_upstream_human",
                    pool_origin="external:drop",
                    difficulty="hard" if is_comp else "medium",
                    provenance={"section_id": section_id, "is_computed": False},
                )
                stats.candidate += 1
                if errs or slot is None:
                    stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                else:
                    buckets["direct_number"].append(slot)
                continue

            # Computed number: check explicit operand verification!
            verified_op = _verify_binary_operands(passage, question, num_val)
            if verified_op is not None:
                op_name, operands, op_spans = verified_op
                skill = "numeric_comparison" if op_name == "difference" and _COMPARISON_Q_RE.search(question) else "numeric_computation"
                instr = f"{question} Compute from explicit numbers in the passage and return a JSON number."
                slot, errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=query_id,
                    source_dataset=DROP_DATASET,
                    source_revision=DROP_REVISION,
                    source_split="train",
                    source_license=DROP_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=passage,
                    field_name="computed_number",
                    field_type="number",
                    field_instructions=instr,
                    field_spec={"name": "computed_number", "type": "number", "nullable": True, "instructions": instr},
                    expected_status="present",
                    expected_value=num_val,
                    evidence_spans=op_spans,
                    language="en",
                    document_genre="encyclopedic_article_excerpt",
                    semantic_skill=skill,
                    semantic_skills=[skill, "numeric_computation"],
                    schema_family="drop_computed_number",
                    family_key=fam_key,
                    annotation_provenance="upstream_human_annotation",
                    admission_tier="qualified_upstream_human",
                    verification_method=f"drop_computed_operands_verified:{op_name}",
                    verification_tier="silver",
                    reservoir_category="C_natural_upstream_human",
                    pool_origin="external:drop",
                    difficulty="hard",
                    provenance={
                        "section_id": section_id,
                        "is_computed": True,
                        "verified_operation": op_name,
                        "verified_operands": operands,
                    },
                )
                stats.candidate += 1
                if errs or slot is None:
                    stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                else:
                    buckets["computed_number"].append(slot)
            else:
                # Quarantine unverified computations!
                stats.candidate += 1
                stats.note_quarantine("drop_computed_operands_unverified")
                if len(quarantined_all) < max_quarantined_sample:
                    q_slot, q_errs = build_slot_dict(
                        record_id=rec_id,
                        document_id=doc_id,
                        source_record_id=query_id,
                        source_dataset=DROP_DATASET,
                        source_revision=DROP_REVISION,
                        source_split="train",
                        source_license=DROP_LICENSE,
                        commercial_allowed=True,
                        redistribution_allowed=True,
                        document_text=passage,
                        field_name="computed_number",
                        field_type="number",
                        field_instructions=f"{question} Return a JSON number.",
                        field_spec={"name": "computed_number", "type": "number", "nullable": True, "instructions": question},
                        expected_status="present",
                        expected_value=num_val,
                        evidence_spans=[],
                        language="en",
                        document_genre="encyclopedic_article_excerpt",
                        semantic_skill="numeric_computation",
                        schema_family="drop_computed_unverified",
                        family_key=fam_key,
                        annotation_provenance="upstream_human_annotation",
                        admission_tier="quarantined",
                        verification_method="drop_computed_operands_unverified",
                        verification_tier="bronze",
                        reservoir_category="C_natural_upstream_human",
                        pool_origin="external:drop",
                        partition_role="quarantined",
                        difficulty="hard",
                        quarantine_reason="drop_computed_operands_unverified",
                        provenance={"section_id": section_id, "is_computed": True},
                    )
                    if not q_errs and q_slot is not None:
                        quarantined_all.append(q_slot)
            continue

        # Case 4: Single direct text span
        if ans_type == "span":
            ev = find_evidence_span(passage, ans_text, case_insensitive=True)
            if ev is None or len(ev.text) > 120:
                stats.note_reject("drop_span_not_evidenced_or_too_long")
                continue
            instr = f"{question} Copy the exact answer span from the passage."
            slot, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=query_id,
                source_dataset=DROP_DATASET,
                source_revision=DROP_REVISION,
                source_split="train",
                source_license=DROP_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=passage,
                field_name="answer",
                field_type="text",
                field_instructions=instr,
                field_spec={"name": "answer", "type": "text", "nullable": True, "instructions": instr},
                expected_status="present",
                expected_value=ev.text,
                evidence_spans=[ev],
                language="en",
                document_genre="encyclopedic_article_excerpt",
                semantic_skill="extractive_qa",
                schema_family="drop_direct_span",
                family_key=fam_key,
                annotation_provenance="upstream_human_annotation",
                admission_tier="qualified_upstream_human",
                verification_method="drop_direct_text_span_replay",
                verification_tier="gold",
                reservoir_category="C_natural_upstream_human",
                pool_origin="external:drop",
                difficulty="medium",
                provenance={"section_id": section_id, "is_computed": False},
            )
            stats.candidate += 1
            if errs or slot is None:
                stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
            else:
                buckets["text"].append(slot)
            continue

        stats.note_reject(f"unsupported_drop_answer_type:{ans_type}")

    # Deterministic stratified selection across buckets
    rng = random.Random(seed)
    caps = {
        "direct_number": max_direct_number,
        "computed_number": max_computed_number,
        "date": max_date,
        "list": max_list,
        "text": max_text,
    }
    for bname, items in buckets.items():
        rng.shuffle(items)
        chosen = items[: caps[bname]]
        result.admitted.extend(chosen)
        stats.admitted += len(chosen)

    result.quarantined.extend(quarantined_all)
    return result
