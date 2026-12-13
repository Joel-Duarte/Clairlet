"""Priority 4 converters: `HenriqueGodoy/extract-0` and `HiTZ/GuideX_pre-training_data`.

Key guarantees:
- Bounded streaming acquisition (never downloads 416 MB `extract-0/train.csv` blindly).
- Pinned commit SHAs and verified Apache-2.0 licenses.
- Deterministic source-document verification for EVERY admitted field:
  - Every string leaf must replay verbatim in the supplied document chunk (`EvidenceSpanRecord`).
  - Every numeric leaf must replay via `find_numeric_evidence_span` in the supplied chunk.
  - Every date leaf must be valid ISO `YYYY-MM-DD` and replay via `find_date_evidence_span`.
  - Schema-vs-output type mismatches, cross-chunk references, ungrounded booleans, and
    paraphrased/hallucinated generated values are strictly REJECTED and excluded from admitted pools.
- All admitted records carry:
  - `admission_tier="source_verified_generated"`
  - `annotation_provenance="source_verified_generated"`
  - `reservoir_category="D_natural_verified_generated"`
"""

from __future__ import annotations

import ast
import csv
import json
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
    find_date_evidence_span,
    find_evidence_span,
    find_numeric_evidence_span,
    make_doc_id,
    make_stable_id,
    parse_surface_date_to_iso,
    slugify_field_name,
)
from clairlet.data_factory.schema import EvidenceSpanRecord

EXTRACT0_DATASET = "HenriqueGodoy/extract-0"
EXTRACT0_REVISION = "f10f2d10c02ac8fc5659f9efb7dfa151844f7b43"
EXTRACT0_LICENSE = "Apache-2.0 (Extract-0 synthetic extraction over arXiv/PubMed/Wikipedia/FDA chunks)"

GUIDEX_DATASET = "HiTZ/GuideX_pre-training_data"
GUIDEX_REVISION = "852ff86658b19b82268fc7155158a2850ff5ac6a"
GUIDEX_LICENSE = "Apache-2.0 (HiTZ GuideX annotations via Llama-3.1-70B-Instruct over FineWeb-edu ODC-BY-1.0)"


# ---------------------------------------------------------------------------
# Extract-0 acquisition & conversion
# ---------------------------------------------------------------------------

def fetch_extract0_bounded_sample(
    docs_cache_path: Path,
    rows_cache_path: Path,
    *,
    max_raw_rows: int = 12000,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Download `documents.csv` (5.8 MB) and stream a bounded prefix of `train.csv`."""
    from huggingface_hub import HfFileSystem, hf_hub_download

    if not docs_cache_path.is_file():
        docs_cache_path.parent.mkdir(parents=True, exist_ok=True)
        downloaded = Path(
            hf_hub_download(
                repo_id=EXTRACT0_DATASET,
                repo_type="dataset",
                revision=EXTRACT0_REVISION,
                filename="documents.csv",
            )
        )
        docs_cache_path.write_bytes(downloaded.read_bytes())

    docs: dict[str, str] = {}
    with docs_cache_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        for row in csv.DictReader(fh):
            cid = str(row.get("chunk_id", "")).strip()
            txt = str(row.get("text", "")).strip()
            if cid and txt:
                docs[cid] = txt

    if rows_cache_path.is_file():
        rows: list[dict[str, Any]] = []
        with rows_cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
                    if len(rows) >= max_raw_rows:
                        break
        return docs, rows

    fs = HfFileSystem()
    rows_cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    remote_train = f"datasets/{EXTRACT0_DATASET}@{EXTRACT0_REVISION}/train.csv"
    with (
        fs.open(remote_train, "r", encoding="utf-8", errors="replace", newline="") as in_fh,
        rows_cache_path.open("w", encoding="utf-8") as out_fh,
    ):
        reader = csv.DictReader(in_fh)
        for row in reader:
            rec = {
                "input": row.get("input", ""),
                "output": row.get("output", ""),
                "reference_text": row.get("reference_text", ""),
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rows.append(rec)
            if len(rows) >= max_raw_rows:
                break
    return docs, rows


def _verify_extract0_scalar(
    doc_text: str,
    schema_type: str,
    field_name: str,
    val: Any,
    instruction: str,
) -> tuple[str, Any, list[EvidenceSpanRecord], dict[str, Any]] | tuple[None, None, None, str]:
    """Deterministically verify one scalar extract-0 field against `doc_text`."""
    stype = schema_type.lower().strip()
    if val is None:
        return None, None, None, "extract0_null_value_unverifiable_in_chunk"

    if stype in {"boolean", "bool"}:
        return None, None, None, "extract0_generated_boolean_not_deterministically_verifiable"

    if stype in {"number", "integer", "float"}:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return None, None, None, "extract0_schema_type_mismatch_number"
        ev = find_numeric_evidence_span(doc_text, val)
        if ev is None:
            return None, None, None, "extract0_number_not_verified_in_chunk"
        is_int = stype == "integer" and (isinstance(val, int) or float(val).is_integer())
        norm_val: int | float = int(val) if is_int else val
        spec: dict[str, Any] = {
            "name": field_name,
            "type": "number",
            "nullable": True,
            "instructions": instruction,
        }
        if is_int:
            spec["integer"] = True
        return "number", norm_val, [ev], spec

    if stype in {"string", "str", "date"}:
        if not isinstance(val, str) or not val.strip():
            return None, None, None, "extract0_schema_type_mismatch_string"
        s_val = val.strip()
        # Promote to strict ISO date when schema/name signals date AND unambiguous full YYYY-MM-DD replays
        if stype == "date" or ("date" in field_name.lower() and re.match(r"^\d{4}-\d{2}-\d{2}$", s_val)):
            iso = parse_surface_date_to_iso(s_val)
            if iso is not None:
                ev_d = find_date_evidence_span(doc_text, iso)
                if ev_d is not None:
                    d_instr = f"{instruction} Return the date as YYYY-MM-DD."
                    return (
                        "date",
                        iso,
                        [ev_d],
                        {"name": field_name, "type": "date", "nullable": True, "instructions": d_instr},
                    )
            if stype == "date":
                return None, None, None, "extract0_date_not_verified_in_chunk"

        if len(s_val) > 120:
            return None, None, None, "extract0_string_too_long"
        ev = find_evidence_span(doc_text, s_val, case_insensitive=False)
        if ev is None:
            return None, None, None, "extract0_string_not_verbatim_in_chunk"
        return (
            "text",
            ev.text,
            [ev],
            {"name": field_name, "type": "text", "nullable": True, "instructions": instruction},
        )

    return None, None, None, f"extract0_unsupported_scalar_type:{stype}"


def convert_extract0_records(
    docs_by_chunk: dict[str, str],
    raw_rows: Iterable[dict[str, Any]],
    *,
    eval_screen: HistoricalEvalScreen | None = None,
    max_slots: int = 2000,
    max_per_chunk: int = 4,
    seed: int = 1904,
) -> ExternalSourceResult:
    """Convert and deterministically source-verify `HenriqueGodoy/extract-0` records."""
    stats = SourceConversionStats(
        source_key="extract0",
        source_dataset=EXTRACT0_DATASET,
        source_revision=EXTRACT0_REVISION,
        source_split="train",
        source_license=EXTRACT0_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes=(
            "Apache-2.0 synthetic extraction over arXiv/PubMed/Wikipedia/FDA chunks; "
            "ONLY deterministically chunk-verified values admitted under source_verified_generated."
        ),
    )
    result = ExternalSourceResult(stats=stats)

    candidates: list[dict[str, Any]] = []
    chunk_counts: dict[str, int] = {}

    for idx, raw in enumerate(raw_rows):
        stats.downloaded += 1
        chunk_id = str(raw.get("reference_text", "")).strip()
        doc_text = docs_by_chunk.get(chunk_id, "").strip()
        if not doc_text or len(doc_text) < 40 or len(doc_text) > 6500:
            stats.note_reject("missing_or_out_of_bounds_chunk")
            continue

        if chunk_counts.get(chunk_id, 0) >= max_per_chunk:
            continue

        if eval_screen is not None:
            overlap = eval_screen.overlap_reason(document_text=doc_text, check_title=False)
            if overlap is not None:
                stats.eval_screened_out += 1
                stats.note_reject(overlap)
                continue

        try:
            schema_obj = json.loads(str(raw.get("input", "")))
            output_obj = json.loads(str(raw.get("output", "")))
        except json.JSONDecodeError:
            stats.note_reject("malformed_json_input_or_output")
            continue

        if not isinstance(schema_obj, dict) or not isinstance(output_obj, dict):
            stats.note_reject("non_dict_schema_or_output")
            continue

        # Base document prefix (e.g. "5_0" -> doc "5") keeps all chunks of one source doc in one family_key
        doc_root = chunk_id.split("_", 1)[0]
        fam_key = f"extract0:doc_{doc_root}"
        doc_id = make_doc_id(EXTRACT0_DATASET, "en", chunk_id, doc_text)

        for raw_key, spec_def in schema_obj.items():
            if not isinstance(spec_def, dict):
                continue
            if raw_key not in output_obj:
                stats.note_reject("extract0_missing_output_key")
                continue

            stats.candidate += 1
            val = output_obj[raw_key]
            stype = str(spec_def.get("type", "")).strip().lower()
            instr = str(
                spec_def.get("extraction_instruction")
                or spec_def.get("description")
                or f"Extract {raw_key} from the supplied document."
            ).strip()
            fname = slugify_field_name(raw_key, fallback="extracted_field")

            field_type: str | None = None
            verified_val: Any = None
            ev_spans: list[EvidenceSpanRecord] = []
            field_spec: dict[str, Any] = {}
            reject_reason: str | None = None

            if stype in {"string", "str", "number", "integer", "float", "date", "boolean", "bool"}:
                ft, vv, spans, spec_or_err = _verify_extract0_scalar(doc_text, stype, fname, val, instr)
                if ft is None:
                    reject_reason = str(spec_or_err)
                else:
                    field_type, verified_val, ev_spans, field_spec = ft, vv, spans, spec_or_err  # type: ignore[assignment]

            elif stype == "array":
                if not isinstance(val, list) or not val or len(val) > 10:
                    reject_reason = "extract0_invalid_or_empty_array"
                else:
                    item_def = spec_def.get("items")
                    item_type = str(item_def.get("type", "string")).lower() if isinstance(item_def, dict) else "string"
                    if item_type in {"string", "str"}:
                        if not all(isinstance(x, str) and x.strip() and len(x.strip()) <= 100 for x in val):
                            reject_reason = "extract0_array_string_type_mismatch"
                        else:
                            found_items: list[str] = []
                            found_spans: list[EvidenceSpanRecord] = []
                            ok = True
                            for x in val:
                                ev = find_evidence_span(doc_text, x.strip(), case_insensitive=False)
                                if ev is None:
                                    ok = False
                                    break
                                found_items.append(ev.text)
                                found_spans.append(ev)
                            if not ok:
                                reject_reason = "extract0_array_item_not_verbatim_in_chunk"
                            else:
                                field_type = "list"
                                verified_val = found_items
                                ev_spans = found_spans
                                field_spec = {
                                    "name": fname,
                                    "type": "list",
                                    "items": "text",
                                    "ordered": True,
                                    "nullable": True,
                                    "instructions": instr,
                                }
                    elif item_type in {"number", "integer", "float"}:
                        if not all(
                            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))
                            for x in val
                        ):
                            reject_reason = "extract0_array_number_type_mismatch"
                        else:
                            found_spans = []
                            ok = True
                            for x in val:
                                ev = find_numeric_evidence_span(doc_text, x)
                                if ev is None:
                                    ok = False
                                    break
                                found_spans.append(ev)
                            if not ok:
                                reject_reason = "extract0_array_number_not_verified_in_chunk"
                            else:
                                field_type = "list"
                                verified_val = val
                                ev_spans = found_spans
                                field_spec = {
                                    "name": fname,
                                    "type": "list",
                                    "items": "number",
                                    "ordered": True,
                                    "nullable": True,
                                    "instructions": instr,
                                }
                    else:
                        reject_reason = f"extract0_unsupported_array_item_type:{item_type}"

            elif stype == "object":
                props_def = spec_def.get("properties")
                if not isinstance(val, dict) or not isinstance(props_def, dict) or not props_def or len(props_def) > 5:
                    reject_reason = "extract0_invalid_or_oversized_object"
                else:
                    clean_obj: dict[str, Any] = {}
                    clean_props: dict[str, Any] = {}
                    obj_spans: list[EvidenceSpanRecord] = []
                    ok = True
                    for pk, pdef in props_def.items():
                        if not isinstance(pdef, dict) or pk not in val:
                            ok = False
                            break
                        pf_name = slugify_field_name(pk, fallback="prop")
                        pt = str(pdef.get("type", "")).lower()
                        p_instr = str(pdef.get("extraction_instruction") or f"Extract {pk}.").strip()
                        p_ft, p_vv, p_spans, p_spec = _verify_extract0_scalar(doc_text, pt, pf_name, val[pk], p_instr)
                        if p_ft is None or p_spans is None:
                            ok = False
                            break
                        clean_obj[pf_name] = p_vv
                        clean_props[pf_name] = p_spec
                        obj_spans.extend(p_spans)
                    if not ok or not clean_obj:
                        reject_reason = "extract0_object_property_not_verified_in_chunk"
                    else:
                        field_type = "object"
                        verified_val = clean_obj
                        ev_spans = obj_spans
                        field_spec = {
                            "name": fname,
                            "type": "object",
                            "properties": clean_props,
                            "nullable": True,
                            "instructions": instr,
                        }
            else:
                reject_reason = f"extract0_unsupported_schema_type:{stype}"

            if reject_reason is not None or field_type is None:
                stats.note_reject(reject_reason or "extract0_unverified")
                continue

            src_rid = f"extract0:{chunk_id}:{idx}:{fname}"
            rec_id = make_stable_id(EXTRACT0_DATASET, EXTRACT0_REVISION, src_rid)
            skill = (
                "multi_span_list"
                if field_type == "list"
                else "nested_object_association"
                if field_type == "object"
                else "schema_guided_extraction"
            )
            slot, errs = build_slot_dict(
                record_id=rec_id,
                document_id=doc_id,
                source_record_id=src_rid,
                source_dataset=EXTRACT0_DATASET,
                source_revision=EXTRACT0_REVISION,
                source_split="train",
                source_license=EXTRACT0_LICENSE,
                commercial_allowed=True,
                redistribution_allowed=True,
                document_text=doc_text,
                field_name=fname,
                field_type=field_type,
                field_instructions=instr,
                field_spec=field_spec,
                expected_status="present",
                expected_value=verified_val,
                evidence_spans=ev_spans,
                language="en",
                document_genre="mixed_scientific_regulatory",
                semantic_skill=skill,
                semantic_skills=[skill, "schema_guided_extraction"],
                schema_family=f"extract0_{field_type}",
                family_key=fam_key,
                annotation_provenance="source_verified_generated",
                admission_tier="source_verified_generated",
                verification_method="extract0_deterministic_chunk_span_replay",
                verification_tier="silver",
                reservoir_category="D_natural_verified_generated",
                pool_origin="external:extract0",
                difficulty="medium" if field_type in {"text", "number", "date"} else "hard",
                provenance={
                    "chunk_id": chunk_id,
                    "raw_field_name": raw_key,
                    "upstream_schema_type": stype,
                },
            )
            if errs or slot is None:
                stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                continue

            candidates.append(slot)
            chunk_counts[chunk_id] = chunk_counts.get(chunk_id, 0) + 1

    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen = candidates[:max_slots]
    result.admitted.extend(chosen)
    stats.admitted += len(chosen)
    return result


# ---------------------------------------------------------------------------
# GuideX acquisition & conversion
# ---------------------------------------------------------------------------

def fetch_guidex_bounded_sample(
    cache_path: Path,
    *,
    max_raw_docs: int = 1200,
) -> list[dict[str, Any]]:
    """Stream bounded row groups from `HiTZ/GuideX_pre-training_data` train parquet."""
    if cache_path.is_file():
        rows: list[dict[str, Any]] = []
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
                    if len(rows) >= max_raw_docs:
                        break
        return rows

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    remote = f"datasets/{GUIDEX_DATASET}@{GUIDEX_REVISION}/data/train-00000-of-00001.parquet"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with fs.open(remote, "rb") as fh, cache_path.open("w", encoding="utf-8") as out_fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=["ids", "task_id", "labels", "text", "unlabelled_sentence"])
            for r in tbl.to_pylist():
                out_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                rows.append(r)
                if len(rows) >= max_raw_docs:
                    return rows
    return rows


def parse_guidex_dataclass_schema(schema_code: str) -> dict[str, dict[str, Any]]:
    """Safely parse GuideX Python `@dataclass` definitions and field docstrings via `ast`."""
    try:
        tree = ast.parse(schema_code)
    except SyntaxError:
        return {}

    classes: dict[str, dict[str, Any]] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        cls_doc = ast.get_docstring(node) or ""
        fields_info: dict[str, dict[str, str]] = {}
        body = node.body
        for i, stmt in enumerate(body):
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                fname = stmt.target.id
                ann_str = ast.unparse(stmt.annotation) if stmt.annotation is not None else "str"
                fdoc = ""
                if (
                    i + 1 < len(body)
                    and isinstance(body[i + 1], ast.Expr)
                    and isinstance(body[i + 1].value, ast.Constant)
                    and isinstance(body[i + 1].value.value, str)
                ):
                    fdoc = " ".join(body[i + 1].value.value.split())
                fields_info[fname] = {"annotation": ann_str, "doc": fdoc}
        if fields_info:
            classes[node.name] = {"doc": " ".join(cls_doc.split()), "fields": fields_info}
    return classes


def parse_guidex_labels_ast(labels_code: str) -> list[tuple[str, dict[str, Any]]]:
    """Safely parse GuideX `labels` Python list of dataclass calls using `ast` (never `eval`)."""
    try:
        tree = ast.parse(labels_code.strip(), mode="eval")
    except SyntaxError:
        return []
    if not isinstance(tree.body, ast.List):
        return []

    parsed: list[tuple[str, dict[str, Any]]] = []
    for elt in tree.body.elts:
        if not isinstance(elt, ast.Call) or not isinstance(elt.func, ast.Name):
            continue
        cls_name = elt.func.id
        kwargs: dict[str, Any] = {}
        valid_call = True
        for kw in elt.keywords:
            if kw.arg is None:
                valid_call = False
                break
            try:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                valid_call = False
                break
        if valid_call and kwargs:
            parsed.append((cls_name, kwargs))
    return parsed


def convert_guidex_records(
    raw_docs: Iterable[dict[str, Any]],
    *,
    eval_screen: HistoricalEvalScreen | None = None,
    max_slots: int = 1800,
    max_per_doc: int = 4,
    seed: int = 1905,
) -> ExternalSourceResult:
    """Convert and deterministically source-verify `HiTZ/GuideX_pre-training_data` records."""
    stats = SourceConversionStats(
        source_key="guidex",
        source_dataset=GUIDEX_DATASET,
        source_revision=GUIDEX_REVISION,
        source_split="train",
        source_license=GUIDEX_LICENSE,
        commercial_allowed=True,
        redistribution_allowed=True,
        rights_notes=(
            "Apache-2.0 GuideX dataclass annotations (Llama-3.1-70B-Instruct, open weights) over FineWeb-edu; "
            "ONLY exact document-verbatim verified spans admitted under source_verified_generated."
        ),
    )
    result = ExternalSourceResult(stats=stats)
    candidates: list[dict[str, Any]] = []

    for doc_idx, raw in enumerate(raw_docs):
        stats.downloaded += 1
        doc_text = str(raw.get("unlabelled_sentence", "")).strip()
        schema_code = str(raw.get("text", "")).strip()
        labels_code = str(raw.get("labels", "")).strip()
        raw_ids = raw.get("ids") or [f"guidex_{doc_idx}"]
        raw_doc_key = str(raw_ids[0] if isinstance(raw_ids, list) and raw_ids else raw_ids)

        if len(doc_text) < 60 or len(doc_text) > 6500:
            stats.note_reject("document_length_out_of_bounds")
            continue

        if eval_screen is not None:
            overlap = eval_screen.overlap_reason(document_text=doc_text, check_title=False)
            if overlap is not None:
                stats.eval_screened_out += 1
                stats.note_reject(overlap)
                continue

        schema_defs = parse_guidex_dataclass_schema(schema_code)
        instances = parse_guidex_labels_ast(labels_code)
        if not schema_defs or not instances:
            stats.note_reject("guidex_ast_parse_empty")
            continue

        # Group instances by dataclass name
        by_class: dict[str, list[dict[str, Any]]] = {}
        for cls_name, kwargs in instances:
            if cls_name in schema_defs:
                by_class.setdefault(cls_name, []).append(kwargs)

        fam_key = f"guidex:{make_stable_id(raw_doc_key)[:12]}"
        doc_id = make_doc_id(GUIDEX_DATASET, "en", raw_doc_key, doc_text)
        emitted_for_doc = 0

        for cls_name, inst_list in by_class.items():
            if emitted_for_doc >= max_per_doc:
                break
            cls_meta = schema_defs[cls_name]
            cls_doc = cls_meta["doc"]
            cls_fields = cls_meta["fields"]

            # Pattern A: Single-field dataclass -> list of verbatim text spans
            if len(cls_fields) == 1:
                only_fname, fmeta = next(iter(cls_fields.items()))
                stats.candidate += 1
                raw_vals: list[str] = []
                for inst in inst_list:
                    v = inst.get(only_fname)
                    if isinstance(v, str) and v.strip():
                        raw_vals.append(v.strip())
                    elif isinstance(v, list):
                        raw_vals.extend(str(x).strip() for x in v if isinstance(x, str) and x.strip())

                if not raw_vals or len(raw_vals) > 10:
                    stats.note_reject("guidex_empty_or_oversized_list")
                    continue

                verified_pairs: list[tuple[int, str, EvidenceSpanRecord]] = []
                all_verified = True
                for item_str in raw_vals:
                    if len(item_str) > 90:
                        all_verified = False
                        break
                    ev = find_evidence_span(doc_text, item_str, case_insensitive=True)
                    if ev is None:
                        all_verified = False
                        break
                    verified_pairs.append((ev.start, ev.text, ev))

                if not all_verified or not verified_pairs:
                    stats.note_reject("guidex_value_not_verified_in_document")
                    continue

                # Sort in source appearance order and deduplicate exact same span
                verified_pairs.sort(key=lambda t: (t[0], t[2].end))
                dedup_vals: list[str] = []
                dedup_spans: list[EvidenceSpanRecord] = []
                seen_span: set[tuple[int, int]] = set()
                for _, txt, sp in verified_pairs:
                    if (sp.start, sp.end) not in seen_span:
                        seen_span.add((sp.start, sp.end))
                        dedup_vals.append(txt)
                        dedup_spans.append(sp)

                fname = slugify_field_name(f"{cls_name}_{only_fname}", fallback="items")
                desc = fmeta["doc"] or cls_doc or f"Extract {cls_name} ({only_fname})."
                instr = f"{desc} Return all exact matching spans from the document in source order."
                src_rid = f"guidex:{doc_idx}:{cls_name}:{only_fname}"
                rec_id = make_stable_id(GUIDEX_DATASET, GUIDEX_REVISION, src_rid)
                slot, errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=src_rid,
                    source_dataset=GUIDEX_DATASET,
                    source_revision=GUIDEX_REVISION,
                    source_split="train",
                    source_license=GUIDEX_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=doc_text,
                    field_name=fname,
                    field_type="list",
                    field_instructions=instr,
                    field_spec={
                        "name": fname,
                        "type": "list",
                        "items": "text",
                        "ordered": True,
                        "nullable": True,
                        "instructions": instr,
                    },
                    expected_status="present",
                    expected_value=dedup_vals,
                    evidence_spans=dedup_spans,
                    language="en",
                    document_genre="web_educational_article",
                    semantic_skill="schema_guided_extraction",
                    semantic_skills=["schema_guided_extraction", "multi_span_list"],
                    schema_family="guidex_list",
                    family_key=fam_key,
                    annotation_provenance="source_verified_generated",
                    admission_tier="source_verified_generated",
                    verification_method="guidex_ast_and_verbatim_span_replay",
                    verification_tier="silver",
                    reservoir_category="D_natural_verified_generated",
                    pool_origin="external:guidex",
                    difficulty="medium" if len(dedup_vals) <= 3 else "hard",
                    provenance={"dataclass": cls_name, "source_doc_id": raw_doc_key},
                )
                if errs or slot is None:
                    stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                else:
                    candidates.append(slot)
                    emitted_for_doc += 1
                continue

            # Pattern B: Multi-field dataclass (2..4 string/number fields) -> object or list of objects
            if 2 <= len(cls_fields) <= 4 and len(inst_list) == 1:
                stats.candidate += 1
                inst = inst_list[0]
                clean_obj: dict[str, Any] = {}
                clean_props: dict[str, Any] = {}
                obj_spans: list[EvidenceSpanRecord] = []
                all_ok = True
                for fn, fmeta in cls_fields.items():
                    v = inst.get(fn)
                    if v is None:
                        all_ok = False
                        break
                    p_name = slugify_field_name(fn, fallback="attr")
                    p_doc = fmeta["doc"] or f"Extract {fn}."
                    if isinstance(v, str) and v.strip() and len(v.strip()) <= 80:
                        ev = find_evidence_span(doc_text, v.strip(), case_insensitive=True)
                        if ev is None:
                            all_ok = False
                            break
                        clean_obj[p_name] = ev.text
                        clean_props[p_name] = {"name": p_name, "type": "text", "nullable": True, "instructions": p_doc}
                        obj_spans.append(ev)
                    elif isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                        ev = find_numeric_evidence_span(doc_text, v)
                        if ev is None:
                            all_ok = False
                            break
                        clean_obj[p_name] = v
                        clean_props[p_name] = {"name": p_name, "type": "number", "nullable": True, "instructions": p_doc}
                        obj_spans.append(ev)
                    else:
                        all_ok = False
                        break

                if not all_ok or not clean_obj:
                    stats.note_reject("guidex_object_fields_not_verified_in_document")
                    continue

                fname = slugify_field_name(cls_name, fallback="entity")
                instr = f"{cls_doc or f'Extract {cls_name} details.'} Return a JSON object with exact source values."
                src_rid = f"guidex:{doc_idx}:{cls_name}:object"
                rec_id = make_stable_id(GUIDEX_DATASET, GUIDEX_REVISION, src_rid)
                slot, errs = build_slot_dict(
                    record_id=rec_id,
                    document_id=doc_id,
                    source_record_id=src_rid,
                    source_dataset=GUIDEX_DATASET,
                    source_revision=GUIDEX_REVISION,
                    source_split="train",
                    source_license=GUIDEX_LICENSE,
                    commercial_allowed=True,
                    redistribution_allowed=True,
                    document_text=doc_text,
                    field_name=fname,
                    field_type="object",
                    field_instructions=instr,
                    field_spec={
                        "name": fname,
                        "type": "object",
                        "properties": clean_props,
                        "nullable": True,
                        "instructions": instr,
                    },
                    expected_status="present",
                    expected_value=clean_obj,
                    evidence_spans=obj_spans,
                    language="en",
                    document_genre="web_educational_article",
                    semantic_skill="nested_object_association",
                    semantic_skills=["nested_object_association", "schema_guided_extraction"],
                    schema_family="guidex_object",
                    family_key=fam_key,
                    annotation_provenance="source_verified_generated",
                    admission_tier="source_verified_generated",
                    verification_method="guidex_ast_and_verbatim_span_replay",
                    verification_tier="silver",
                    reservoir_category="D_natural_verified_generated",
                    pool_origin="external:guidex",
                    difficulty="hard",
                    provenance={"dataclass": cls_name, "source_doc_id": raw_doc_key},
                )
                if errs or slot is None:
                    stats.note_reject(f"semantic_validation_failed:{errs[0] if errs else 'unknown'}")
                else:
                    candidates.append(slot)
                    emitted_for_doc += 1

    rng = random.Random(seed)
    rng.shuffle(candidates)
    chosen = candidates[:max_slots]
    result.admitted.extend(chosen)
    stats.admitted += len(chosen)
    return result
