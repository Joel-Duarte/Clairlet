"""Concrete dataset adapters for all 6 registered public extraction datasets."""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from clairlet.schemas.canonical import (
    CanonicalRecord,
    Difficulty,
    FieldLabel,
    FieldSpec,
    FieldType,
    SourceSpan,
    ValueStatus,
    VerificationTier,
)
from clairlet.sources.base import BaseSourceAdapter, IngestionResult, map_field_type, stable_doc_id
from clairlet.sources.registry import DATASET_SPECS


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.startswith(("{", "[")):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return ast.literal_eval(stripped)
    return val


def _level_to_difficulty(raw_level: Any) -> Difficulty:
    if raw_level is None:
        return Difficulty.MEDIUM
    s = str(raw_level).strip().lower()
    if s in {"0", "easy", "level_0"}:
        return Difficulty.EASY
    if s in {"1", "medium", "level_1"}:
        return Difficulty.MEDIUM
    if s in {"2", "3", "hard", "level_2", "level_3"}:
        return Difficulty.HARD
    try:
        num = int(s)
        if num <= 0:
            return Difficulty.EASY
        if num == 1:
            return Difficulty.MEDIUM
        return Difficulty.HARD
    except ValueError:
        return Difficulty.MEDIUM


def _convert_tasksource_fields_answers(
    raw_fields: Any,
    raw_answers: Any,
    state: str,
    tier: VerificationTier,
    method: str,
) -> tuple[dict[str, FieldSpec], dict[str, FieldLabel], str | None]:
    fields_data = _maybe_json(raw_fields)
    answers_data = _maybe_json(raw_answers)
    if not isinstance(fields_data, list) or not fields_data:
        return {}, {}, "empty_or_invalid_fields"
    if not isinstance(answers_data, list) or len(answers_data) != len(fields_data):
        return {}, {}, "fields_answers_length_mismatch"

    field_specs: dict[str, FieldSpec] = {}
    labels: dict[str, FieldLabel] = {}
    for idx, f_obj in enumerate(fields_data):
        if not isinstance(f_obj, dict) or not f_obj.get("name"):
            return {}, {}, "malformed_field_spec"
        fname = str(f_obj["name"])
        ftype = map_field_type(f_obj.get("type"))
        spec_kwargs: dict[str, Any] = {
            "name": fname,
            "type": ftype,
            "instructions": str(f_obj.get("instruction") or f_obj.get("instructions") or ""),
        }
        if ftype == FieldType.LIST:
            spec_kwargs["items"] = str(f_obj.get("items") or "text")
        if ftype == FieldType.ENUM and isinstance(f_obj.get("enum"), list):
            spec_kwargs["enum"] = f_obj["enum"]
        field_specs[fname] = FieldSpec(**spec_kwargs)

        a_obj = answers_data[idx] if isinstance(answers_data[idx], dict) else {}
        is_null = bool(a_obj.get("null", False))
        raw_vals = a_obj.get("values") or []
        spans: list[SourceSpan] = []
        extracted_texts: list[str] = []
        for item in raw_vals:
            if isinstance(item, dict):
                txt = item.get("text")
                start = item.get("start")
                end = item.get("end")
                if txt is not None:
                    extracted_texts.append(str(txt))
                if isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(state):
                    spans.append(SourceSpan(start=start, end=end, text=state[start:end]))
            elif item is not None:
                extracted_texts.append(str(item))

        if is_null:
            labels[fname] = FieldLabel(
                value=None,
                status=ValueStatus.EXPLICIT_NULL,
                verification_tier=tier,
                verification_method=method,
            )
        elif ftype == FieldType.LIST:
            status = ValueStatus.PRESENT if extracted_texts else ValueStatus.EMPTY
            labels[fname] = FieldLabel(
                value=extracted_texts,
                status=status,
                evidence_spans=spans,
                verification_tier=tier,
                verification_method=method,
            )
        else:
            if not extracted_texts:
                labels[fname] = FieldLabel(
                    value=None,
                    status=ValueStatus.MISSING,
                    verification_tier=tier,
                    verification_method=method,
                )
            else:
                labels[fname] = FieldLabel(
                    value=extracted_texts[0],
                    status=ValueStatus.PRESENT,
                    accepted_alternatives=extracted_texts[1:],
                    evidence_spans=spans,
                    verification_tier=tier,
                    verification_method=method,
                )
    return field_specs, labels, None


class TasksourceProceduralAdapter(BaseSourceAdapter):
    def __init__(self) -> None:
        super().__init__(DATASET_SPECS["tasksource/procedural-extraction"])

    def convert_row(
        self, row: dict[str, Any], *, split: str = "train", config_name: str | None = None
    ) -> tuple[CanonicalRecord | None, str | None]:
        state = row.get("state")
        if not isinstance(state, str) or not state.strip():
            return None, "empty_state"
        meta = _maybe_json(row.get("metadata")) or {}
        if not isinstance(meta, dict):
            meta = {}
        fields, labels, err = _convert_tasksource_fields_answers(
            row.get("fields"),
            row.get("answers"),
            state,
            tier=VerificationTier.SILVER,
            method="upstream_procedural_unreverified",
        )
        if err:
            return None, err
        src_id = str(row.get("id") or stable_doc_id(self.spec.repo_id, state))
        family = str(meta.get("family") or config_name or row.get("source") or "procedural")
        return (
            CanonicalRecord(
                record_id=f"ts_proc::{src_id}",
                document_id=stable_doc_id(self.spec.repo_id, state),
                source_dataset=self.spec.repo_id,
                source_record_id=src_id,
                source_revision=self.spec.revision,
                source_split=str(row.get("split") or split),
                source_license=self.spec.license,
                commercial_allowed=self.spec.commercial_allowed,
                redistribution_allowed=self.spec.redistribution_allowed,
                provenance={"config": config_name or self.spec.default_config, "metadata": meta},
                document_text=state,
                language="en",
                document_category=family,
                schema_family=family,
                difficulty=_level_to_difficulty(row.get("level") or meta.get("level")),
                fields=fields,
                original_labels=labels,
                verification_method="upstream_procedural_unreverified",
                verification_tier=VerificationTier.SILVER,
                split_group_id=f"ts_proc::{family}",
            ),
            None,
        )


class TasksourceSyntheticAdapter(BaseSourceAdapter):
    def __init__(self) -> None:
        super().__init__(DATASET_SPECS["tasksource/synthetic-extraction"])

    def convert_row(
        self, row: dict[str, Any], *, split: str = "train", config_name: str | None = None
    ) -> tuple[CanonicalRecord | None, str | None]:
        state = row.get("state")
        if not isinstance(state, str) or not state.strip():
            return None, "empty_state"
        meta = _maybe_json(row.get("metadata")) or {}
        if not isinstance(meta, dict):
            meta = {}
        fields, labels, err = _convert_tasksource_fields_answers(
            row.get("fields"),
            row.get("answers"),
            state,
            tier=VerificationTier.BRONZE,
            method="upstream_synthetic_labels",
        )
        if err:
            return None, err
        src_id = str(row.get("id") or stable_doc_id(self.spec.repo_id, state))
        domain = str(meta.get("domain") or "synthetic")
        schema_id = str(meta.get("schema_id") or domain)
        return (
            CanonicalRecord(
                record_id=f"ts_synth::{src_id}",
                document_id=stable_doc_id(self.spec.repo_id, state),
                source_dataset=self.spec.repo_id,
                source_record_id=src_id,
                source_revision=self.spec.revision,
                source_split=str(row.get("split") or split),
                source_license=self.spec.license,
                commercial_allowed=self.spec.commercial_allowed,
                redistribution_allowed=self.spec.redistribution_allowed,
                provenance={"metadata": meta},
                document_text=state,
                language="en",
                document_category=domain,
                schema_family=schema_id,
                difficulty=Difficulty.MEDIUM,
                fields=fields,
                original_labels=labels,
                verification_method="upstream_synthetic_labels",
                verification_tier=VerificationTier.BRONZE,
                split_group_id=f"ts_synth::{schema_id}",
            ),
            None,
        )


class TasksourceJevAdapter(BaseSourceAdapter):
    def __init__(self) -> None:
        super().__init__(DATASET_SPECS["tasksource/tasksource-jev-typed-decisions"])

    def convert_row(
        self, row: dict[str, Any], *, split: str = "train", config_name: str | None = None
    ) -> tuple[CanonicalRecord | None, str | None]:
        state = row.get("state")
        if not isinstance(state, str) or not state.strip():
            return None, "empty_state"
        fields, labels, err = _convert_tasksource_fields_answers(
            row.get("fields"),
            row.get("answers"),
            state,
            tier=VerificationTier.SILVER,
            method="upstream_harmonized_nlp_labels",
        )
        if err:
            return None, err
        row_license = str(row.get("license") or "other")
        row_use = str(row.get("license_use") or "unknown").lower()
        commercial = row_use == "commercial"
        redist = "non-commercial" not in row_license.lower() and "nc" not in row_license.lower()
        src_id = str(row.get("id") or stable_doc_id(self.spec.repo_id, state))
        src_name = str(row.get("source") or "jev")
        return (
            CanonicalRecord(
                record_id=f"ts_jev::{src_id}",
                document_id=stable_doc_id(self.spec.repo_id, state),
                source_dataset=self.spec.repo_id,
                source_record_id=src_id,
                source_revision=self.spec.revision,
                source_split=str(row.get("split") or split),
                source_license=row_license,
                commercial_allowed=commercial,
                redistribution_allowed=redist,
                provenance={"upstream_source": src_name, "license_use": row_use},
                document_text=state,
                language="en",
                document_category=src_name,
                schema_family=src_name,
                difficulty=Difficulty.MEDIUM,
                fields=fields,
                original_labels=labels,
                verification_method="upstream_harmonized_nlp_labels",
                verification_tier=VerificationTier.SILVER,
                split_group_id=f"ts_jev::{src_name}",
            ),
            None,
        )


def _json_schema_prop_to_field(name: str, prop: dict[str, Any]) -> FieldSpec:
    raw_type = prop.get("type", "string")
    nullable = False
    if isinstance(raw_type, list):
        nullable = "null" in raw_type
        non_null = [t for t in raw_type if t != "null"]
        primary_type = non_null[0] if non_null else "string"
    else:
        primary_type = str(raw_type)

    if "enum" in prop and isinstance(prop["enum"], list):
        ftype = FieldType.ENUM
    elif primary_type in {"integer"}:
        ftype = FieldType.NUMBER
    elif primary_type in {"number"}:
        ftype = FieldType.NUMBER
    elif primary_type in {"boolean"}:
        ftype = FieldType.BOOLEAN
    elif primary_type in {"array"}:
        ftype = FieldType.LIST
    elif primary_type in {"object"}:
        ftype = FieldType.OBJECT
    else:
        # Detect date/time hints from format or name
        fmt = str(prop.get("format") or "").lower()
        if fmt == "date":
            ftype = FieldType.DATE
        elif fmt == "time":
            ftype = FieldType.TIME
        elif fmt == "date-time":
            ftype = FieldType.DATETIME
        else:
            ftype = FieldType.TEXT

    kwargs: dict[str, Any] = {
        "name": name,
        "type": ftype,
        "instructions": str(prop.get("description") or ""),
        "nullable": nullable,
    }
    if primary_type == "integer":
        kwargs["integer"] = True
    if "enum" in prop and isinstance(prop["enum"], list):
        kwargs["enum"] = prop["enum"]
    if ftype == FieldType.LIST:
        items = prop.get("items")
        if isinstance(items, dict):
            if items.get("type") == "object":
                kwargs["items"] = items
            else:
                kwargs["items"] = str(items.get("type") or "text")
        else:
            kwargs["items"] = "text"
    if ftype == FieldType.OBJECT and isinstance(prop.get("properties"), dict):
        kwargs["properties"] = {
            k: _json_schema_prop_to_field(k, v)
            for k, v in prop["properties"].items()
            if isinstance(v, dict)
        }
    return FieldSpec(**kwargs)


class LiquidAIStructuredAdapter(BaseSourceAdapter):
    def __init__(self) -> None:
        super().__init__(DATASET_SPECS["LiquidAI/structured-extraction"])

    def convert_row(
        self, row: dict[str, Any], *, split: str = "train", config_name: str | None = None
    ) -> tuple[CanonicalRecord | None, str | None]:
        doc = row.get("document")
        if not isinstance(doc, str) or not doc.strip():
            return None, "empty_document"
        schema_obj = _maybe_json(row.get("schema"))
        extraction_obj = _maybe_json(row.get("extraction"))
        if not isinstance(schema_obj, dict) or not isinstance(schema_obj.get("properties"), dict):
            return None, "invalid_json_schema"
        if not isinstance(extraction_obj, dict):
            return None, "invalid_extraction_json"

        fields: dict[str, FieldSpec] = {}
        labels: dict[str, FieldLabel] = {}
        for name, prop in schema_obj["properties"].items():
            if not isinstance(prop, dict):
                continue
            fields[name] = _json_schema_prop_to_field(name, prop)
            if name not in extraction_obj:
                labels[name] = FieldLabel(
                    value=None,
                    status=ValueStatus.MISSING,
                    verification_tier=VerificationTier.BRONZE,
                    verification_method="upstream_liquidai_labels",
                )
            else:
                val = extraction_obj[name]
                if val is None:
                    status = ValueStatus.EXPLICIT_NULL
                elif val == "" or val == [] or val == {}:
                    status = ValueStatus.EMPTY
                else:
                    status = ValueStatus.PRESENT
                labels[name] = FieldLabel(
                    value=val,
                    status=status,
                    verification_tier=VerificationTier.BRONZE,
                    verification_method="upstream_liquidai_labels",
                )
        if not fields:
            return None, "empty_schema_properties"
        src_id = str(row.get("id") or stable_doc_id(self.spec.repo_id, doc))
        doc_type = str(row.get("doc_type") or "general")
        lang = str(row.get("language") or "en")
        return (
            CanonicalRecord(
                record_id=f"liquidai::{src_id}",
                document_id=stable_doc_id(self.spec.repo_id, doc),
                source_dataset=self.spec.repo_id,
                source_record_id=src_id,
                source_revision=self.spec.revision,
                source_split=split,
                source_license=self.spec.license,
                commercial_allowed=self.spec.commercial_allowed,
                redistribution_allowed=self.spec.redistribution_allowed,
                provenance={"doc_type": doc_type, "schema_title": schema_obj.get("title")},
                document_text=doc,
                language=lang,
                document_category=doc_type,
                schema_family=doc_type,
                difficulty=Difficulty.MEDIUM,
                fields=fields,
                original_labels=labels,
                verification_method="upstream_liquidai_labels",
                verification_tier=VerificationTier.BRONZE,
                split_group_id=f"liquidai::{doc_type}",
            ),
            None,
        )


_CLASS_RE = re.compile(r"class\s+([A-Za-z_][A-Za-z0-9_]*)\s*:")
_CALL_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\(([^)]*)\)")


class GuideXAdapter(BaseSourceAdapter):
    def __init__(self) -> None:
        super().__init__(DATASET_SPECS["HiTZ/GuideX_pre-training_data"])

    def convert_row(
        self, row: dict[str, Any], *, split: str = "train", config_name: str | None = None
    ) -> tuple[CanonicalRecord | None, str | None]:
        sentence = row.get("unlabelled_sentence")
        schema_code = row.get("text")
        labels_code = row.get("labels")
        if not isinstance(sentence, str) or not sentence.strip():
            return None, "empty_sentence"
        if not isinstance(schema_code, str) or not isinstance(labels_code, str):
            return None, "missing_guidex_code"

        classes = _CLASS_RE.findall(schema_code)
        if not classes:
            return None, "no_dataclass_found"
        fields: dict[str, FieldSpec] = {
            cls_name: FieldSpec(
                name=cls_name,
                type=FieldType.LIST,
                items="text",
                instructions=f"Extract all {cls_name} mentions.",
            )
            for cls_name in classes
        }
        grouped: dict[str, list[str]] = {c: [] for c in classes}
        for cls_name, args_str in _CALL_RE.findall(labels_code):
            if cls_name in grouped:
                # Extract first quoted string argument
                m = re.search(r'"([^"]+)"|\'([^\']+)\'', args_str)
                if m:
                    grouped[cls_name].append(m.group(1) or m.group(2))

        labels: dict[str, FieldLabel] = {}
        for cls_name in classes:
            vals = grouped[cls_name]
            labels[cls_name] = FieldLabel(
                value=vals,
                status=ValueStatus.PRESENT if vals else ValueStatus.EMPTY,
                verification_tier=VerificationTier.BRONZE,
                verification_method="upstream_guidex_silver",
            )
        src_id = str(row.get("ids") or stable_doc_id(self.spec.repo_id, sentence))
        task_id = str(row.get("task_id") or "guidex")
        return (
            CanonicalRecord(
                record_id=f"guidex::{stable_doc_id(self.spec.repo_id, src_id + sentence[:80])}",
                document_id=stable_doc_id(self.spec.repo_id, sentence),
                source_dataset=self.spec.repo_id,
                source_record_id=src_id,
                source_revision=self.spec.revision,
                source_split=split,
                source_license=self.spec.license,
                commercial_allowed=self.spec.commercial_allowed,
                redistribution_allowed=self.spec.redistribution_allowed,
                provenance={"task_id": task_id},
                document_text=sentence,
                language="en",
                document_category=task_id,
                schema_family=task_id,
                difficulty=Difficulty.MEDIUM,
                fields=fields,
                original_labels=labels,
                verification_method="upstream_guidex_silver",
                verification_tier=VerificationTier.BRONZE,
                split_group_id=f"guidex::{task_id}",
            ),
            None,
        )


class LocalLlamaTypedAdapter(BaseSourceAdapter):
    def __init__(self) -> None:
        super().__init__(DATASET_SPECS["LocalLLaMA/typed-extraction"])

    def convert_row(
        self, row: dict[str, Any], *, split: str = "train", config_name: str | None = None
    ) -> tuple[CanonicalRecord | None, str | None]:
        state = row.get("state")
        if not isinstance(state, str) or not state.strip():
            return None, "empty_state"
        raw_fields = _maybe_json(row.get("fields"))
        raw_gold = _maybe_json(row.get("gold"))
        if not isinstance(raw_fields, dict) or not raw_fields:
            return None, "invalid_fields"
        if not isinstance(raw_gold, dict):
            return None, "invalid_gold"

        fields: dict[str, FieldSpec] = {}
        labels: dict[str, FieldLabel] = {}
        for fname, fspec in raw_fields.items():
            if not isinstance(fspec, dict):
                continue
            ftype = map_field_type(fspec.get("type"))
            opts = fspec.get("options") if isinstance(fspec.get("options"), dict) else {}
            spec_kwargs: dict[str, Any] = {
                "name": fname,
                "type": ftype,
                "instructions": str(fspec.get("instructions") or ""),
            }
            if ftype == FieldType.LIST:
                spec_kwargs["items"] = str(opts.get("items") or fspec.get("items") or "text")
            if isinstance(opts.get("enum"), list):
                spec_kwargs["enum"] = opts["enum"]
            fields[fname] = FieldSpec(**spec_kwargs)

            g = raw_gold.get(fname)
            if not isinstance(g, dict):
                labels[fname] = FieldLabel(
                    value=None,
                    status=ValueStatus.MISSING,
                    verification_tier=VerificationTier.SILVER,
                    verification_method="upstream_localllama_gold",
                )
                continue
            val = g.get("value")
            alts = g.get("alts") if isinstance(g.get("alts"), list) else []
            spans: list[SourceSpan] = []
            for sp in g.get("spans") or []:
                if (
                    isinstance(sp, (list, tuple))
                    and len(sp) == 2
                    and isinstance(sp[0], int)
                    and isinstance(sp[1], int)
                    and 0 <= sp[0] <= sp[1] <= len(state)
                ):
                    spans.append(SourceSpan(start=sp[0], end=sp[1], text=state[sp[0] : sp[1]]))
            status = ValueStatus.EXPLICIT_NULL if val is None else ValueStatus.PRESENT
            labels[fname] = FieldLabel(
                value=val,
                status=status,
                accepted_alternatives=alts,
                evidence_spans=spans,
                verification_tier=VerificationTier.SILVER,
                verification_method="upstream_localllama_gold",
            )

        if not fields:
            return None, "empty_fields"
        src_id = str(row.get("id") or stable_doc_id(self.spec.repo_id, state))
        family = str(row.get("family") or "typed-extraction")
        ref_date = row.get("reference_date")
        if ref_date in (None, "None", "null", ""):
            ref_date = None
        return (
            CanonicalRecord(
                record_id=f"localllama::{src_id}",
                document_id=stable_doc_id(self.spec.repo_id, state),
                source_dataset=self.spec.repo_id,
                source_record_id=src_id,
                source_revision=self.spec.revision,
                source_split=split,
                source_license=self.spec.license,
                commercial_allowed=self.spec.commercial_allowed,
                redistribution_allowed=self.spec.redistribution_allowed,
                provenance={"origin": row.get("origin"), "held_out": row.get("held_out")},
                document_text=state,
                reference_date=str(ref_date) if ref_date is not None else None,
                language="en",
                document_category=family,
                schema_family=family,
                difficulty=Difficulty.MEDIUM,
                fields=fields,
                original_labels=labels,
                verification_method="upstream_localllama_gold",
                verification_tier=VerificationTier.SILVER,
                split_group_id=f"localllama::{family}",
            ),
            None,
        )


ADAPTER_REGISTRY: dict[str, BaseSourceAdapter] = {
    "tasksource/procedural-extraction": TasksourceProceduralAdapter(),
    "tasksource/synthetic-extraction": TasksourceSyntheticAdapter(),
    "LiquidAI/structured-extraction": LiquidAIStructuredAdapter(),
    "LocalLLaMA/typed-extraction": LocalLlamaTypedAdapter(),
    "tasksource/tasksource-jev-typed-decisions": TasksourceJevAdapter(),
    "HiTZ/GuideX_pre-training_data": GuideXAdapter(),
}


PROCEDURAL_SUBSETS: tuple[str, ...] = (
    "business_document_extraction",
    "conditional_list_extraction",
    "date_range_extraction",
    "html_extraction",
    "log_query_extraction",
    "lookalike_field_extraction",
    "nested_structure_extraction",
    "record_field_extraction",
    "relational_span_extraction",
    "spec_match_extraction",
    "state_update_extraction",
    "structure_lookup_extraction",
    "typed_mention_extraction",
)


def ingest_pilot_sources(total_limit: int = 500) -> tuple[list[CanonicalRecord], list[IngestionResult]]:
    """Ingest a stratified pilot across registered public datasets."""
    allocations = [
        ("tasksource/procedural-extraction", "business_document_extraction", "train", int(total_limit * 0.30)),
        ("tasksource/synthetic-extraction", "default", "train", int(total_limit * 0.25)),
        ("LiquidAI/structured-extraction", "default", "train", int(total_limit * 0.25)),
        ("LocalLLaMA/typed-extraction", "default", "train", int(total_limit * 0.15)),
        ("tasksource/tasksource-jev-typed-decisions", "extraction", "train", max(1, total_limit - int(total_limit * 0.95))),
    ]
    all_records: list[CanonicalRecord] = []
    results: list[IngestionResult] = []
    for repo_id, cfg, split, count in allocations:
        adapter = ADAPTER_REGISTRY[repo_id]
        res = adapter.ingest_from_hf(limit=count, split=split, config_name=cfg)
        results.append(res)
        all_records.extend(res.records)
    return all_records, results


def ingest_expanded_sources(
    *,
    procedural_per_subset: int = 230,
    synthetic_limit: int = 400,
    liquidai_limit: int = 400,
    localllama_limit: int = 200,
) -> tuple[list[CanonicalRecord], list[IngestionResult]]:
    """Ingest expanded multi-subset public extraction datasets for Phase 3."""
    all_records: list[CanonicalRecord] = []
    results: list[IngestionResult] = []

    proc_adapter = ADAPTER_REGISTRY["tasksource/procedural-extraction"]
    for subset in PROCEDURAL_SUBSETS:
        res = proc_adapter.ingest_from_hf(limit=procedural_per_subset, split="train", config_name=subset)
        results.append(res)
        all_records.extend(res.records)

    for repo_id, cfg, count in (
        ("tasksource/synthetic-extraction", "default", synthetic_limit),
        ("LiquidAI/structured-extraction", "default", liquidai_limit),
        ("LocalLLaMA/typed-extraction", "default", localllama_limit),
    ):
        adapter = ADAPTER_REGISTRY[repo_id]
        res = adapter.ingest_from_hf(limit=count, split="train", config_name=cfg)
        results.append(res)
        all_records.extend(res.records)

    return all_records, results
