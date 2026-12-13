"""Shared Flash contract rendering, semantic validation, and streaming I/O for Phase 19.

Pure Python at import time (no PyTorch/XGrammar import unless `FlashContractChecker`
is instantiated), so all default CPU tests run cleanly in `.venv` while full
tokenizer/BPE/XGrammar checks run cleanly in `.venv-ml`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

try:
    from jsonschema import Draft202012Validator
except ModuleNotFoundError:  # pragma: no cover - pure-Python fallback in minimal venv
    Draft202012Validator = None  # type: ignore[assignment]

from clairlet.data_factory.schema import (
    TRAINING_COMPATIBLE_OBSERVABILITY,
    Phase19SlotRecord,
    infer_observability_state,
)
from clairlet.runtime.duration_extractor import normalize_surface_duration_for_spec
from clairlet.runtime.flash import (
    FLASH_MODEL_ID,
    FLASH_MODEL_REVISION,
    build_field_json_schema,
    format_flash_slot_completion,
    format_flash_slot_prompt,
    parse_strict_json,
    resolve_slot_token_cap,
)
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldSpec,
    FieldType,
    ValueStatus,
)

TIME_RE = re.compile(
    r"^(?:[01]\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d{1,9})?)?(?:[+-](?:0\d|1\d|2[0-3]):[0-5]\d)?$"
)
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_INPUT_TOKENS: int = 3072


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def stable_hash(text: str) -> str:
    """Deterministic SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def field_spec_from_dict(name: str, data: dict[str, Any]) -> FieldSpec:
    """Reconstruct a validated `FieldSpec` from a plain dictionary."""
    props = None
    raw_props = data.get("properties")
    if isinstance(raw_props, dict):
        props = {
            child_name: field_spec_from_dict(child_name, child_data)
            for child_name, child_data in raw_props.items()
        }
    return FieldSpec(
        name=str(data.get("name", name)),
        type=FieldType(str(data["type"])),
        instructions=str(data.get("instructions", "")),
        nullable=bool(data.get("nullable", True)),
        integer=data.get("integer"),
        decimals=data.get("decimals"),
        unit=data.get("unit"),
        minimum=data.get("minimum"),
        maximum=data.get("maximum"),
        exclusive_minimum=data.get("exclusive_minimum"),
        exclusive_maximum=data.get("exclusive_maximum"),
        min_length=data.get("min_length"),
        max_length=data.get("max_length"),
        pattern=data.get("pattern"),
        enum=data.get("enum"),
        items=data.get("items"),
        max_items=data.get("max_items"),
        properties=props,
        ordered=bool(data.get("ordered", True)),
        constraints=dict(data.get("constraints", {})) if isinstance(data.get("constraints"), dict) else {},
    )


def render_flash_slot_from_record(
    record: Phase19SlotRecord | dict[str, Any],
) -> tuple[str, str, str, FieldSpec]:
    """Render exact Phase 18/19 Flash slot prompt and completion for a canonical slot record.

    Uses the validated Flash contract:
      - `boolean_prompt_mode="targeted_boolean"`
      - `strict_duration_iso=True`
      - `strict_date_pattern=True`
      - Assistant prefill ending with `{"<field_name>":`
      - Completion ` <json_value>}<|im_end|>`
    """
    row = record.to_slot_dict() if isinstance(record, Phase19SlotRecord) else dict(record)
    field_name = str(row["field_name"])
    spec_dict = dict(row.get("field_spec") or {})
    if not spec_dict:
        spec_dict = {
            "name": field_name,
            "type": str(row["field_type"]),
            "instructions": str(row.get("field_instructions", "")),
            "nullable": True,
        }
    spec = field_spec_from_dict(field_name, spec_dict)

    canon = CanonicalRecord(
        record_id=str(row["record_id"]),
        document_id=str(row["document_id"]),
        source_dataset=str(row["source_dataset"]),
        source_record_id=str(row["source_record_id"]),
        source_revision=str(row["source_revision"]),
        source_license=str(row["source_license"]),
        document_text=str(row["document_text"]),
        reference_date=row.get("reference_date"),
        language=str(row.get("language", "en")),
        schema_family=str(row.get("schema_family", "general")),
        fields={field_name: spec},
    )
    prompt = format_flash_slot_prompt(
        canon,
        field_name,
        spec,
        boolean_prompt_mode="targeted_boolean",
        strict_duration_iso=True,
    )
    status = ValueStatus(str(row["expected_status"]))
    target_val = row.get("expected_value") if status == ValueStatus.PRESENT else None
    bare = format_flash_slot_completion(target_val)
    completion = bare + "<|im_end|>"
    return prompt, bare, completion, spec


def _validate_against_json_schema(schema: dict[str, Any], value: Any) -> bool:
    """Validate `value` against a Draft 2020-12 field schema (uses jsonschema if installed)."""
    if Draft202012Validator is not None:
        return bool(Draft202012Validator(schema).is_valid(value))
    if "enum" in schema:
        return any(value == opt and type(value) is type(opt) for opt in schema["enum"])
    allowed = schema.get("type")
    if allowed is not None:
        allowed_list = [allowed] if isinstance(allowed, str) else list(allowed)
        if value is None:
            return "null" in allowed_list
        if isinstance(value, bool):
            if "boolean" not in allowed_list:
                return False
        elif isinstance(value, int):
            if "integer" not in allowed_list and "number" not in allowed_list:
                return False
        elif isinstance(value, float):
            if "number" not in allowed_list or not math.isfinite(value):
                return False
        elif isinstance(value, str):
            if "string" not in allowed_list:
                return False
            pat = schema.get("pattern")
            if pat is not None and not re.search(pat, value):
                return False
        elif isinstance(value, list):
            if "array" not in allowed_list:
                return False
            item_schema = schema.get("items")
            if isinstance(item_schema, dict):
                if not all(_validate_against_json_schema(item_schema, item) for item in value):
                    return False
        elif isinstance(value, dict):
            if "object" not in allowed_list:
                return False
            props = schema.get("properties", {})
            req = schema.get("required", [])
            if any(k not in value for k in req):
                return False
            if schema.get("additionalProperties") is False and any(k not in props for k in value):
                return False
            for k, v in value.items():
                if k in props and not _validate_against_json_schema(props[k], v):
                    return False
        else:
            return False
    return True


def is_valid_iso_date(value: Any) -> bool:
    """Strictly verify calendar validity of a YYYY-MM-DD ISO date string."""
    if not isinstance(value, str) or not ISO_DATE_RE.match(value):
        return False
    try:
        dt.date.fromisoformat(value)
    except ValueError:
        return False
    return True


def is_valid_iso_time(value: Any) -> bool:
    """Strictly verify 24-hour HH:MM[:SS[.fff]][±HH:MM] wall-clock time string."""
    return isinstance(value, str) and bool(TIME_RE.match(value))


def validate_slot_semantics(record: Phase19SlotRecord | dict[str, Any]) -> list[str]:
    """Run deterministic pure-Python semantic, schema, and evidence checks on one slot record.

    Returns an empty list when all checks pass, or a list of concrete error codes/reasons.
    """
    errors: list[str] = []
    try:
        slot = (
            record
            if isinstance(record, Phase19SlotRecord)
            else Phase19SlotRecord.model_validate(record)
        )
    except Exception as exc:  # noqa: BLE001
        return [f"schema_validation_error:{exc}"]

    doc = slot.document_text
    if not doc or not doc.strip():
        errors.append("empty_document_text")

    # 1. Evidence span exact substring replay
    for idx, span in enumerate(slot.evidence_spans):
        if span.end > len(doc):
            errors.append(f"evidence_span_oob:{idx}")
        elif doc[span.start : span.end] != span.text:
            errors.append(f"evidence_span_mismatch:{idx}")

    # 2. Observability consistency
    inferred_obs = infer_observability_state(
        field_type=slot.field_type,
        expected_status=slot.expected_status,
        expected_value=slot.expected_value,
    )
    if slot.observability_state != inferred_obs:
        errors.append(
            f"observability_mismatch:declared={slot.observability_state},inferred={inferred_obs}"
        )

    # 3. Present vs non-present value checks
    if slot.expected_status == "present":
        if slot.expected_value is None:
            errors.append("present_status_with_null_value")
    elif slot.expected_status in {"missing", "explicit_null", "ambiguous"}:
        if slot.expected_value is not None:
            errors.append(f"{slot.expected_status}_status_with_non_null_value")

    # 4. FieldSpec reconstruction & JSON Schema validation
    try:
        spec = field_spec_from_dict(slot.field_name, slot.field_spec)
        schema = build_field_json_schema(
            spec,
            strict_date_pattern=True,
            allow_duration=True,
            strict_duration_iso=True,
        )
    except Exception as exc:  # noqa: BLE001
        errors.append(f"field_spec_error:{exc}")
        return errors

    if slot.training_compatible and slot.observability_state in TRAINING_COMPATIBLE_OBSERVABILITY:
        if not _validate_against_json_schema(schema, slot.expected_value):
            errors.append(f"json_schema_value_mismatch:{slot.field_type}")

        val = slot.expected_value
        if slot.expected_status == "present":
            if slot.field_type == "date" and not is_valid_iso_date(val):
                errors.append(f"invalid_iso_date:{val!r}")
            elif slot.field_type == "time" and not is_valid_iso_time(val):
                errors.append(f"invalid_iso_time:{val!r}")
            elif slot.field_type == "duration":
                sem_state, sem_val = normalize_surface_duration_for_spec(val, spec)
                if sem_state != "present" or sem_val is None:
                    errors.append(f"invalid_semantic_duration:{val!r}")
                if isinstance(val, (int, float)) and not isinstance(val, bool) and val < 0:
                    errors.append(f"negative_numeric_duration:{val!r}")
            elif slot.field_type == "number":
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    errors.append(f"invalid_number:{val!r}")
            elif slot.field_type == "boolean":
                if not isinstance(val, bool):
                    errors.append(f"invalid_boolean:{val!r}")
            elif slot.field_type == "text":
                if not isinstance(val, str) or not val.strip():
                    errors.append("empty_present_text")
            elif slot.field_type == "enum":
                if not spec.enum or val not in spec.enum:
                    errors.append(f"enum_value_outside_allowed:{val!r}")
            elif slot.field_type == "list":
                if not isinstance(val, list):
                    errors.append("non_list_value_for_list_field")
            elif slot.field_type == "object":
                if not isinstance(val, dict):
                    errors.append("non_dict_value_for_object_field")

    # 5. If prompt & completion already attached, check exact delimiter & JSON parseability
    if slot.completion_no_eos is not None:
        bare = slot.completion_no_eos
        if not bare.rstrip().endswith("}"):
            errors.append("missing_closing_brace")
        else:
            raw_val = bare.rstrip()[:-1].strip()
            try:
                parsed = parse_strict_json(raw_val)
                if slot.training_compatible and parsed != slot.expected_value:
                    errors.append("completion_value_mismatch")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"completion_json_parse_error:{exc}")
        if slot.completion is not None and slot.completion != bare + "<|im_end|>":
            errors.append("completion_eos_suffix_mismatch")

    return errors


class FlashContractChecker:
    """Lazy-loaded pinned Qwen3.5-0.8B tokenizer + XGrammar slot-contract verifier."""

    def __init__(self, *, max_input_tokens: int = MAX_INPUT_TOKENS) -> None:
        import xgrammar as xgr
        from transformers import AutoConfig, AutoTokenizer

        self.xgr = xgr
        self.max_input_tokens = max_input_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(
            FLASH_MODEL_ID,
            revision=FLASH_MODEL_REVISION,
            local_files_only=True,
        )
        self.eos_id = int(self.tokenizer.eos_token_id)
        config = AutoConfig.from_pretrained(
            FLASH_MODEL_ID,
            revision=FLASH_MODEL_REVISION,
            local_files_only=True,
        )
        self.compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo.from_huggingface(
                self.tokenizer,
                vocab_size=config.text_config.vocab_size,
                stop_token_ids=[self.eos_id],
            )
        )
        self._compiled_cache: dict[str, Any] = {}

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _compiled_grammar(self, spec: FieldSpec) -> Any:
        schema = build_field_json_schema(
            spec,
            strict_date_pattern=True,
            allow_duration=True,
            strict_duration_iso=True,
        )
        key = json.dumps(schema, sort_keys=True)
        compiled = self._compiled_cache.get(key)
        if compiled is None:
            grammar = self.xgr.Grammar.from_json_schema(key, any_whitespace=True)
            compiled = self.compiler.compile_grammar(
                f'{grammar}\nslot_value ::= [ \\t\\r\\n]* root [ \\t\\r\\n]* "}}"',
                root_rule_name="slot_value",
            )
            self._compiled_cache[key] = compiled
        return compiled

    def check_and_materialize(
        self,
        row: dict[str, Any],
        *,
        check_grammar: bool = True,
    ) -> tuple[dict[str, Any], list[str]]:
        """Render Flash prompt/completion and verify BPE, EOS, caps, and XGrammar acceptance."""
        errors = validate_slot_semantics(row)
        if errors:
            return dict(row), errors
        if not row.get("training_compatible", True):
            return dict(row), ["not_training_compatible"]

        prompt, bare, completion, spec = render_flash_slot_from_record(row)
        prompt_ids = self.encode(prompt)
        bare_ids = self.encode(bare)
        completion_ids = self.encode(completion)
        full_ids = self.encode(prompt + completion)

        if full_ids != prompt_ids + completion_ids:
            errors.append("assistant_bpe_boundary_mismatch")
        if completion_ids != [*bare_ids, self.eos_id]:
            errors.append("completion_eos_token_mismatch")
        if len(full_ids) > self.max_input_tokens:
            errors.append(f"input_cap_exceeded:{len(full_ids)}>{self.max_input_tokens}")
        out_cap = resolve_slot_token_cap(spec, list_cap_policy="schema_bounded")
        if len(bare_ids) > out_cap:
            errors.append(f"output_cap_exceeded:{len(bare_ids)}>{out_cap}")

        grammar_ok = False
        if check_grammar and not errors:
            compiled = self._compiled_grammar(spec)
            matcher = self.xgr.GrammarMatcher(compiled)
            accepted = all(matcher.accept_token(tok) for tok in bare_ids) and matcher.is_completed()
            if not accepted:
                errors.append("xgrammar_rejected_target")
            else:
                grammar_ok = True

        out = dict(row)
        out["prompt"] = prompt
        out["completion_no_eos"] = bare
        out["completion"] = completion
        out["prompt_tokens"] = len(prompt_ids)
        out["supervised_tokens"] = len(completion_ids)
        out["bpe_verified"] = "assistant_bpe_boundary_mismatch" not in errors
        out["grammar_verified"] = grammar_ok if check_grammar else None
        return out, errors


def iter_jsonl_streaming(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line without loading the entire file into RAM."""
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def write_jsonl_streaming(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write an iterable of JSON-serializable dicts to a JSONL file and return row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def write_parquet_from_jsonl(jsonl_path: Path, parquet_path: Path, *, batch_size: int = 5000) -> int:
    """Stream a canonical JSONL file into a compact Parquet file storing JSON-serialized complex fields."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            ("schema_version", pa.string()),
            ("record_id", pa.string()),
            ("document_id", pa.string()),
            ("source_record_id", pa.string()),
            ("source_dataset", pa.string()),
            ("source_revision", pa.string()),
            ("source_split", pa.string()),
            ("source_license", pa.string()),
            ("field_name", pa.string()),
            ("field_type", pa.string()),
            ("expected_status", pa.string()),
            ("observability_state", pa.string()),
            ("expected_value_json", pa.string()),
            ("language", pa.string()),
            ("document_genre", pa.string()),
            ("semantic_skill", pa.string()),
            ("schema_family", pa.string()),
            ("source_family", pa.string()),
            ("family_key", pa.string()),
            ("generator_family", pa.string()),
            ("renderer_family", pa.string()),
            ("annotation_provenance", pa.string()),
            ("admission_tier", pa.string()),
            ("verification_method", pa.string()),
            ("verification_tier", pa.string()),
            ("difficulty", pa.string()),
            ("training_compatible", pa.bool_()),
            ("partition_role", pa.string()),
            ("reservoir_category", pa.string()),
            ("supervised_tokens", pa.int32()),
            ("prompt_tokens", pa.int32()),
            ("row_json", pa.string()),
        ]
    )

    total = 0
    writer: pq.ParquetWriter | None = None
    buf: dict[str, list[Any]] = {name: [] for name in schema.names}

    def _flush() -> None:
        nonlocal writer
        if not buf["record_id"]:
            return
        table = pa.table(buf, schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(parquet_path, schema, compression="zstd")
        writer.write_table(table)
        for lst in buf.values():
            lst.clear()

    try:
        for row in iter_jsonl_streaming(jsonl_path):
            buf["schema_version"].append(str(row.get("schema_version", "")))
            buf["record_id"].append(str(row["record_id"]))
            buf["document_id"].append(str(row["document_id"]))
            buf["source_record_id"].append(str(row.get("source_record_id", "")))
            buf["source_dataset"].append(str(row["source_dataset"]))
            buf["source_revision"].append(str(row.get("source_revision", "")))
            buf["source_split"].append(str(row.get("source_split") or ""))
            buf["source_license"].append(str(row.get("source_license", "")))
            buf["field_name"].append(str(row["field_name"]))
            buf["field_type"].append(str(row["field_type"]))
            buf["expected_status"].append(str(row["expected_status"]))
            buf["observability_state"].append(str(row.get("observability_state", "")))
            buf["expected_value_json"].append(json.dumps(row.get("expected_value"), ensure_ascii=False))
            buf["language"].append(str(row.get("language", "en")))
            buf["document_genre"].append(str(row.get("document_genre", "general")))
            buf["semantic_skill"].append(str(row.get("semantic_skill", "general_extraction")))
            buf["schema_family"].append(str(row.get("schema_family", "general")))
            buf["source_family"].append(str(row.get("source_family", "")))
            buf["family_key"].append(str(row.get("family_key", "")))
            buf["generator_family"].append(str(row.get("generator_family") or ""))
            buf["renderer_family"].append(str(row.get("renderer_family") or ""))
            buf["annotation_provenance"].append(str(row.get("annotation_provenance", "unverified")))
            buf["admission_tier"].append(str(row.get("admission_tier", "quarantined")))
            buf["verification_method"].append(str(row.get("verification_method", "")))
            buf["verification_tier"].append(str(row.get("verification_tier", "bronze")))
            buf["difficulty"].append(str(row.get("difficulty", "medium")))
            buf["training_compatible"].append(bool(row.get("training_compatible", True)))
            buf["partition_role"].append(str(row.get("partition_role", "train")))
            buf["reservoir_category"].append(str(row.get("reservoir_category", "")))
            buf["supervised_tokens"].append(
                int(row["supervised_tokens"]) if row.get("supervised_tokens") is not None else None
            )
            buf["prompt_tokens"].append(
                int(row["prompt_tokens"]) if row.get("prompt_tokens") is not None else None
            )
            buf["row_json"].append(json.dumps(row, ensure_ascii=False))
            total += 1
            if len(buf["record_id"]) >= batch_size:
                _flush()
        _flush()
        if writer is None:
            empty_table = pa.table(buf, schema=schema)
            pq.write_table(empty_table, parquet_path, compression="zstd")
    finally:
        if writer is not None:
            writer.close()
    return total
