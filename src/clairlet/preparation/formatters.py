"""Converters from CanonicalRecord into split-aware SFT, field-level, head-target, and distillation views."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    FieldSpec,
    SplitName,
    ValueStatus,
    VerificationTier,
)

# Faithful adaptation of upstream Cloudflare/clairic prompt structure
# (the type contract is implemented locally in the Clairlet schema modules)
CLAIRIC_SYSTEM_PREAMBLE = (
    "Fill each field from the input with a value of its type. Text copies a span of the input. "
    "Numbers, dates, times, datetimes, and durations are read from the input or worked out from it. "
    "A list holds every matching value in input order. A field is not stated when the input does not determine it."
)


def _field_line(name: str, spec: FieldSpec) -> str:
    head = spec.type.value
    if spec.type.value == "list":
        item_t = spec.items if isinstance(spec.items, str) else "object"
        head = f"list of {item_t}"
    elif spec.type.value == "number":
        if spec.integer:
            head += ", integer"
        elif spec.decimals is not None:
            head += f", {spec.decimals} decimals"
    if spec.unit:
        head += f" ({spec.unit})"
    instr = " ".join(spec.instructions.split())
    return f"{name}: {head}." + (f" {instr}" if instr else "")


def serialize_sft_record(record: CanonicalRecord) -> dict[str, Any]:
    """Standard full-schema JSON SFT view using Qwen ChatML framing."""
    schema_desc = {
        fname: {
            "type": fspec.type.value,
            "instructions": fspec.instructions,
            **({"enum": fspec.enum} if fspec.enum else {}),
            **({"unit": fspec.unit} if fspec.unit else {}),
        }
        for fname, fspec in record.fields.items()
    }
    labels = record.effective_labels()
    target_obj = {
        fname: (None if labels[fname].status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} else labels[fname].value)
        for fname in record.fields
        if fname in labels
    }
    ref_line = f"\nReference date: {record.reference_date}" if record.reference_date else ""
    prompt = (
        "<|im_start|>system\n"
        f"{CLAIRIC_SYSTEM_PREAMBLE}\n"
        f"Fields:\n{json.dumps(schema_desc, ensure_ascii=False)}"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{record.document_text}{ref_line}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    completion = json.dumps(target_obj, ensure_ascii=False) + "<|im_end|>"
    return {
        "record_id": record.record_id,
        "document_id": record.document_id,
        "split": record.split.value,
        "source_dataset": record.source_dataset,
        "verification_tier": record.verification_tier.value,
        "prompt": prompt,
        "completion": completion,
    }


def format_clairic_field_prompt(
    record: CanonicalRecord, fname: str, fspec: FieldSpec, label: FieldLabel | None
) -> tuple[str, str]:
    """Format a single field query mirroring upstream Clairic's field-level prompt layout."""
    ref_line = f"\nReference date: {record.reference_date}" if record.reference_date else ""
    prompt = (
        "<|im_start|>system\n"
        f"{CLAIRIC_SYSTEM_PREAMBLE}\n"
        f"Fields:\n{_field_line(fname, fspec)}"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{record.document_text}{ref_line}"
        "<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
        f"{_field_line(fname, fspec)}\nAnswer:"
    )
    if label is None or label.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or label.value is None:
        target = " null<|im_end|>"
    else:
        target = " " + json.dumps(label.value, ensure_ascii=False) + "<|im_end|>"
    return prompt, target


def _write_jsonl_rows(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return len(rows)


def _filter_records(
    records: list[CanonicalRecord],
    split: SplitName | None,
    *,
    verified_only: bool = False,
) -> list[CanonicalRecord]:
    allowed_tiers = {VerificationTier.GOLD, VerificationTier.SILVER}
    return [
        r
        for r in records
        if not r.quarantined
        and (split is None or r.split == split)
        and (not verified_only or r.verification_tier in allowed_tiers)
    ]


def to_sft(
    records: list[CanonicalRecord],
    out_path: Path | None = None,
    *,
    split: SplitName | None = None,
    verified_only: bool = False,
) -> list[dict[str, Any]]:
    rows = [serialize_sft_record(r) for r in _filter_records(records, split, verified_only=verified_only)]
    if out_path is not None:
        _write_jsonl_rows(out_path, rows)
    return rows


def to_field_level(
    records: list[CanonicalRecord],
    out_path: Path | None = None,
    *,
    split: SplitName | None = None,
    verified_only: bool = False,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in _filter_records(records, split, verified_only=verified_only):
        labels = rec.effective_labels()
        for fname, fspec in rec.fields.items():
            lbl = labels.get(fname)
            prompt, completion = format_clairic_field_prompt(rec, fname, fspec, lbl)
            rows.append(
                {
                    "record_id": rec.record_id,
                    "document_id": rec.document_id,
                    "field_name": fname,
                    "field_type": fspec.type.value,
                    "split": rec.split.value,
                    "verification_tier": lbl.verification_tier.value if lbl else rec.verification_tier.value,
                    "prompt": prompt,
                    "completion": completion,
                }
            )
    if out_path is not None:
        _write_jsonl_rows(out_path, rows)
    return rows


def to_head_targets(
    records: list[CanonicalRecord],
    out_path: Path | None = None,
    *,
    split: SplitName | None = None,
) -> list[dict[str, Any]]:
    """Build specialized ClairicHead supervision targets and record missing internal signals."""
    rows: list[dict[str, Any]] = []
    for rec in _filter_records(records, split):
        labels = rec.effective_labels()
        field_targets = []
        for fname, fspec in rec.fields.items():
            lbl = labels.get(fname)
            is_null = lbl is None or lbl.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or lbl.value is None
            field_targets.append(
                {
                    "field_name": fname,
                    "field_type": fspec.type.value,
                    "is_null": is_null,
                    "value": None if is_null else lbl.value,
                    "normalized_value": lbl.normalized_value if lbl else None,
                    "char_spans": [[sp.start, sp.end] for sp in (lbl.evidence_spans if lbl else [])],
                    "missing_supervision": [
                        "teacher_hidden_states",
                        "teacher_slot_logits",
                        "teacher_bin_distribution",
                    ],
                }
            )
        rows.append(
            {
                "record_id": rec.record_id,
                "document_id": rec.document_id,
                "split": rec.split.value,
                "document_text": rec.document_text,
                "reference_date": rec.reference_date,
                "field_targets": field_targets,
            }
        )
    if out_path is not None:
        _write_jsonl_rows(out_path, rows)
    return rows


def to_distillation(
    records: list[CanonicalRecord],
    out_path: Path | None = None,
    *,
    split: SplitName | None = None,
) -> list[dict[str, Any]]:
    """Response-level distillation view combining verified truth and recorded teacher predictions."""
    rows: list[dict[str, Any]] = []
    for rec in _filter_records(records, split):
        labels = rec.effective_labels()
        latest_teacher = next((r for r in reversed(rec.teacher_runs) if r.error is None), None)
        rows.append(
            {
                "record_id": rec.record_id,
                "document_id": rec.document_id,
                "split": rec.split.value,
                "document_text": rec.document_text,
                "verified_targets": {k: v.value for k, v in labels.items()},
                "teacher_name": latest_teacher.teacher_name if latest_teacher else None,
                "teacher_predictions": (
                    {
                        k: {
                            "value": v.value,
                            "confidence": v.confidence,
                            "p_null": v.p_null,
                        }
                        for k, v in latest_teacher.predictions.items()
                    }
                    if latest_teacher
                    else {}
                ),
                "note": "Use verified_targets as primary truth; reserve confidence calibration for held-out student predictions.",
            }
        )
    if out_path is not None:
        _write_jsonl_rows(out_path, rows)
    return rows


def export_all_splits(
    records: list[CanonicalRecord],
    artifacts_dir: Path,
    fmt: str,
) -> dict[str, tuple[str, int]]:
    """Export explicit per-split JSONL files (train, validation, calibration, test)."""
    split_list = (SplitName.TRAIN, SplitName.VALIDATION, SplitName.CALIBRATION, SplitName.TEST)
    summary: dict[str, tuple[str, int]] = {}
    for sp in split_list:
        if fmt == "sft":
            out = artifacts_dir / f"{sp.value}_sft.jsonl"
            rows = to_sft(records, out, split=sp)
        elif fmt == "field-level":
            out = artifacts_dir / f"{sp.value}_field_level.jsonl"
            rows = to_field_level(records, out, split=sp)
        elif fmt == "head-targets":
            out = artifacts_dir / f"{sp.value}_head_targets.jsonl"
            rows = to_head_targets(records, out, split=sp)
        elif fmt == "distill":
            out = artifacts_dir / f"{sp.value}_distill.jsonl"
            rows = to_distillation(records, out, split=sp)
        else:
            raise ValueError(f"Unsupported export format: {fmt}")
        summary[sp.value] = (str(out), len(rows))
    return summary
