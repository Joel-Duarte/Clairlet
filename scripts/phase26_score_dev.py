"""Score the frozen fresh natural Phase 26 development cohort with Flash slots.

This command is dev-only. Each source ``record_id`` is extracted independently
with its complete schema. Prediction and exactness keys are ``(record_id,
field_name)``; document accuracy aggregates every requested row by
``document_id`` so omitted, invalid, or incorrect fields fail the document.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import inspect
import json
import math
import re
import resource
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from clairlet.data_factory.contracts import field_spec_from_dict
from clairlet.preparation.formatters import CLAIRIC_SYSTEM_PREAMBLE
from clairlet.runtime.backbones.base import BackboneLoadOptions
from clairlet.runtime.backbones.hf_causal import HuggingFaceCausalLoader
from clairlet.runtime.backbones.liquid import LiquidBackboneAdapter
from clairlet.runtime.backbones.qwen import Qwen35BackboneLoader
from clairlet.runtime.flash import (
    FlashConfig,
    FlashExtractor,
    format_flash_slot_prompt,
    typed_values_equal,
)
from clairlet.schemas.canonical import CanonicalRecord, FieldSpec

ROOT = Path(__file__).resolve().parents[1]
DEV_ROWS = ROOT / "data/phase26/fresh_natural_dev.jsonl"
DEV_MATERIALIZATION_MANIFEST = ROOT / "artifacts/phase26_dev_materialization_manifest.json"
SCREEN_ROWS = ROOT / "data/phase26/fresh_natural_dev_screen.jsonl"
SCREEN_MATERIALIZATION_MANIFEST = ROOT / "artifacts/phase26_dev_screen_manifest.json"
RUNTIME_FLASH_PATH = ROOT / "src/clairlet/runtime/flash.py"
PHASE25_SCORER_PATH = ROOT / "scripts/phase25_score_backbone.py"
PREDICTION_ROOT = ROOT / "data/phase26/predictions"
RELEASE_TARGET = 0.85
ABSENT_STATES = {"missing", "explicit_null"}
OUTPUT_STATES = {"present", "missing", "explicit_null", "ambiguous", "invalid", "unsupported"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _length_bin(text: str) -> str:
    if len(text) < 512:
        return "<512"
    if len(text) < 2048:
        return "512-2047"
    return ">=2048"


def row_spec(row: dict[str, Any]) -> FieldSpec:
    name = str(row["field_name"])
    data = dict(row.get("field_spec") or {})
    data.setdefault("name", name)
    data.setdefault("type", str(row["field_type"]))
    data.setdefault("instructions", str(row.get("field_instructions", "")))
    data.setdefault("nullable", True)
    spec = field_spec_from_dict(name, data)
    if spec.name != name or spec.type.value != str(row["field_type"]):
        raise ValueError(f"Schema metadata mismatch for ({row['record_id']}, {name})")
    return spec


def canonical_record(
    record_rows: list[dict[str, Any]], *, cohort: str = "fresh_natural_dev"
) -> CanonicalRecord:
    """Build the inference-only record; no target/evidence property is copied."""
    if not record_rows:
        raise ValueError("Cannot build an empty record request")
    first = record_rows[0]
    record_id = str(first["record_id"])
    document_id = str(first["document_id"])
    fields: dict[str, FieldSpec] = {}
    for row in record_rows:
        if str(row["record_id"]) != record_id or str(row["document_id"]) != document_id:
            raise ValueError("Record request rows have inconsistent identifiers")
        name = str(row["field_name"])
        if name in fields:
            raise ValueError(f"Duplicate requested field within record {record_id}: {name}")
        fields[name] = row_spec(row)
    shared = (
        "source_dataset", "source_record_id", "source_revision", "source_split",
        "source_license", "document_text", "language", "reference_date",
        "document_genre", "schema_family", "commercial_allowed", "redistribution_allowed",
    )
    for row in record_rows[1:]:
        for key in shared:
            if row.get(key) != first.get(key):
                raise ValueError(f"Record {record_id} has conflicting {key}")
    # Construct only from inference inputs and provenance. Gold/status/evidence
    # keys are deliberately not passed into CanonicalRecord.
    return CanonicalRecord(
        record_id=record_id,
        document_id=document_id,
        source_dataset=str(first.get("source_dataset", "unknown")),
        source_record_id=str(first.get("source_record_id", record_id)),
        source_revision=str(first.get("source_revision", "unknown")),
        source_split=first.get("source_split"),
        source_license=str(first.get("source_license", "unknown")),
        commercial_allowed=bool(first.get("commercial_allowed", False)),
        redistribution_allowed=bool(first.get("redistribution_allowed", False)),
        provenance={"phase": 26, "cohort": cohort},
        document_text=str(first["document_text"]),
        reference_date=first.get("reference_date"),
        language=str(first.get("language", "en")),
        document_category=str(first.get("document_genre", "general")),
        schema_family=str(first.get("schema_family", "general")),
        fields=fields,
        original_labels={},
        verified_labels={},
        teacher_runs=[],
    )


def _field_exact(row: dict[str, Any], prediction: dict[str, Any] | None) -> tuple[bool, bool, bool]:
    """Return exact, status-correct, and structurally-valid indicators."""
    if prediction is None:
        return False, False, False
    state = str(prediction.get("state", "invalid"))
    valid = prediction.get("valid") is True and state in OUTPUT_STATES and state != "invalid"
    status_ok = state == str(row["expected_status"])
    if not valid or not status_ok:
        return False, status_ok, bool(valid)
    expected_status = str(row["expected_status"])
    if expected_status in ABSENT_STATES:
        return True, True, True
    spec = row_spec(row)
    actual = prediction.get("value")
    if typed_values_equal(spec, row.get("expected_value"), actual, row.get("reference_date")):
        return True, True, True
    for alternative in row.get("accepted_alternatives") or []:
        if typed_values_equal(spec, alternative, actual, row.get("reference_date")):
            return True, True, True
    return False, True, True


def score_metrics(
    source_rows: list[dict[str, Any]],
    predictions: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Compute field and all-requested document metrics from row-keyed outputs."""
    source_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    doc_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_rows:
        key = (str(row["record_id"]), str(row["field_name"]))
        if key in source_by_key:
            raise ValueError(f"Duplicate source request key {key}")
        source_by_key[key] = row
        doc_rows[str(row["document_id"])].append(row)
    for document_id, rows in doc_rows.items():
        shared = (
            "family_key", "source_dataset", "source_family", "source_revision",
            "source_split", "source_license", "language", "document_text",
        )
        first = rows[0]
        for row in rows[1:]:
            if any(row.get(name) != first.get(name) for name in shared):
                raise ValueError(f"Document {document_id} has conflicting shared metadata")
    extra_keys = set(predictions) - set(source_by_key)
    if extra_keys:
        raise ValueError("Prediction output contains unrequested (record_id, field_name) keys")

    field_buckets: dict[str, Counter[str]] = defaultdict(Counter)
    doc_buckets: dict[str, Counter[str]] = defaultdict(Counter)
    exact_count = status_count = valid_count = 0
    omitted_count = invalid_count = 0
    field_pass: dict[tuple[str, str], bool] = {}
    for key, row in source_by_key.items():
        prediction = predictions.get(key)
        exact, status_ok, valid = _field_exact(row, prediction)
        exact_count += exact
        status_count += status_ok
        valid_count += valid
        omitted_count += prediction is None
        invalid_count += prediction is not None and not valid
        field_pass[key] = exact
        dims = (
            ("all", "all"),
            ("source", str(row.get("source_dataset", "unknown"))),
            ("type", str(row["field_type"])),
            ("language", str(row.get("language", "unknown"))),
            ("length", _length_bin(str(row["document_text"]))),
        )
        for dimension, value in dims:
            bucket = field_buckets[f"{dimension}:{value}"]
            bucket["fields"] += 1
            bucket["exact"] += exact
            bucket["status"] += status_ok
            bucket["valid"] += valid

    document_passed = 0
    for document_id, rows in doc_rows.items():
        passed = True
        first = rows[0]
        for row in rows:
            key = (str(row["record_id"]), str(row["field_name"]))
            passed = passed and field_pass[key]
        document_passed += passed
        dims = (
            ("all", "all"),
            ("source", str(first.get("source_dataset", "unknown"))),
            ("language", str(first.get("language", "unknown"))),
            ("length", _length_bin(str(first["document_text"]))),
        )
        for dimension, value in dims:
            bucket = doc_buckets[f"{dimension}:{value}"]
            bucket["documents"] += 1
            bucket["exact"] += passed

    def rate(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 6) if denominator else None

    return {
        "requested_fields": len(source_by_key),
        "requested_documents": len(doc_rows),
        "field_exact_value_and_status": rate(exact_count, len(source_by_key)),
        "field_status_accuracy": rate(status_count, len(source_by_key)),
        "field_structural_validity": rate(valid_count, len(source_by_key)),
        "field_denominator": len(source_by_key),
        "omitted_field_outputs": omitted_count,
        "invalid_field_outputs": invalid_count,
        "all_requested_exact_document_accuracy": rate(document_passed, len(doc_rows)),
        "all_requested_documents_correct": document_passed,
        "document_denominator": len(doc_rows),
        "field_slices": {
            name: {
                "fields": bucket["fields"],
                "exact": rate(bucket["exact"], bucket["fields"]),
                "status": rate(bucket["status"], bucket["fields"]),
                "valid": rate(bucket["valid"], bucket["fields"]),
            }
            for name, bucket in sorted(field_buckets.items())
        },
        "document_slices": {
            name: {
                "documents": bucket["documents"],
                "all_requested_exact": rate(bucket["exact"], bucket["documents"]),
            }
            for name, bucket in sorted(doc_buckets.items())
        },
        "release_target": {
            "all_requested_exact_document_accuracy": RELEASE_TARGET,
            "unchanged": True,
            "phase26_development_score_is_release_qualification": False,
        },
    }


def prompt_contract() -> dict[str, Any]:
    function = ast.parse(inspect.getsource(format_flash_slot_prompt)).body[0]
    return {
        "renderer": "clairlet.runtime.flash.format_flash_slot_prompt",
        "renderer_function_ast_sha256": hashlib.sha256(
            ast.dump(function, include_attributes=False).encode("utf-8")
        ).hexdigest(),
        "system_preamble_sha256": hashlib.sha256(CLAIRIC_SYSTEM_PREAMBLE.encode("utf-8")).hexdigest(),
        "runtime_flash_sha256": sha256_file(RUNTIME_FLASH_PATH),
        "config": {
            "arm": "s2-boundary",
            "boolean_prompt_mode": "rich",
            "date_route": "slot_iso",
            "duration_route": "slot_surface_norm",
            "list_cap_policy": "schema_bounded",
            "max_input_tokens": 3072,
            "deterministic_temporal": False,
            "deterministic_lists": False,
            "system_of_record": "Phase25 independent constrained-field Flash path",
        },
    }


def _load_backbone(args: argparse.Namespace) -> Any:
    options = BackboneLoadOptions(
        model_id=args.model_id,
        revision=args.revision,
        device=args.device,
        dtype=args.dtype,
        local_files_only=True,
        trust_remote_code=args.trust_remote_code,
        adapter_path=str(args.adapter_path) if args.adapter_path else None,
        text_only=True,
        checkpoint_type=args.checkpoint_type,
        license_id=args.license_id,
    )
    if args.adapter == "qwen":
        return Qwen35BackboneLoader().load(options)
    if args.adapter == "liquid":
        return LiquidBackboneAdapter.from_pretrained(options)
    return HuggingFaceCausalLoader().load(options)


def _distribution_versions() -> dict[str, str | None]:
    versions = {}
    for package in ("torch", "transformers", "tokenizers", "xgrammar", "jsonschema", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _process_peak_rss_mib() -> float:
    """Return the process peak RSS with platform-specific ru_maxrss units."""
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = 1024.0 if sys.platform.startswith("linux") else 1024.0 * 1024.0
    return round(value / divisor, 3)


def _runtime_metrics(
    request_rows: list[dict[str, Any]],
    *,
    model_load_seconds: float | None,
    resident_memory_after_load: dict[str, Any] | None,
) -> dict[str, Any]:
    latencies = [float(row["latency_ms"]) for row in request_rows]
    first_fields = [
        float(row["time_to_first_field_ms"])
        for row in request_rows
        if row.get("time_to_first_field_ms") is not None
    ]
    p50 = statistics.median(latencies) if latencies else None
    p95 = (
        sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)]
        if latencies
        else None
    )
    total_prefill_tokens = sum(int(row["prefill_tokens"]) for row in request_rows)
    total_generated_tokens = sum(int(row["generated_tokens"]) for row in request_rows)
    total_prefill_ms = sum(float(row["prefill_ms"]) for row in request_rows)
    total_decode_ms = sum(float(row["decode_ms"]) for row in request_rows)
    return {
        "request_count": len(request_rows),
        "model_load_seconds": round(model_load_seconds, 3) if model_load_seconds is not None else None,
        "latency_ms": {
            "cold_first_request": round(latencies[0], 3) if latencies else None,
            "warm_p50": round(statistics.median(latencies[1:]), 3) if len(latencies) > 1 else None,
            "p50": round(p50, 3) if p50 is not None else None,
            "p95": round(p95, 3) if p95 is not None else None,
        },
        "time_to_first_field_ms_p50": round(statistics.median(first_fields), 3) if first_fields else None,
        "processed_prompt_tokens": total_prefill_tokens,
        "generated_tokens": total_generated_tokens,
        "prefill_model_forward_ms": round(total_prefill_ms, 3),
        "decode_loop_ms": round(total_decode_ms, 3),
        "prefill_model_forward_tokens_per_second": (
            round(total_prefill_tokens * 1000 / total_prefill_ms, 3) if total_prefill_ms else None
        ),
        "decode_loop_tokens_per_second": (
            round(total_generated_tokens * 1000 / total_decode_ms, 3) if total_decode_ms else None
        ),
        "resident_memory_after_load": resident_memory_after_load,
        "peak_process_rss_mib": _process_peak_rss_mib(),
        "peak_gpu_allocated_mib": max(
            (float(row["peak_gpu_allocated_mib"]) for row in request_rows),
            default=None,
        ),
        "peak_gpu_reserved_mib": max(
            (float(row["peak_gpu_reserved_mib"]) for row in request_rows),
            default=None,
        ),
    }


def _adapter_sha256(path: Path | None) -> str | None:
    if path is None:
        return None
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(sha256_file(file_path)))
    return digest.hexdigest()


def run_score(
    *,
    args: argparse.Namespace,
    extractor: Any | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    screening = bool(getattr(args, "screen_panel", False))
    cohort = "fresh_natural_dev_screen" if screening else "fresh_natural_dev"
    rows_path = SCREEN_ROWS if screening else DEV_ROWS
    materialization_path = SCREEN_MATERIALIZATION_MANIFEST if screening else DEV_MATERIALIZATION_MANIFEST
    if not rows_path.is_file() or not materialization_path.is_file():
        raise FileNotFoundError("Materialize the frozen Phase 26 development scoring cohort first")
    materialization = json.loads(materialization_path.read_text(encoding="utf-8"))
    if materialization.get("cohort") != cohort or materialization.get("development_only") is not True:
        raise ValueError("Scorer accepts only the frozen fresh Phase 26 development cohorts")
    if materialization.get("confirmation_or_reserve_labels_decoded") is not False:
        raise ValueError("Materialization manifest does not attest dev-only label access")
    if screening:
        if materialization.get("screening_only") is not True:
            raise ValueError("Screen-panel manifest does not attest screening-only use")
        if materialization.get("confirmation_or_reserve_payload_used") is not False:
            raise ValueError("Screen-panel manifest does not attest confirmation/reserve isolation")
        source = materialization.get("source", {})
        if source.get("rows_sha256") != sha256_file(DEV_ROWS):
            raise ValueError("Screen panel was not derived from the current frozen dev rows")
        if source.get("manifest_sha256") != sha256_file(DEV_MATERIALIZATION_MANIFEST):
            raise ValueError("Screen panel was not derived from the current dev manifest")
        row_info = materialization.get("panel_rows", {})
        expected_panel_hash = row_info.get("sha256")
    else:
        row_info = materialization.get("materialized_rows", {})
        expected_panel_hash = row_info.get("sha256")
    if sha256_file(rows_path) != expected_panel_hash:
        raise ValueError("Materialized development scoring row hash mismatch")
    active_prompt = prompt_contract()
    # The prompt/rendering contract is frozen at materialization time and must
    # still match exactly when the scorer is invoked.
    frozen_prompt = materialization.get("prompt_contract")
    if frozen_prompt is None:
        raise ValueError("Dev materialization manifest has no frozen prompt contract")
    if frozen_prompt != active_prompt:
        raise ValueError("Active Flash runtime/prompt differs from the frozen dev contract")
    scoring_contract = materialization.get("scoring_contract", {})
    if scoring_contract.get("implementation") != "scripts/phase26_score_dev.py":
        raise ValueError("Dev materialization manifest has no frozen Phase 26 scoring contract")
    if scoring_contract.get("implementation_sha256") != sha256_file(Path(__file__).resolve()):
        raise ValueError("Active Phase 26 scoring implementation differs from the frozen contract")

    rows = _read_rows(rows_path)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["record_id"])].append(row)
    model_load_seconds: float | None = None
    resident_memory_after_load: dict[str, Any] | None = None
    model_profile: dict[str, Any] | None = None
    if extractor is None:
        load_started = time.perf_counter()
        backbone = _load_backbone(args)
        config = FlashConfig(
            model_id=args.model_id,
            revision=args.revision,
            adapter_path=str(args.adapter_path) if args.adapter_path else None,
            checkpoint_type=args.checkpoint_type,
            license_id=args.license_id,
            trust_remote_code=args.trust_remote_code,
            dtype=args.dtype,
            text_only=True,
            default_arm="s2-boundary",
            max_input_tokens=3072,
            boolean_prompt_mode="rich",
            enable_deterministic_temporal=False,
            enable_deterministic_lists=False,
            date_route="slot_iso",
            duration_route="slot_surface_norm",
            list_cap_policy="schema_bounded",
        )
        extractor = FlashExtractor(device=args.device, config=config, backbone=backbone, local_files_only=True)
        model_load_seconds = time.perf_counter() - load_started
        snapshot = backbone.memory_snapshot()
        resident_memory_after_load = {
            key: value for key, value in asdict(snapshot).items()
        }
        profile = getattr(backbone, "profile", None)
        if profile is not None:
            model_profile = asdict(profile)

    predictions: dict[tuple[str, str], dict[str, Any]] = {}
    request_metrics: list[dict[str, Any]] = []
    for record_id, record_rows in sorted(grouped.items()):
        record = canonical_record(record_rows, cohort=cohort)
        # Gold/evidence remain only in source_rows; only source text and schema
        # cross the extraction boundary. This adapter mirrors Phase 25's Flash call.
        request_started = time.perf_counter()
        result = extractor.extract(
            record,
            arm="s2-boundary",
            boolean_prompt_mode="rich",
            enable_deterministic_temporal=False,
            enable_deterministic_lists=False,
            date_route="slot_iso",
            duration_route="slot_surface_norm",
            list_cap_policy="schema_bounded",
        )
        output_fields = result.get("fields", {})
        if not isinstance(output_fields, dict):
            output_fields = {}
        request_metrics.append({
            "request_id": record_id,
            "document_id": str(record_rows[0]["document_id"]),
            "latency_ms": float(result.get("latency_ms", (time.perf_counter() - request_started) * 1000.0)),
            "time_to_first_field_ms": result.get("time_to_first_field_ms"),
            "prefill_tokens": int(result.get("prefill_tokens", 0)),
            "generated_tokens": int(result.get("generated_tokens", 0)),
            "decode_steps": int(result.get("decode_steps", 0)),
            "prefill_ms": float(result.get("prefill_ms", 0.0)),
            "decode_ms": float(result.get("decode_ms", 0.0)),
            "peak_gpu_allocated_mib": float(result.get("allocated_mib", 0.0)),
            "peak_gpu_reserved_mib": float(result.get("reserved_mib", 0.0)),
        })
        requested = {str(row["field_name"]) for row in record_rows}
        if set(output_fields) - requested:
            raise ValueError(f"Extractor returned unrequested field(s) for record {record_id}")
        for row in record_rows:
            name = str(row["field_name"])
            prediction = output_fields.get(name)
            if isinstance(prediction, dict):
                predictions[(record_id, name)] = prediction

    metrics = score_metrics(rows, predictions)
    prediction_rows = []
    for (record_id, field_name), prediction in sorted(predictions.items()):
        source = next(row for row in rows if str(row["record_id"]) == record_id and str(row["field_name"]) == field_name)
        prediction_rows.append({
            "record_id": record_id,
            "document_id": str(source["document_id"]),
            "field_name": field_name,
            "prediction": prediction,
        })
    runtime = _runtime_metrics(
        request_metrics,
        model_load_seconds=model_load_seconds,
        resident_memory_after_load=resident_memory_after_load,
    )
    runtime["model_profile"] = model_profile
    return {
        "metrics": metrics,
        "runtime": runtime,
        "request_metrics": request_metrics,
        "prediction_rows": prediction_rows,
        "cohort": cohort,
        "screening_only": screening,
        "rows_path": rows_path,
        "materialization_path": materialization_path,
    }, rows


def _model_slug(args: argparse.Namespace) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model_id.replace("/", "--"))
    identity = {
        "adapter": args.adapter,
        "adapter_sha256": _adapter_sha256(args.adapter_path),
        "checkpoint_type": args.checkpoint_type,
        "dtype": args.dtype,
        "model_id": args.model_id,
        "revision": args.revision,
        "trust_remote_code": args.trust_remote_code,
        "cohort": "fresh_natural_dev_screen" if getattr(args, "screen_panel", False) else "fresh_natural_dev",
    }
    suffix = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return f"{base}-{args.checkpoint_type}-{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", choices=("qwen", "liquid", "hf"), required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--checkpoint-type", choices=("base", "instruction_tuned", "trained"), required=True)
    parser.add_argument("--license-id")
    parser.add_argument("--adapter-path", type=Path)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--screen-panel",
        action="store_true",
        help="Score the frozen 120-field family-closed dev screening panel.",
    )
    args = parser.parse_args()
    args.adapter_path = args.adapter_path.resolve() if args.adapter_path else None
    result, rows = run_score(args=args)
    slug = _model_slug(args)
    cohort = result["cohort"]
    prediction_path = args.predictions or PREDICTION_ROOT / slug / f"{cohort}.jsonl"
    manifest_path = args.manifest or ROOT / "artifacts" / f"phase26_dev_score_{slug}.json"
    if prediction_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite an existing Phase 26 dev score artifact")
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in result["prediction_rows"])
    prediction_path.write_text(prediction_text, encoding="utf-8")
    manifest = {
        "schema_version": "phase26-dev-score-v1",
        "cohort": cohort,
        "development_only": True,
        "screening_only": result["screening_only"],
        "confirmation_or_reserve_payload_read": False,
        "canonical_test_accessed": False,
        "phase25_protected_research_accessed": False,
        "model": {
            "adapter": args.adapter,
            "model_id": args.model_id,
            "revision": args.revision,
            "checkpoint_type": args.checkpoint_type,
            "adapter_path": str(args.adapter_path) if args.adapter_path else None,
            "adapter_sha256": _adapter_sha256(args.adapter_path),
            "device": args.device,
            "dtype": args.dtype,
            "trust_remote_code": args.trust_remote_code,
        },
        "materialization_manifest_sha256": sha256_file(result["materialization_path"]),
        "materialized_dev_rows_sha256": sha256_file(result["rows_path"]),
        "implementation_hashes": {
            "phase26_score_dev_sha256": sha256_file(Path(__file__).resolve()),
            "phase25_flash_scorer_reference_sha256": sha256_file(PHASE25_SCORER_PATH),
            "runtime_flash_sha256": sha256_file(RUNTIME_FLASH_PATH),
        },
        "prompt_contract": prompt_contract(),
        "runtime_versions": _distribution_versions(),
        "metrics": result["metrics"],
        "runtime": result["runtime"],
        "request_metrics": result["request_metrics"],
        "prediction_output": {
            "path": str(prediction_path.relative_to(ROOT)) if prediction_path.is_relative_to(ROOT) else str(prediction_path),
            "sha256": sha256_file(prediction_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "manifest_sha256": sha256_file(manifest_path), "metrics": result["metrics"]}, sort_keys=True))


if __name__ == "__main__":
    main()
