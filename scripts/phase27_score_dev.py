"""Score the frozen Phase27 synthetic development cohort in isolated processes.

The parent verifies the metadata lock and exact materialized-row SHA before
spawning one worker per candidate. Each worker repeats that verification before
it decodes answer-bearing rows, then reuses Phase26 canonicalization, metrics,
and Flash constrained independent-slot inference helpers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import phase26_score_dev as phase26  # noqa: E402
from phase27_eval_contract import contract_dict, validate_contract  # noqa: E402
from phase27_metadata_lock import (  # noqa: E402
    LOCK_DOMAIN,
    _runtime_contract_hashes,
    canonical_sha,
    sha256_directory,
    sha256_file,
    sha256_python_tree,
)

from clairlet.runtime.flash import FlashConfig, FlashExtractor  # noqa: E402

LOCK_PATH = ROOT / "artifacts/phase27_synthetic_dev_lock.json"
BASELINE_LOCK_PATH = ROOT / "artifacts/phase27_synthetic_dev_lock_baseline.json"
DEFAULT_ROWS_PATH = ROOT / "data/phase27/synthetic_dev.jsonl"
BASELINE_OUTPUT_ROOT = ROOT / "data/phase27/scoring_baseline"
POSTTRAINING_OUTPUT_ROOT = ROOT / "data/phase27/scoring_posttraining"
DEFAULT_OUTPUT_ROOT = ROOT / "data/phase27/scoring"
PROGRESS_SCHEMA = "phase27-synthetic-dev-progress-v1"
BASELINE_CANDIDATES = {
    "qwen35_4b_instruct_unadapted",
    "phase26_minicpm5_2b_seed2502_72k",
    "phase26_qwen35_08b_seed2502_72k",
}
TRAINED_CANDIDATE_PREFIX = "qwen35_4b_seed2701_"


def _lock_digest(lock: dict[str, Any]) -> str:
    core = {key: value for key, value in lock.items() if key != "lock_sha256"}
    payload = json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(LOCK_DOMAIN + payload.encode("utf-8")).hexdigest()


def verify_materialization_binding(
    *, lock: dict[str, Any], rows_path: Path, root: Path = ROOT
) -> dict[str, Any]:
    binding = lock.get("rows_binding")
    if not isinstance(binding, dict) or not isinstance(binding.get("phase27_rows_sha256"), str):
        raise ValueError("Phase27 lock does not bind an exact rows SHA-256")
    declared_rows_path = str(binding.get("phase27_rows_path") or "")
    resolved_rows_path = rows_path.resolve()
    expected_rows_path = (root / declared_rows_path).resolve()
    if resolved_rows_path != expected_rows_path:
        raise ValueError("Scorer rows path differs from the frozen Phase27 lock")
    manifest_rel = binding.get("materialization_manifest_path")
    if not isinstance(manifest_rel, str):
        raise ValueError("Phase27 lock lacks its materialization manifest path")
    manifest_path = (root / manifest_rel).resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError("Phase27 materialization manifest is missing")
    if sha256_file(manifest_path) != binding.get("materialization_manifest_sha256"):
        raise ValueError("Phase27 materialization manifest differs from the lock")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runtime = lock.get("runtime_contract_hashes", {})
    manifest_membership = manifest.get("membership")
    membership_matches = isinstance(manifest_membership, dict) and all(
        lock.get("membership", {}).get(key) == value
        for key, value in manifest_membership.items()
    )
    if (
        manifest.get("rows_sha256") != binding.get("phase27_rows_sha256")
        or manifest.get("membership_lock_sha256") != binding.get("membership_lock_sha256")
        or manifest.get("materializer_sha256") != binding.get("materializer_sha256")
        or binding.get("materializer_sha256") != runtime.get("phase27_materializer_sha256")
        or manifest.get("rows_path") != binding.get("phase27_rows_path")
        or not membership_matches
        or manifest.get("source_manifest_sha256") != lock.get("source", {}).get("phase19_manifest_sha256")
        or manifest.get("source_inventory_sha256_declared") != lock.get("source", {}).get("phase19_declared_source_sha256")
    ):
        raise ValueError("Phase27 materialization manifest does not bind the exact locked rows and membership")
    actual_rows_sha = sha256_file(resolved_rows_path) if resolved_rows_path.is_file() else None
    if actual_rows_sha is None:
        raise FileNotFoundError("Frozen Phase27 synthetic rows are missing")
    if actual_rows_sha != binding["phase27_rows_sha256"]:
        raise ValueError("Phase27 rows hash differs from the frozen lock")
    return {"rows_sha256": actual_rows_sha, "rows_path": resolved_rows_path, "manifest": manifest}


def verify_runtime_files(runtime: dict[str, Any], root: Path = ROOT) -> None:
    locker_path = root / "scripts/phase27_metadata_lock.py"
    materializer_path = root / "scripts/phase27_materialize_dev.py"
    flash_path = root / "src/clairlet/runtime/flash.py"
    freezer_path = root / "scripts/phase26_freeze_natural_eval.py"
    contract_path = root / "scripts/phase27_eval_contract.py"
    if (
        sha256_file(locker_path) != runtime.get("phase27_metadata_lock_script_sha256")
        or sha256_file(materializer_path) != runtime.get("phase27_materializer_sha256")
        or sha256_file(flash_path) != runtime.get("runtime_flash_sha256")
        or sha256_file(freezer_path) != runtime.get("phase26_freezer_sha256")
        or sha256_file(contract_path) != runtime.get("phase27_contract_script_sha256")
        or sha256_python_tree(root / "src/clairlet") != runtime.get("clairlet_source_tree_sha256")
    ):
        raise ValueError("Phase27 locker, materializer, or Flash runtime differs from its frozen hashes")


def select_candidates(lock: dict[str, Any], requested: list[str] | None) -> list[str]:
    available = set(lock.get("models", {}))
    if requested is None:
        selected = available
    else:
        selected = set(requested)
    if not selected:
        raise ValueError("No Phase27 candidates were selected")
    if not selected <= available:
        raise ValueError("Requested Phase27 candidate is not present in the frozen lock")
    return sorted(selected)


def verify_score_binding(
    *, lock: dict[str, Any], rows_path: Path, candidate_key: str, root: Path = ROOT
) -> dict[str, Any]:
    """Verify the frozen lock and rows hash before any row JSON is decoded."""
    validate_contract()
    if lock.get("schema_version") != "phase27-synthetic-metadata-lock-v1":
        raise ValueError("unsupported Phase27 lock schema")
    if lock.get("lock_sha256") != _lock_digest(lock):
        raise ValueError("Phase27 metadata lock digest mismatch")
    if lock.get("contract_sha256") != canonical_sha(contract_dict()):
        raise ValueError("Phase27 evaluation contract differs from its frozen lock")
    if lock.get("cohort") != "phase27_synthetic_dev_exploratory":
        raise ValueError("Phase27 scorer accepts only the frozen synthetic development cohort")
    if lock.get("scoring_ready") is not True:
        raise ValueError("Phase27 lock has no exact materialized rows hash; scoring is not ready")
    if candidate_key not in lock.get("models", {}):
        raise ValueError("Candidate is not part of the frozen Phase27 slate")
    keys = set(lock["models"])
    if not BASELINE_CANDIDATES <= keys:
        raise ValueError("Frozen Phase27 baseline candidate slate is incomplete")
    allowed_trained_keys = {
        f"{TRAINED_CANDIDATE_PREFIX}{milestone // 1000}k"
        for milestone in (24000, 48000, 72000, 96000)
    }
    extras = keys - BASELINE_CANDIDATES
    extension = lock.get("post_training_checkpoint_extension") or {}
    if not extras <= allowed_trained_keys or set(extension.get("added_candidates", [])) != extras:
        raise ValueError("Phase27 lock contains an unapproved or unbound trained candidate")
    if extras:
        baseline_path = root / str(extension.get("baseline_lock_preserved_at") or "")
        if not baseline_path.is_file():
            raise FileNotFoundError("Post-training lock lacks its preserved baseline lock")
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        if (
            baseline.get("lock_sha256") != extension.get("baseline_lock_sha256")
            or baseline.get("lock_sha256") != _lock_digest(baseline)
            or sorted(baseline.get("models", {})) != extension.get("baseline_candidate_keys")
            or any(lock["models"].get(key) != model for key, model in baseline.get("models", {}).items())
        ):
            raise ValueError("Preserved Phase27 baseline lock differs from the post-training extension")
    declared_candidates = {
        item["key"]: item for item in contract_dict()["candidates"]
    }
    for key, expected in declared_candidates.items():
        actual = lock["models"].get(key, {})
        for field in ("model_id", "revision", "adapter_path", "checkpoint_type", "loader"):
            if actual.get(field) != expected[field]:
                raise ValueError(f"Candidate {key} differs from its frozen contract field {field}")
    for key in extras:
        model = lock["models"][key]
        milestone = int(model.get("milestone_tokens", -1))
        if (
            key != f"{TRAINED_CANDIDATE_PREFIX}{milestone // 1000}k"
            or model.get("model_id") != "Qwen/Qwen3.5-4B"
            or model.get("revision") != contract_dict()["candidates"][0]["revision"]
            or model.get("checkpoint_type") != "trained"
            or model.get("loader") != "qwen"
            or model.get("training_seed") != 2701
            or model.get("checkpoint_seed") != 2701
            or not isinstance(model.get("training_telemetry"), dict)
        ):
            raise ValueError("Post-training candidate metadata differs from the frozen Phase27 milestone contract")
    runtime = lock.get("runtime_contract_hashes", {})
    if runtime != _runtime_contract_hashes():
        raise ValueError("Prompt, renderer, decode, or scorer implementation differs from the frozen lock")
    verify_runtime_files(runtime, root)
    model = lock["models"][candidate_key]
    if candidate_key == "qwen35_4b_instruct_unadapted":
        revision_doc = root / "docs/research/PHASE26_QWEN_CHECKPOINT_VERIFICATION.md"
        if sha256_file(revision_doc) != model.get("revision_source_sha256"):
            raise ValueError("Qwen3.5-4B revision verification source changed")
    if model.get("adapter_path"):
        adapter_path = root / model["adapter_path"]
        weight_path = root / model["adapter_weight_file"]
        metadata_path = root / model["checkpoint_metadata_path"]
        if sha256_directory(adapter_path) != model.get("adapter_tree_sha256"):
            raise ValueError("Phase26 adapter directory differs from the frozen lock")
        if sha256_file(weight_path) != model.get("adapter_weight_sha256"):
            raise ValueError("Phase26 adapter weights differ from the frozen lock")
        if sha256_file(metadata_path) != model.get("checkpoint_metadata_sha256"):
            raise ValueError("Phase26 checkpoint metadata differs from the frozen lock")
    if candidate_key in extras:
        manifest_path = root / model["hash_manifest_path"]
        metadata_path = root / model["checkpoint_metadata_path"]
        checkpoint_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if sha256_file(manifest_path) != model.get("hash_manifest_file_sha256"):
            raise ValueError("Qwen4B checkpoint hash manifest changed")
        if sha256_file(metadata_path) != model.get("checkpoint_metadata_sha256"):
            raise ValueError("Qwen4B checkpoint metadata changed")
        if checkpoint_manifest.get("checkpoint_sha256") != model.get("checkpoint_artifact_sha256"):
            raise ValueError("Qwen4B checkpoint artifact digest changed")
        adapter_path = root / model["adapter_path"]
        if sha256_directory(adapter_path) != model.get("adapter_tree_sha256"):
            raise ValueError("Qwen4B trained adapter differs from its frozen directory hash")
        for relative, expected_hash in checkpoint_manifest.get("files", {}).items():
            if sha256_file((root / model["checkpoint_path"] / relative).resolve()) != expected_hash:
                raise ValueError("Qwen4B checkpoint file differs from its frozen hash manifest")
    return verify_materialization_binding(lock=lock, rows_path=rows_path, root=root)


def phase27_metrics(
    source_rows: list[dict[str, Any]],
    predictions: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    """Use Phase26's exact all-requested metric without its release framing."""
    metrics = phase26.score_metrics(source_rows, predictions)
    metrics.pop("release_target", None)
    metrics["evaluation_scope"] = "exploratory synthetic-only development"
    metrics["natural_performance_claimed"] = False
    return metrics


def candidate_output_paths(candidate_key: str, output_root: Path) -> tuple[Path, Path]:
    return (
        output_root / "predictions" / f"{candidate_key}.jsonl",
        output_root / "manifests" / f"{candidate_key}.json",
    )


def _progress_header(
    *, lock: dict[str, Any], candidate_key: str, rows_sha256: str, record_ids: list[str],
) -> dict[str, Any]:
    ids_sha256 = hashlib.sha256(
        json.dumps(sorted(record_ids), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": PROGRESS_SCHEMA,
        "candidate": candidate_key,
        "phase27_lock_sha256": lock["lock_sha256"],
        "phase27_rows_sha256": rows_sha256,
        "runtime_contract_hashes": lock["runtime_contract_hashes"],
        "record_ids_sha256": ids_sha256,
        "record_count": len(record_ids),
    }


def _load_progress(
    path: Path,
    *,
    expected_header: dict[str, Any],
    fields_by_record: dict[str, set[str]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]], set[str]]:
    """Restore complete request results and discard only a torn final JSONL line."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((json.dumps(expected_header, sort_keys=True) + "\n").encode("utf-8"))
        return {}, [], set()
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    if not lines or not lines[0].endswith(b"\n"):
        raise ValueError("Phase27 progress checkpoint has no complete header")
    try:
        actual_header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise ValueError("Phase27 progress checkpoint header is invalid") from exc
    if actual_header != expected_header:
        raise ValueError("Phase27 progress checkpoint belongs to a different lock, model, or cohort")

    predictions: dict[tuple[str, str], dict[str, Any]] = {}
    request_metrics: list[dict[str, Any]] = []
    completed: set[str] = set()
    valid_end = len(lines[0])
    for line in lines[1:]:
        if not line.endswith(b"\n"):
            break
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError("Phase27 progress checkpoint contains a corrupt complete line") from exc
        record_id = str(event.get("request_id", ""))
        values = event.get("predictions")
        metric = event.get("request_metrics")
        if (
            record_id not in fields_by_record
            or record_id in completed
            or not isinstance(values, dict)
            or not set(values) <= fields_by_record[record_id]
            or not isinstance(metric, dict)
            or metric.get("request_id") != record_id
            or any(not isinstance(value, dict) for value in values.values())
        ):
            raise ValueError("Phase27 progress checkpoint request data is invalid")
        for field_name, prediction in values.items():
            predictions[(record_id, field_name)] = prediction
        request_metrics.append(metric)
        completed.add(record_id)
        valid_end += len(line)
    if valid_end != len(raw):
        with path.open("r+b") as stream:
            stream.truncate(valid_end)
            stream.flush()
            os.fsync(stream.fileno())
    return predictions, request_metrics, completed


def _append_progress(path: Path, events: list[dict[str, Any]]) -> None:
    if not events:
        return
    with path.open("ab") as stream:
        for event in events:
            stream.write((json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))
        stream.flush()
        os.fsync(stream.fileno())


def validate_existing_candidate_outputs(
    *, lock: dict[str, Any], candidate_key: str, output_root: Path, root: Path = ROOT
) -> dict[str, Any] | None:
    """Return a valid existing candidate result, or refuse partial/stale output."""
    if candidate_key not in lock.get("models", {}):
        raise ValueError("Candidate is not part of the frozen Phase27 lock")
    prediction_path, manifest_path = candidate_output_paths(candidate_key, output_root)
    progress_path = output_root / "progress" / f"{candidate_key}.jsonl"
    pred_exists = prediction_path.is_file()
    manifest_exists = manifest_path.is_file()
    if not pred_exists and not manifest_exists:
        if prediction_path.exists() or manifest_path.exists():
            raise ValueError("Phase27 candidate output path is not a regular file")
        return None
    if pred_exists != manifest_exists:
        if progress_path.is_file():
            prediction_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
            return None
        raise ValueError("Phase27 candidate has partial output; prediction and manifest must both exist")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Existing Phase27 score manifest is unreadable") from exc
    pred_rel = prediction_path.resolve().relative_to(root.resolve()).as_posix()
    runtime_hashes = lock.get("runtime_contract_hashes")
    rows_hash = lock.get("rows_binding", {}).get("phase27_rows_sha256")
    expected_model = lock.get("models", {}).get(candidate_key)
    prediction_binding = manifest.get("prediction_output", {})
    valid = not (
        manifest.get("schema_version") != "phase27-synthetic-dev-score-v1"
        or manifest.get("candidate") != candidate_key
        or manifest.get("model") != expected_model
        or manifest.get("phase27_lock_sha256") != lock.get("lock_sha256")
        or manifest.get("phase27_rows_sha256") != rows_hash
        or manifest.get("prompt_decode_scorer_hashes") != runtime_hashes
        or not isinstance(manifest.get("metrics"), dict)
        or manifest.get("scope") != "exploratory synthetic-only pilot; natural results absent"
        or manifest.get("all_history_disjointness_claim") is not False
        or manifest.get("phase25_screen_natural_identity_available") is not False
        or prediction_binding.get("path") != pred_rel
        or prediction_binding.get("sha256") != sha256_file(prediction_path)
    )
    if not valid:
        if progress_path.is_file():
            prediction_path.unlink(missing_ok=True)
            manifest_path.unlink(missing_ok=True)
            return None
        raise ValueError("Existing Phase27 candidate outputs do not match the frozen lock and runtime")
    return {"manifest_path": manifest_path, "manifest": manifest}


def _candidate_args(candidate_key: str, model: dict[str, Any], device: str, dtype: str) -> SimpleNamespace:
    loader = {
        "qwen35_4b_instruct_unadapted": "qwen",
        "phase26_minicpm5_2b_seed2502_72k": "hf",
        "phase26_qwen35_08b_seed2502_72k": "qwen",
    }.get(candidate_key, "qwen")
    return SimpleNamespace(
        adapter=loader,
        model_id=model["model_id"],
        revision=model["revision"],
        device=device,
        dtype=dtype,
        trust_remote_code=False,
        adapter_path=(ROOT / model["adapter_path"]) if model.get("adapter_path") else None,
        checkpoint_type=model["checkpoint_type"],
        license_id=None,
    )


def _load_extractor(args: SimpleNamespace) -> tuple[Any, FlashExtractor, float, dict[str, Any] | None]:
    from phase26_score_dev import _load_backbone

    started = time.perf_counter()
    backbone = _load_backbone(args)
    config = FlashConfig(
        model_id=args.model_id,
        revision=args.revision,
        adapter_path=str(args.adapter_path) if args.adapter_path else None,
        checkpoint_type=args.checkpoint_type,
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
    load_seconds = time.perf_counter() - started
    snapshot = backbone.memory_snapshot()
    resident = asdict(snapshot)
    return backbone, extractor, load_seconds, resident


def score_candidate(
    *, lock: dict[str, Any], rows_path: Path, candidate_key: str, device: str, dtype: str,
    output_root: Path = DEFAULT_OUTPUT_ROOT, checkpoint_every: int = 25,
) -> dict[str, Any]:
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    binding = verify_score_binding(lock=lock, rows_path=rows_path, candidate_key=candidate_key)
    existing = validate_existing_candidate_outputs(
        lock=lock, candidate_key=candidate_key, output_root=output_root
    )
    if existing is not None:
        return {
            "candidate": candidate_key,
            "manifest_path": existing["manifest_path"],
            "metrics": existing["manifest"].get("metrics"),
            "skipped": True,
        }
    # This is the first point at which answer-bearing Phase27 rows are decoded.
    source_rows = phase26._read_rows(binding["rows_path"])
    member = lock["membership"]
    if len(source_rows) != int(member["field_rows"]):
        raise ValueError("Phase27 materialized row count differs from the frozen metadata membership")
    if phase26.sha256_file(binding["rows_path"]) != lock["rows_binding"]["phase27_rows_sha256"]:
        raise ValueError("Phase27 rows changed between lock verification and decoding")
    from phase26_freeze_natural_eval import _row_membership_digest

    if _row_membership_digest(source_rows) != member["row_membership_sha256"]:
        raise ValueError("Phase27 materialized family/row identities differ from the frozen lock")
    if len({str(row["family_key"]) for row in source_rows}) != int(member["families"]):
        raise ValueError("Phase27 materialized family count differs from the frozen lock")

    model = lock["models"][candidate_key]
    if model.get("adapter_path"):
        adapter_path = ROOT / model["adapter_path"]
        if sha256_directory(adapter_path) != model.get("adapter_tree_sha256"):
            raise ValueError("Phase26 adapter directory differs from the locked hash")
    args = _candidate_args(candidate_key, model, device, dtype)
    _, extractor, load_seconds, resident = _load_extractor(args)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in source_rows:
        grouped.setdefault(str(row["record_id"]), []).append(row)
    record_ids = sorted(grouped)
    fields_by_record = {
        record_id: {str(row["field_name"]) for row in rows}
        for record_id, rows in grouped.items()
    }
    progress_path = output_root / "progress" / f"{candidate_key}.jsonl"
    header = _progress_header(
        lock=lock,
        candidate_key=candidate_key,
        rows_sha256=binding["rows_sha256"],
        record_ids=record_ids,
    )
    predictions, request_metrics, completed = _load_progress(
        progress_path,
        expected_header=header,
        fields_by_record=fields_by_record,
    )
    pending_events: list[dict[str, Any]] = []
    print(
        f"PHASE27_SCORE_PROGRESS candidate={candidate_key} resumed={len(completed)}/{len(record_ids)}",
        flush=True,
    )
    for record_id, record_rows in sorted(grouped.items()):
        if record_id in completed:
            continue
        record = phase26.canonical_record(record_rows, cohort="phase27_synthetic_dev_exploratory")
        started = time.perf_counter()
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
        output = result.get("fields", {})
        if not isinstance(output, dict):
            output = {}
        requested = {str(row["field_name"]) for row in record_rows}
        if set(output) - requested:
            raise ValueError("Flash returned a field outside the frozen requested schema")
        metric = {
            "request_id": record_id,
            "document_id": str(record_rows[0]["document_id"]),
            "latency_ms": float(result.get("latency_ms", (time.perf_counter() - started) * 1000)),
            "time_to_first_field_ms": result.get("time_to_first_field_ms"),
            "prefill_tokens": int(result.get("prefill_tokens", 0)),
            "generated_tokens": int(result.get("generated_tokens", 0)),
            "decode_steps": int(result.get("decode_steps", 0)),
            "prefill_ms": float(result.get("prefill_ms", 0.0)),
            "decode_ms": float(result.get("decode_ms", 0.0)),
            "peak_gpu_allocated_mib": float(result.get("allocated_mib", 0.0)),
            "peak_gpu_reserved_mib": float(result.get("reserved_mib", 0.0)),
        }
        request_metrics.append(metric)
        event_predictions = {}
        for row in record_rows:
            name = str(row["field_name"])
            if isinstance(output.get(name), dict):
                predictions[(record_id, name)] = output[name]
                event_predictions[name] = output[name]
        pending_events.append({
            "request_id": record_id,
            "predictions": event_predictions,
            "request_metrics": metric,
        })
        if len(pending_events) >= checkpoint_every:
            _append_progress(progress_path, pending_events)
            completed.update(str(event["request_id"]) for event in pending_events)
            pending_events.clear()
            if len(completed) % 100 == 0:
                print(
                    f"PHASE27_SCORE_PROGRESS candidate={candidate_key} completed={len(completed)}/{len(record_ids)}",
                    flush=True,
                )

    _append_progress(progress_path, pending_events)
    completed.update(str(event["request_id"]) for event in pending_events)

    metrics = phase27_metrics(source_rows, predictions)
    source_by_key = {
        (str(row["record_id"]), str(row["field_name"])): row for row in source_rows
    }
    prediction_rows = []
    for (record_id, field_name), prediction in sorted(predictions.items()):
        source = source_by_key[(record_id, field_name)]
        prediction_rows.append(
            {
                "record_id": record_id,
                "document_id": str(source["document_id"]),
                "field_name": field_name,
                "prediction": prediction,
            }
        )

    pred_path, manifest_path = candidate_output_paths(candidate_key, output_root)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if pred_path.exists() or manifest_path.exists():
        raise FileExistsError("Refusing to overwrite an existing Phase27 prediction or score manifest")
    pred_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in prediction_rows),
        encoding="utf-8",
    )
    runtime = phase26._runtime_metrics(
        request_metrics,
        model_load_seconds=load_seconds,
        resident_memory_after_load=resident,
    )
    manifest = {
        "schema_version": "phase27-synthetic-dev-score-v1",
        "scope": "exploratory synthetic-only pilot; natural results absent",
        "candidate": candidate_key,
        "model": model,
        "phase27_lock_sha256": lock["lock_sha256"],
        "phase27_rows_sha256": binding["rows_sha256"],
        "membership": {
            key: member[key]
            for key in (
                "families", "documents", "field_rows", "family_membership_sha256",
                "row_membership_sha256", "field_type_counts", "language_counts", "source_counts",
            )
        },
        "all_history_disjointness_claim": False,
        "phase25_screen_natural_identity_available": False,
        "phase26_protected_payload_read": False,
        "canonical_test_accessed": False,
        "prompt_decode_scorer_hashes": lock["runtime_contract_hashes"],
        "runtime_versions": phase26._distribution_versions(),
        "metrics": metrics,
        "runtime": runtime,
        "request_metrics": request_metrics,
        "prediction_output": {
            "path": pred_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(pred_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    progress_path.unlink(missing_ok=True)
    return {"candidate": candidate_key, "manifest_path": manifest_path, "metrics": metrics, "skipped": False}


def run_isolated(
    *, lock_path: Path, rows_path: Path, output_root: Path | None, device: str, dtype: str,
    candidate_keys: list[str] | None = None, checkpoint_every: int = 25,
) -> None:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    selected = select_candidates(lock, candidate_keys)
    for candidate_key in selected:
        verify_score_binding(lock=lock, rows_path=rows_path, candidate_key=candidate_key)
    resolved_output_root = output_root
    if resolved_output_root is None:
        resolved_output_root = DEFAULT_OUTPUT_ROOT
    for candidate_key in selected:
        validate_existing_candidate_outputs(
            lock=lock,
            candidate_key=candidate_key,
            output_root=resolved_output_root,
        )
    for candidate_key in selected:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--candidate",
            candidate_key,
            "--lock",
            str(lock_path.resolve()),
            "--rows",
            str(rows_path.resolve()),
            "--output-root",
            str(resolved_output_root.resolve()),
            "--device",
            device,
            "--dtype",
            dtype,
            "--checkpoint-every",
            str(checkpoint_every),
        ]
        subprocess.run(command, cwd=ROOT, check=True, env=os.environ.copy())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", type=Path, default=BASELINE_LOCK_PATH)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS_PATH)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--candidates", nargs="+", help="Exact candidate keys from the frozen lock")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--candidate")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if args.worker:
        if not args.candidate:
            parser.error("--candidate is required for a worker process")
        result = score_candidate(
            lock=lock,
            rows_path=args.rows,
            candidate_key=args.candidate,
            device=args.device,
            dtype=args.dtype,
            output_root=args.output_root,
            checkpoint_every=args.checkpoint_every,
        )
        print(json.dumps({
            "candidate": result["candidate"],
            "manifest": result["manifest_path"].relative_to(ROOT).as_posix(),
            "skipped_existing_valid_output": result["skipped"],
        }))
    else:
        run_isolated(
            lock_path=args.lock,
            rows_path=args.rows,
            output_root=args.output_root,
            device=args.device,
            dtype=args.dtype,
            candidate_keys=args.candidates,
            checkpoint_every=args.checkpoint_every,
        )


if __name__ == "__main__":
    main()
