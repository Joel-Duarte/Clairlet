#!/usr/bin/env python3
"""Export only manifest-verified Phase 25 training rows for Phase 27 cloud use."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 2502
TRAIN_DIR = Path("data/phase25/train")
PHASE25_TRAIN_MANIFEST = TRAIN_DIR / "manifest.json"
PHASE19_RESERVOIR_MANIFEST = Path("artifacts/phase19_reservoir_manifest.json")
PHASE19_EVAL_MANIFEST = Path("artifacts/phase19_eval_manifest.json")
PHASE25_EVAL_MANIFEST = Path("artifacts/phase25_eval_manifest.json")
DEFAULT_OUTPUT = Path("data/phase27/train/seed_2502_redistribution_eligible.jsonl")
OUTPUT_SCHEMA = "phase27-qwen4b-training-rows-v1"
EXPORT_SCHEMA = "phase27-training-export-manifest-v1"
OUTPUT_FIELDS = ("record_id", "field_name", "prompt", "completion", "supervised_tokens")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return result


def export_training_rows(
    *, repo_root: Path = REPO_ROOT, output: Path = DEFAULT_OUTPUT, seed: int = SEED
) -> dict[str, Any]:
    """Verify Phase 25 provenance and write its redistribution-qualified training rows.

    The source is read as permitted training data, but the exported file contains only
    the five fields needed by the Phase 27 trainer. Source identities and labels are
    represented in sidecar hashes and aggregate counts, never enumerated in the report.
    """
    if seed != SEED:
        raise ValueError(f"Phase 27 matched pilot training seed is frozen to {SEED}")
    repo_root = repo_root.resolve(strict=True)
    train_manifest_path = repo_root / PHASE25_TRAIN_MANIFEST
    reservoir_manifest_path = repo_root / PHASE19_RESERVOIR_MANIFEST
    eval_manifest_path = repo_root / PHASE19_EVAL_MANIFEST
    phase25_eval_manifest_path = repo_root / PHASE25_EVAL_MANIFEST
    train_manifest = _read_json(train_manifest_path)
    reservoir_manifest = _read_json(reservoir_manifest_path)
    eval_manifest = _read_json(eval_manifest_path)
    phase25_eval_manifest = _read_json(phase25_eval_manifest_path)

    if train_manifest.get("schema_version") != "phase25-matched-training-rows-v1":
        raise ValueError("Unexpected Phase 25 training manifest schema")
    if train_manifest.get("canonical_test_accessed") is not False:
        raise ValueError("Phase 25 training manifest does not attest sealed-test isolation")
    if train_manifest.get("category_e_used") is not False:
        raise ValueError("Phase 25 training sample includes the excluded Phase 19 reserve category")
    if reservoir_manifest.get("canonical_test_accessed") is not False:
        raise ValueError("Phase 19 reservoir manifest does not attest sealed-test isolation")
    if eval_manifest.get("canonical_test_accessed") is not False:
        raise ValueError("Phase 19 evaluation manifest does not attest sealed-test isolation")
    if phase25_eval_manifest.get("canonical_test_accessed") is not False:
        raise ValueError("Phase 25 evaluation manifest does not attest sealed-test isolation")

    registry_value = reservoir_manifest.get("registry_sqlite")
    if not isinstance(registry_value, str):
        raise ValueError("Phase 19 registry path is missing")
    registry_path = (repo_root / registry_value).resolve(strict=True)
    if not registry_path.is_relative_to(repo_root):
        raise ValueError("Phase 19 registry path escapes the repository")
    if sha256_file(registry_path) != train_manifest.get("phase19_registry_sha256"):
        raise ValueError("Phase 19 registry hash differs from the Phase 25 training lock")
    if sha256_file(reservoir_manifest_path) != train_manifest.get("phase19_reservoir_manifest_sha256"):
        raise ValueError("Phase 19 reservoir manifest differs from the Phase 25 training lock")
    if sha256_file(phase25_eval_manifest_path) != train_manifest.get("phase25_eval_manifest_sha256"):
        raise ValueError("Phase 25 evaluation manifest differs from the training lock")

    seed_spec = train_manifest.get("per_seed_samples", {}).get(str(seed))
    if not isinstance(seed_spec, dict) or seed_spec.get("file") != f"seed_{seed}.jsonl":
        raise ValueError(f"Phase 25 manifest does not contain the frozen seed {seed} sample")
    source_path = (repo_root / TRAIN_DIR / seed_spec["file"]).resolve(strict=True)
    if source_path.parent != (repo_root / TRAIN_DIR).resolve(strict=True):
        raise ValueError("Phase 25 source path escapes the frozen training directory")
    source_hash = sha256_file(source_path)
    if source_hash != seed_spec.get("sha256"):
        raise ValueError("Phase 25 training sample hash differs from its manifest")

    output_path = output if output.is_absolute() else repo_root / output
    output_path = output_path.resolve()
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite an existing Phase 27 export: {output_path}")

    counts: Counter[str] = Counter()
    license_counts: Counter[str] = Counter()
    identities: set[tuple[str, str]] = set()
    identity_order: list[tuple[str, str]] = []
    source_rows = source_tokens = selected_tokens = 0
    output_lines: list[str] = []
    with source_path.open(encoding="utf-8") as source:
        for line_num, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {source_path}:{line_num}")
            source_rows += 1
            row_tokens = row.get("supervised_tokens")
            if isinstance(row_tokens, bool) or not isinstance(row_tokens, int) or row_tokens < 1:
                raise ValueError(f"Invalid supervised token count at {source_path}:{line_num}")
            source_tokens += row_tokens

            if row.get("partition_role") != "train" or row.get("training_compatible") is not True:
                counts["not_training_qualified"] += 1
                continue
            if row.get("redistribution_allowed") is not True:
                counts["redistribution_not_explicitly_allowed"] += 1
                continue
            if row.get("commercial_allowed") is not True:
                counts["commercial_use_not_explicitly_allowed"] += 1
                continue
            if row.get("bpe_verified") is not True:
                counts["tokenization_not_explicitly_verified"] += 1
                continue
            if row.get("reservoir_category") == "E_mining_and_counterfactual":
                counts["excluded_phase19_reserve_category"] += 1
                continue
            if row.get("completion") != f"{row.get('completion_no_eos', '')}<|im_end|>":
                raise ValueError(f"Unexpected Phase 25 completion contract at {source_path}:{line_num}")
            identity = (row.get("record_id"), row.get("field_name"))
            if not all(isinstance(part, str) and part for part in identity):
                raise ValueError(f"Missing row identity at {source_path}:{line_num}")
            if identity in identities:
                raise ValueError("Duplicate Phase 27 training row identity after qualification")
            identities.add(identity)
            identity_order.append(identity)
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"Missing prompt at {source_path}:{line_num}")
            if not isinstance(row.get("completion"), str) or not row["completion"].strip():
                raise ValueError(f"Missing completion at {source_path}:{line_num}")
            minimal = {key: row[key] for key in OUTPUT_FIELDS}
            output_lines.append(json.dumps(minimal, ensure_ascii=False, sort_keys=True) + "\n")
            selected_tokens += row_tokens
            license_counts[str(row.get("source_license", "unknown"))] += 1
            counts["selected"] += 1

    if source_rows != seed_spec.get("rows") or source_tokens != seed_spec.get("supervised_tokens"):
        raise ValueError("Phase 25 source row/token counts differ from the frozen manifest")
    if not output_lines:
        raise ValueError("No qualified Phase 25 rows remain for Phase 27")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            target.writelines(output_lines)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    manifest = {
        "schema_version": EXPORT_SCHEMA,
        "trainer_schema_version": OUTPUT_SCHEMA,
        "source_seed": seed,
        "source_path": source_path.relative_to(repo_root).as_posix(),
        "source_sha256": source_hash,
        "phase25_train_manifest_sha256": sha256_file(train_manifest_path),
        "phase19_reservoir_manifest_sha256": sha256_file(reservoir_manifest_path),
        "phase19_registry_sha256": sha256_file(registry_path),
        "phase19_eval_manifest_sha256": sha256_file(eval_manifest_path),
        "phase25_eval_manifest_sha256": sha256_file(phase25_eval_manifest_path),
        "rows": len(output_lines),
        "source_rows": source_rows,
        "source_supervised_tokens": source_tokens,
        "selected_supervised_tokens": selected_tokens,
        "ordered_identity_sha256": sha256_json(identity_order),
        "identity_set_sha256": sha256_json(sorted(identities)),
        "output_sha256": sha256_file(output_path),
        "output_bytes": output_path.stat().st_size,
        "selection_counts": dict(sorted(counts.items())),
        "source_license_counts": dict(sorted(license_counts.items())),
        "canonical_test_accessed": False,
        "protected_confirmation_accessed": False,
        "protected_reserve_accessed": False,
    }
    manifest_path = output_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(SEED,), default=SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = export_training_rows(output=args.output, seed=args.seed)
    print(json.dumps({
        "output": str(args.output),
        "rows": result["rows"],
        "selected_supervised_tokens": result["selected_supervised_tokens"],
        "output_sha256": result["output_sha256"],
        "manifest": str(args.output.with_suffix(".manifest.json")),
        "canonical_test_accessed": False,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
