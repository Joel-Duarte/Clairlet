#!/usr/bin/env python3
"""Verify every Phase 27 row against the pinned Qwen3.5-4B tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
TOKENIZER_SCHEMA = "phase27-qwen4b-tokenizer-validation-v1"
DEFAULT_ROWS = Path("data/phase27/train/phase19_full_eligible.jsonl")
DEFAULT_REPORT = Path("data/phase27/train/phase19_full_eligible.tokenizer_validation.json")
DEFAULT_MAX_SEQ_LEN = 4_608
BATCH_SIZE = 64


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_export_manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def verify_rows(
    *, rows_path: Path,
    tokenizer_path: Path,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False).ids
    completion_mismatches = 0
    boundary_mismatches = 0
    sequence_violations = 0
    rows_checked = 0
    max_observed_sequence = 0
    batch: list[dict[str, Any]] = []

    def check_batch(items: list[dict[str, Any]]) -> None:
        nonlocal completion_mismatches, boundary_mismatches
        nonlocal sequence_violations, rows_checked, max_observed_sequence
        prompts = [str(row["prompt"]) for row in items]
        completions = [str(row["completion"]) for row in items]
        joined = [prompt + completion for prompt, completion in zip(prompts, completions, strict=True)]
        encodings = tokenizer.encode_batch(
            prompts + completions + joined,
            add_special_tokens=False,
        )
        count = len(items)
        for index, row in enumerate(items):
            prompt_ids = encodings[index].ids
            completion_ids = encodings[count + index].ids
            joined_ids = encodings[2 * count + index].ids
            observed_length = len(joined_ids)
            rows_checked += 1
            max_observed_sequence = max(max_observed_sequence, observed_length)
            completion_mismatches += len(completion_ids) != row["supervised_tokens"]
            boundary_mismatches += joined_ids != prompt_ids + completion_ids
            sequence_violations += observed_length > max_seq_len

    with rows_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {rows_path}:{line_number}")
            if (
                not isinstance(row.get("prompt"), str)
                or not isinstance(row.get("completion"), str)
                or not row["prompt"].strip()
                or not row["completion"].strip()
                or isinstance(row.get("supervised_tokens"), bool)
                or not isinstance(row.get("supervised_tokens"), int)
                or row["supervised_tokens"] < 1
            ):
                raise ValueError(f"Invalid trainer row at {rows_path}:{line_number}")
            batch.append(row)
            if len(batch) == batch_size:
                check_batch(batch)
                batch = []
    if batch:
        check_batch(batch)

    if not rows_checked:
        raise ValueError("Training input contains no rows")
    return {
        "schema_version": TOKENIZER_SCHEMA,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "tokenizer_json_sha256": sha256_file(tokenizer_path),
        "tokenizer_json_bytes": tokenizer_path.stat().st_size,
        "im_end_token_count": len(im_end_ids),
        "rows": rows_checked,
        "completion_count_mismatches": completion_mismatches,
        "prompt_completion_boundary_mismatches": boundary_mismatches,
        "sequence_limit": max_seq_len,
        "sequence_limit_violations": sequence_violations,
        "max_observed_sequence_tokens": max_observed_sequence,
        "batch_size": batch_size,
        "canonical_test_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    rows_path = args.rows.resolve(strict=True)
    export_manifest_path = rows_path.with_suffix(".manifest.json")
    export_manifest = read_export_manifest(export_manifest_path)
    rows_sha = sha256_file(rows_path)
    if export_manifest.get("output_sha256") != rows_sha:
        raise ValueError("Training rows differ from their export manifest")
    if export_manifest.get("model_id") != MODEL_ID or export_manifest.get("model_revision") != MODEL_REVISION:
        raise ValueError("Training export model pin differs from the Phase 27 Qwen4B contract")

    if args.tokenizer_json is None:
        from huggingface_hub import hf_hub_download

        tokenizer_path = Path(hf_hub_download(
            repo_id=MODEL_ID,
            filename="tokenizer.json",
            revision=MODEL_REVISION,
        ))
    else:
        tokenizer_path = args.tokenizer_json.resolve(strict=True)
    result = verify_rows(
        rows_path=rows_path,
        tokenizer_path=tokenizer_path,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
    )
    result.update({
        "rows_path": rows_path.relative_to(Path.cwd()).as_posix(),
        "rows_sha256": rows_sha,
        "export_manifest_sha256": sha256_file(export_manifest_path),
        "canonical_test_accessed": False,
    })
    if (
        result["completion_count_mismatches"]
        or result["prompt_completion_boundary_mismatches"]
        or result["sequence_limit_violations"]
        or result["im_end_token_count"] != 1
        or result["rows"] != int(export_manifest["rows"])
    ):
        raise ValueError("Pinned Qwen3.5-4B tokenizer validation failed")

    report_path = args.report.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{report_path.name}.", dir=report_path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            target.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, report_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
