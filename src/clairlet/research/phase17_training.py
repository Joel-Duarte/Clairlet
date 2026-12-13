"""Manifest-driven Phase 17 Flash training primitives, collator, and GPU ledger.

Pure-Python schedule verification, assistant-only loss masking, FieldSpec
reconstruction, LR scheduling, and GPU ledger tracking are importable without
PyTorch so CPU/default tests execute cleanly.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clairlet.research.gpu_ledger import Phase7GpuLedger
from clairlet.research.phase17_schedules import (
    PHASE17_MILESTONE_TOKENS,
    PHASE17_MILESTONES,
    PHASE17_UPDATES_PER_MILESTONE,
    read_jsonl_dicts,
    row_key,
    sha256_file,
    slice_update_batches,
    token_sum,
)
from clairlet.schemas.canonical import FieldSpec, FieldType

PHASE17_LEDGER_PATH = Path("artifacts/phase17_gpu_ledger.json")
PHASE17_GPU_HOUR_BUDGET = 6.0
PHASE17_LORA_TARGETS = (
    r"model\.language_model\.layers\.\d+\..*\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)


class Phase17GpuLedger(Phase7GpuLedger):
    """GPU time and peak VRAM ledger defaulting to artifacts/phase17_gpu_ledger.json and 6.0h cap."""

    def __init__(
        self,
        job_name: str,
        *,
        ledger_path: Path = PHASE17_LEDGER_PATH,
        backend: str = "reference_sdpa_text_only",
        output_path: str | None = None,
        budget_gpu_hours: float = PHASE17_GPU_HOUR_BUDGET,
        notes: str | None = None,
    ) -> None:
        super().__init__(
            job_name,
            ledger_path=ledger_path,
            backend=backend,
            output_path=output_path,
            budget_gpu_hours=budget_gpu_hours,
            notes=notes,
        )


@dataclass(frozen=True)
class LoadedArmSchedule:
    """Verified frozen schedule for one `(seed, arm)` across all 4 token milestones."""

    seed: int
    arm: str
    milestone_files: dict[int, str]
    milestone_sha256: dict[int, str]
    milestone_end_updates: dict[int, int]
    updates: list[list[dict[str, Any]]]
    total_rows: int
    total_supervised_tokens: int
    total_prompt_tokens: int


def _field_spec_from_dict(name: str, data: dict[str, Any]) -> FieldSpec:
    props = None
    if isinstance(data.get("properties"), dict):
        props = {
            child_name: _field_spec_from_dict(child_name, child_data)
            for child_name, child_data in data["properties"].items()
        }
    return FieldSpec(
        name=name,
        type=FieldType(data["type"]),
        instructions=str(data.get("instructions", "")),
        enum=data.get("enum"),
        unit=data.get("unit"),
        integer=bool(data.get("integer", False)),
        decimals=data.get("decimals"),
        nullable=bool(data.get("nullable", True)),
        items=data.get("items"),
        properties=props,
    )


def reconstruct_field_spec_from_prompt(prompt: str, field_name: str) -> FieldSpec:
    """Reconstruct the exact `FieldSpec` from a rendered Flash slot prompt."""
    if "Fields:\n" not in prompt:
        raise ValueError("Prompt missing 'Fields:\\n' block")
    fields_json = prompt.split("Fields:\n", 1)[1].split("<|im_end|>", 1)[0]
    parsed = json.loads(fields_json)
    if field_name not in parsed:
        raise ValueError(f"Field {field_name!r} absent from prompt schema block")
    return _field_spec_from_dict(field_name, parsed[field_name])


def extract_document_and_ref_from_prompt(prompt: str) -> tuple[str, str | None]:
    """Extract the exact document text and optional reference date from a Flash slot prompt."""
    user_block = prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
    marker = "\nReference date: "
    if marker in user_block:
        doc, ref = user_block.rsplit(marker, 1)
        return doc, ref.strip() or None
    return user_block, None


def load_and_verify_arm_schedule(
    manifest_path: Path,
    seed: int,
    arm: str,
    *,
    root: Path | None = None,
) -> LoadedArmSchedule:
    """Load and strictly hash-verify a frozen `(seed, arm)` schedule without modification."""
    if arm not in {"A", "B", "C"}:
        raise ValueError(f"Unsupported Phase 17 schedule arm: {arm!r} (D/E are deferred)")
    base = root or Path.cwd()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("canonical_test_accessed") is not False:
        raise RuntimeError("Refusing manifest with canonical_test_accessed != false")
    seed_block = manifest["primary_schedule"][str(seed)]

    milestone_files: dict[int, str] = {}
    milestone_sha256: dict[int, str] = {}
    milestone_end_updates: dict[int, int] = {}
    all_updates: list[list[dict[str, Any]]] = []
    seen_keys: set[tuple[str, str]] = set()
    total_rows = 0
    total_sup = 0
    total_prompt = 0

    for milestone in PHASE17_MILESTONES:
        label = f"{arm}.{milestone}"
        entry = seed_block[label]
        rel_path = str(entry["file"])
        full_path = base / rel_path
        actual_sha = sha256_file(full_path)
        if actual_sha != entry["sha256"]:
            raise RuntimeError(
                f"Frozen schedule SHA-256 mismatch for {seed}/{label}: "
                f"expected={entry['sha256']}, actual={actual_sha}"
            )
        rows = read_jsonl_dicts(full_path)
        if len(rows) != int(entry["rows"]):
            raise RuntimeError(
                f"Row count mismatch for {seed}/{label}: expected={entry['rows']}, actual={len(rows)}"
            )
        if token_sum(rows) != PHASE17_MILESTONE_TOKENS:
            raise RuntimeError(
                f"Supervised token mismatch for {seed}/{label}: "
                f"expected={PHASE17_MILESTONE_TOKENS}, actual={token_sum(rows)}"
            )
        end_rows = [int(x) for x in entry["optimizer_update_end_rows"]]
        if len(end_rows) != PHASE17_UPDATES_PER_MILESTONE:
            raise RuntimeError(
                f"Expected {PHASE17_UPDATES_PER_MILESTONE} optimizer updates for {seed}/{label}, got {len(end_rows)}"
            )
        batches = slice_update_batches(rows, end_rows)
        for row in rows:
            key = row_key(row)
            if key in seen_keys:
                raise RuntimeError(f"Duplicate slot {key} across milestones in {seed}/{arm}")
            seen_keys.add(key)
        all_updates.extend(batches)
        milestone_files[milestone] = rel_path
        milestone_sha256[milestone] = actual_sha
        milestone_end_updates[milestone] = len(all_updates)
        total_rows += len(rows)
        total_sup += token_sum(rows)
        total_prompt += sum(int(r["prompt_tokens"]) for r in rows)

    expected_total = PHASE17_MILESTONE_TOKENS * len(PHASE17_MILESTONES)
    if total_sup != expected_total:
        raise RuntimeError(
            f"Total supervised token mismatch for {seed}/{arm}: expected={expected_total}, actual={total_sup}"
        )
    return LoadedArmSchedule(
        seed=seed,
        arm=arm,
        milestone_files=milestone_files,
        milestone_sha256=milestone_sha256,
        milestone_end_updates=milestone_end_updates,
        updates=all_updates,
        total_rows=total_rows,
        total_supervised_tokens=total_sup,
        total_prompt_tokens=total_prompt,
    )


def build_tokenized_slot_item(
    row: dict[str, Any],
    tokenizer: Any,
    eos_id: int,
    *,
    max_seq_len: int = 3072,
) -> dict[str, Any]:
    """Tokenize one slot row and enforce exact BPE, EOS, delimiter, mask, and budget invariants."""
    prompt = str(row["prompt"])
    completion = str(row["completion"])
    bare = str(row["completion_no_eos"])
    if completion != bare + "<|im_end|>":
        raise RuntimeError(f"Missing terminal EOS string for {row['record_id']}:{row['field_name']}")
    if not bare.rstrip().endswith("}"):
        raise RuntimeError(f"Missing closing brace delimiter for {row['record_id']}:{row['field_name']}")

    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    completion_ids = list(tokenizer.encode(completion, add_special_tokens=False))
    bare_ids = list(tokenizer.encode(bare, add_special_tokens=False))
    full_ids = list(tokenizer.encode(prompt + completion, add_special_tokens=False))

    if full_ids != prompt_ids + completion_ids:
        raise RuntimeError(f"Assistant-boundary BPE mismatch for {row['record_id']}:{row['field_name']}")
    if completion_ids != [*bare_ids, eos_id]:
        raise RuntimeError(f"Completion EOS token mismatch for {row['record_id']}:{row['field_name']}")
    if len(full_ids) > max_seq_len:
        raise RuntimeError(
            f"Context cap exceeded ({len(full_ids)} > {max_seq_len}) for {row['record_id']}:{row['field_name']}"
        )
    if len(completion_ids) != int(row["supervised_tokens"]):
        raise RuntimeError(
            f"Supervised token count mismatch for {row['record_id']}:{row['field_name']}: "
            f"manifest={row['supervised_tokens']} actual={len(completion_ids)}"
        )
    if len(prompt_ids) != int(row["prompt_tokens"]):
        raise RuntimeError(
            f"Prompt token count mismatch for {row['record_id']}:{row['field_name']}: "
            f"manifest={row['prompt_tokens']} actual={len(prompt_ids)}"
        )
    labels = [-100] * len(prompt_ids) + completion_ids
    shifted_supervised = sum(1 for tok in labels[1:] if tok != -100)
    if shifted_supervised != len(completion_ids):
        raise RuntimeError(
            f"Shifted loss-mask count mismatch for {row['record_id']}:{row['field_name']}: "
            f"shifted={shifted_supervised} expected={len(completion_ids)}"
        )

    return {
        "input_ids": full_ids,
        "labels": labels,
        "n_prompt": len(prompt_ids),
        "n_sup": len(completion_ids),
        "n_bare": len(bare_ids),
        "record_id": row["record_id"],
        "field_name": row["field_name"],
        "field_type": row["field_type"],
        "expected_status": row["expected_status"],
        "expected_value": row["expected_value"],
        "language": row["language"],
        "source_dataset": row["source_dataset"],
        "family_key": row["family_key"],
    }


def collate_slot_batch_lists(
    items: list[dict[str, Any]],
    pad_id: int,
) -> tuple[list[list[int]], list[list[int]], list[list[int]], int, int]:
    """Right-pad slot items into rectangular lists with explicit attention mask and compute counts."""
    if not items:
        raise ValueError("Cannot collate an empty microbatch")
    max_len = max(len(item["input_ids"]) for item in items)
    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    attention_mask: list[list[int]] = []
    unpadded = 0
    for item in items:
        length = len(item["input_ids"])
        pad_n = max_len - length
        unpadded += length
        input_ids.append(list(item["input_ids"]) + [pad_id] * pad_n)
        labels.append(list(item["labels"]) + [-100] * pad_n)
        attention_mask.append([1] * length + [0] * pad_n)
    padded = max_len * len(items)
    return input_ids, labels, attention_mask, unpadded, padded


def lr_multiplier(step: int, *, warmup_steps: int = 24, total_steps: int = 300) -> float:
    """Phase 14/17 warmup + cosine decay schedule with 0.1 minimum multiplier."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
