#!/usr/bin/env python3
"""Train a text-only Qwen3.5-4B LoRA adapter from explicit Phase 27 JSONL rows.

Each input object must contain ``record_id``, ``field_name``, ``prompt``,
``completion`` and positive integer ``supervised_tokens``. The latter is a
declared scheduling count; actual token exposure is measured with the pinned
tokenizer. No Phase 25/26 row-schema fallback is performed. The post-trained
instruction-tuned checkpoint is published as ``Qwen/Qwen3.5-4B``; the
repository does not use a ``-Instruct`` suffix.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import shutil
import signal
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
ARCHITECTURE = "Qwen3_5ForCausalLM"
SCHEMA_VERSION = "phase27-qwen4b-training-rows-v1"
DEFAULT_MILESTONES = (24_000, 48_000, 72_000, 96_000)
DEFAULT_MAX_SEQ_LEN = 4_608
DEFAULT_SEED = 2701
GATE_MIN_RECORDS = 8
GATE_OPTIMIZER_STEPS = 3
RECOVERY_CHECKPOINT_EVERY_STEPS = 100
CHECKPOINT_SCHEMA_VERSION = "phase27-qwen4b-checkpoint-v3"
LORA_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
)
LAYER_PREFIX = "model.layers."


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = DEFAULT_SEED
    microbatch_size: int = 1
    effective_batch_size: int = 4
    learning_rate: float = 1.0e-4
    weight_decay: float = 0.01
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    milestones: tuple[int, ...] = DEFAULT_MILESTONES


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def dataset_content_identity(rows: list[dict[str, Any]]) -> str:
    """Hash row contents independent of order; order is bound separately."""
    canonical = sorted(rows, key=lambda row: (str(row["record_id"]), str(row["field_name"])))
    return sha256_json(canonical)


def row_order_identity(rows: list[dict[str, Any]]) -> str:
    return sha256_json([(str(row["record_id"]), str(row["field_name"])) for row in rows])


def deterministic_row_order(rows: list[dict[str, Any]], seed: int) -> list[tuple[str, str]]:
    keys = [(str(row["record_id"]), str(row["field_name"])) for row in rows]
    return sorted(keys, key=lambda key: hashlib.sha256(
        f"phase27-qwen4b-{seed}\x1f{key[0]}\x1f{key[1]}".encode()
    ).digest())


def select_gate_rows(
    rows: list[dict[str, Any]], seed: int, record_limit: int = GATE_MIN_RECORDS
) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: hashlib.sha256(
        f"phase27-gate-{seed}\x1f{row['record_id']}\x1f{row['field_name']}".encode()
    ).digest())
    one_per_record: dict[str, dict[str, Any]] = {}
    for row in ordered:
        one_per_record.setdefault(str(row["record_id"]), row)
    if len(one_per_record) < GATE_MIN_RECORDS:
        raise ValueError(f"Overfit gate requires at least {GATE_MIN_RECORDS} distinct actual record_id values")
    if record_limit < GATE_MIN_RECORDS:
        raise ValueError(f"Gate selection limit must be at least {GATE_MIN_RECORDS}")
    return list(one_per_record.values())[:record_limit]


def deterministic_gate_batches(
    items: list[dict[str, Any]], effective_batch_size: int,
    optimizer_steps: int = GATE_OPTIMIZER_STEPS,
) -> list[list[dict[str, Any]]]:
    if not items:
        raise ValueError("Gate batch schedule requires at least one item")
    if effective_batch_size < 1 or optimizer_steps < 1:
        raise ValueError("Gate batch size and optimizer steps must be positive")
    return [
        [items[(step * effective_batch_size + offset) % len(items)] for offset in range(effective_batch_size)]
        for step in range(optimizer_steps)
    ]


def validate_gate_result(
    *, initial_loss: float, final_loss: float, step_losses: list[float],
    changed_parameter_tensors: int, record_count: int, optimizer_steps: int,
) -> None:
    if record_count < GATE_MIN_RECORDS:
        raise ValueError(f"Overfit gate requires at least {GATE_MIN_RECORDS} actual records")
    if optimizer_steps < GATE_OPTIMIZER_STEPS or len(step_losses) < GATE_OPTIMIZER_STEPS:
        raise ValueError(f"Overfit gate requires at least {GATE_OPTIMIZER_STEPS} optimizer steps")
    if not all(math.isfinite(value) for value in [initial_loss, final_loss, *step_losses]):
        raise ValueError("Overfit gate losses must all be finite")
    if final_loss >= initial_loss:
        raise ValueError(f"Overfit gate did not reduce loss ({initial_loss:.6f} -> {final_loss:.6f})")
    if changed_parameter_tensors <= 0:
        raise ValueError("Overfit gate did not change any trainable parameter")


def validate_resume_state(
    *, rows: list[dict[str, Any]], config: TrainingConfig,
    metadata: dict[str, Any], state: dict[str, Any],
) -> None:
    required_state = ("optimizer", "scheduler", "torch_rng", "cuda_rng", "python_rng", "telemetry")
    missing_state = [key for key in required_state if key not in state]
    if missing_state or any(state.get(key) is None for key in ("optimizer", "scheduler", "torch_rng", "python_rng")):
        raise ValueError(f"Resume checkpoint lacks durable optimizer/scheduler/RNG state: {missing_state}")
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError("Resume checkpoint schema lacks telemetry and recovery metadata")
    content_hash = dataset_content_identity(rows)
    order_hash = row_order_identity(rows)
    for label, payload in (("checkpoint", metadata), ("training state", state)):
        if payload.get("dataset_content_identity_sha256") != content_hash:
            raise ValueError(f"Resume {label} dataset content identity differs")
        if payload.get("row_order_identity_sha256") != order_hash:
            raise ValueError(f"Resume {label} row-order identity differs")
    if state.get("config") != asdict(config):
        raise ValueError("Resume training configuration differs")
    exposure = [(str(record_id), str(field_name)) for record_id, field_name in state.get("exposure", [])]
    sampler_position = state.get("sampler_position")
    if not isinstance(sampler_position, int) or sampler_position != len(exposure):
        raise ValueError("Resume sampler position does not match saved exposure length")
    if sampler_position != state.get("step", -1) * config.effective_batch_size:
        raise ValueError("Resume sampler position does not match completed effective batches")
    ordered = deterministic_row_order(rows, config.seed)
    expected = [ordered[index % len(ordered)] for index in range(sampler_position)]
    if exposure != expected:
        raise ValueError("Resume exposure does not match the deterministic sampler prefix")
    if metadata.get("exposure_identity_sha256") != sha256_json(exposure):
        raise ValueError("Resume checkpoint exposure hash differs from training state")
    for key in ("step", "supervised_tokens", "prompt_tokens", "sampler_position", "next_milestone"):
        if metadata.get(key) != state.get(key):
            raise ValueError(f"Resume checkpoint {key} differs from training state")
    accounting = exposure_accounting(
        cumulative_supervised_tokens=state["supervised_tokens"],
        cumulative_prompt_tokens=state["prompt_tokens"],
        cumulative_optimizer_steps=state["step"],
        cumulative_examples=len(exposure),
        run_start=state["run_start_accounting"],
        previous_boundary=state["previous_boundary_accounting"],
    )
    if metadata.get("exposure_accounting") != accounting:
        raise ValueError("Resume cumulative/added boundary accounting differs from saved exposure")
    if metadata.get("telemetry") != state.get("telemetry"):
        raise ValueError("Resume checkpoint telemetry differs from training state")
    telemetry_counts = {
        "cumulative_optimizer_steps": state["step"],
        "cumulative_examples": len(exposure),
        "cumulative_supervised_tokens": state["supervised_tokens"],
        "cumulative_prompt_tokens": state["prompt_tokens"],
    }
    if any(state["telemetry"].get(key) != value for key, value in telemetry_counts.items()):
        raise ValueError("Resume telemetry totals disagree with checkpoint exposure")
    expected_milestone = sum(int(state["supervised_tokens"]) >= value for value in config.milestones)
    if state.get("next_milestone") != expected_milestone:
        raise ValueError("Resume milestone cursor disagrees with cumulative supervised-token exposure")


def exposure_accounting(
    *, cumulative_supervised_tokens: int, cumulative_prompt_tokens: int,
    cumulative_optimizer_steps: int, cumulative_examples: int,
    run_start: dict[str, int], previous_boundary: dict[str, int],
) -> dict[str, int]:
    """Report cumulative totals, additions since resume, and latest-boundary deltas."""
    values = {
        "supervised_tokens": cumulative_supervised_tokens,
        "prompt_tokens": cumulative_prompt_tokens,
        "optimizer_steps": cumulative_optimizer_steps,
        "examples": cumulative_examples,
    }
    result: dict[str, int] = {}
    for name, cumulative in values.items():
        result[f"{name}_cumulative"] = cumulative
        result[f"{name}_added"] = cumulative - run_start[name]
        result[f"{name}_since_previous_boundary"] = cumulative - previous_boundary[name]
    return result


def checkpoint_reasons(step: int, reached_milestones: list[int]) -> list[str]:
    reasons = []
    if reached_milestones:
        reasons.append("milestone")
    if step > 0 and step % RECOVERY_CHECKPOINT_EVERY_STEPS == 0:
        reasons.append("recovery")
    return reasons


def add_deadline_checkpoint_reason(reasons: list[str], signal_number: int | None) -> list[str]:
    result = list(reasons)
    if signal_number is not None and "deadline_stop" not in result:
        result.append("deadline_stop")
    return result


@contextlib.contextmanager
def deadline_stop_request() -> Any:
    request: dict[str, int | None] = {"signal": None}
    previous_handlers: dict[int, Any] = {}

    def request_stop(signal_number: int, _frame: Any) -> None:
        if request["signal"] is None:
            request["signal"] = signal_number

    for signal_number in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signal_number] = signal.getsignal(signal_number)
        signal.signal(signal_number, request_stop)
    try:
        yield request
    finally:
        for signal_number, previous in previous_handlers.items():
            signal.signal(signal_number, previous)


def device_metadata(torch_module: Any, device: str) -> dict[str, Any]:
    if not device.startswith("cuda"):
        return {"device_name": device, "device_capability": None}
    torch_device = torch_module.device(device)
    major, minor = torch_module.cuda.get_device_capability(torch_device)
    return {
        "device_name": torch_module.cuda.get_device_name(torch_device),
        "device_capability": f"{major}.{minor}",
    }


def peak_cuda_memory_mib(torch_module: Any, device: str) -> dict[str, float | None]:
    if not device.startswith("cuda"):
        return {"peak_cuda_allocated_mib": None, "peak_cuda_reserved_mib": None}
    mib = 1024**2
    return {
        "peak_cuda_allocated_mib": round(torch_module.cuda.max_memory_allocated(device) / mib, 3),
        "peak_cuda_reserved_mib": round(torch_module.cuda.max_memory_reserved(device) / mib, 3),
    }


def rate_metrics(
    *, seconds: float, optimizer_steps: int, examples: int,
    supervised_tokens: int, prompt_tokens: int,
) -> dict[str, float | None]:
    def rate(value: int) -> float | None:
        return round(value / seconds, 6) if seconds > 0 else None

    return {
        "optimizer_steps_per_second": rate(optimizer_steps),
        "examples_per_second": rate(examples),
        "supervised_tokens_per_second": rate(supervised_tokens),
        "prompt_tokens_per_second": rate(prompt_tokens),
    }


def build_training_telemetry(
    *, torch_module: Any, device: str, model_load_seconds: float,
    tokenization_seconds: float, training_seconds: float, total_run_seconds: float,
    added_steps: int, added_examples: int, added_supervised_tokens: int,
    added_prompt_tokens: int, cumulative_steps: int, cumulative_examples: int,
    cumulative_supervised_tokens: int, cumulative_prompt_tokens: int,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    previous = previous or {}
    memory = peak_cuda_memory_mib(torch_module, device)
    device_info = device_metadata(torch_module, device)
    prior_training = float(previous.get("total_training_seconds", 0.0))
    total_training = prior_training + training_seconds
    current_rates = rate_metrics(
        seconds=training_seconds,
        optimizer_steps=added_steps,
        examples=added_examples,
        supervised_tokens=added_supervised_tokens,
        prompt_tokens=added_prompt_tokens,
    )
    cumulative_rates = rate_metrics(
        seconds=total_training,
        optimizer_steps=cumulative_steps,
        examples=cumulative_examples,
        supervised_tokens=cumulative_supervised_tokens,
        prompt_tokens=cumulative_prompt_tokens,
    )
    previous_allocated = previous.get("peak_cuda_allocated_mib")
    previous_reserved = previous.get("peak_cuda_reserved_mib")
    current_allocated = memory["peak_cuda_allocated_mib"]
    current_reserved = memory["peak_cuda_reserved_mib"]
    return {
        **device_info,
        "model_load_seconds": round(model_load_seconds, 3),
        "model_load_seconds_cumulative": round(
            float(previous.get("model_load_seconds_cumulative", 0.0)) + model_load_seconds, 3
        ),
        "tokenization_seconds": round(tokenization_seconds, 3),
        "tokenization_seconds_cumulative": round(
            float(previous.get("tokenization_seconds_cumulative", 0.0)) + tokenization_seconds, 3
        ),
        "training_seconds_added": round(training_seconds, 3),
        "total_training_seconds": round(total_training, 3),
        "total_run_seconds": round(total_run_seconds, 3),
        "added_rates": current_rates,
        "cumulative_rates": cumulative_rates,
        "peak_cuda_allocated_mib": (
            max(previous_allocated or 0.0, current_allocated or 0.0) if current_allocated is not None else None
        ),
        "peak_cuda_reserved_mib": (
            max(previous_reserved or 0.0, current_reserved or 0.0) if current_reserved is not None else None
        ),
        "peak_cuda_allocated_mib_this_run": current_allocated,
        "peak_cuda_reserved_mib_this_run": current_reserved,
        "cumulative_optimizer_steps": cumulative_steps,
        "cumulative_examples": cumulative_examples,
        "cumulative_supervised_tokens": cumulative_supervised_tokens,
        "cumulative_prompt_tokens": cumulative_prompt_tokens,
    }


def restore_training_state(state: dict[str, Any], optimizer: Any, scheduler: Any, torch_module: Any) -> None:
    """Restore all durable optimizer, scheduler, and RNG state before resuming."""
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch_module.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch_module.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_num, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_num}")
            required = ("record_id", "field_name", "prompt", "completion", "supervised_tokens")
            missing = [key for key in required if key not in row]
            if missing:
                raise ValueError(f"Missing required Phase 27 row fields at {path}:{line_num}: {missing}")
            if not all(isinstance(row[key], str) and row[key].strip() for key in required[:4]):
                raise ValueError(f"Identity, prompt, and completion must be non-empty strings at {path}:{line_num}")
            if isinstance(row["supervised_tokens"], bool) or not isinstance(row["supervised_tokens"], int) or row["supervised_tokens"] < 1:
                raise ValueError(f"supervised_tokens must be a positive integer at {path}:{line_num}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No Phase 27 training rows found: {path}")
    keys = [(row["record_id"], row["field_name"]) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Training row identities must be unique")
    return rows


def validate_milestones(values: Iterable[int]) -> tuple[int, ...]:
    milestones = tuple(int(value) for value in values)
    if not milestones or any(value <= 0 for value in milestones):
        raise ValueError("milestones must be positive supervised-token totals")
    if tuple(sorted(set(milestones))) != milestones:
        raise ValueError("milestones must be strictly increasing")
    return milestones


def verify_schedule(rows: list[dict[str, Any]], config: TrainingConfig) -> dict[str, Any]:
    if config.seed != DEFAULT_SEED:
        raise ValueError(f"Phase 27 pilot seed is locked to {DEFAULT_SEED}")
    if config.milestones != DEFAULT_MILESTONES:
        raise ValueError(f"Phase 27 pilot milestones are locked to {DEFAULT_MILESTONES}")
    if config.microbatch_size < 1 or config.effective_batch_size < config.microbatch_size:
        raise ValueError("batch sizes must be positive and effective batch >= microbatch")
    if config.effective_batch_size % config.microbatch_size:
        raise ValueError("effective batch size must be divisible by microbatch size")
    if config.max_seq_len < 2:
        raise ValueError("max_seq_len must be at least 2")
    milestones = validate_milestones(config.milestones)
    declared = [int(row["supervised_tokens"]) for row in rows]
    ordered = sorted(rows, key=lambda row: hashlib.sha256(
        f"phase27-qwen4b-{config.seed}\x1f{row['record_id']}\x1f{row['field_name']}".encode()
    ).digest())
    cumulative = 0
    examples = 0
    reached: list[dict[str, int]] = []
    target_index = 0
    while target_index < len(milestones):
        batch = [ordered[index % len(ordered)] for index in range(
            examples, examples + config.effective_batch_size
        )]
        cumulative += sum(int(row["supervised_tokens"]) for row in batch)
        examples += len(batch)
        while target_index < len(milestones) and cumulative >= milestones[target_index]:
            reached.append({"milestone_tokens": milestones[target_index], "examples_seen": examples})
            target_index += 1
    return {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "architecture": ARCHITECTURE,
        "row_count": len(rows),
        "declared_supervised_tokens": sum(declared),
        "effective_batch_size": config.effective_batch_size,
        "microbatch_size": config.microbatch_size,
        "milestones": reached,
        "schedule_identity_sha256": sha256_json([(r["record_id"], r["field_name"]) for r in ordered]),
        "dataset_content_identity_sha256": dataset_content_identity(rows),
        "row_order_identity_sha256": row_order_identity(rows),
        "canonical_test_accessed": False,
    }


def validate_lora_targets(module_names: Iterable[str]) -> dict[str, int]:
    counts = dict.fromkeys(LORA_TARGETS, 0)
    for name in module_names:
        if name.startswith(LAYER_PREFIX):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in counts:
                counts[leaf] += 1
    missing = [name for name, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"Pinned Qwen3.5 layer target coverage is incomplete: {missing}")
    return counts


def tokenize_rows(rows: list[dict[str, Any]], tokenizer: Any, max_seq_len: int) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for row in rows:
        prompt = tokenizer.encode(row["prompt"], add_special_tokens=False)
        completion = tokenizer.encode(row["completion"], add_special_tokens=False)
        combined = tokenizer.encode(row["prompt"] + row["completion"], add_special_tokens=False)
        if not prompt or not completion or combined != prompt + completion:
            raise ValueError(f"Prompt/completion tokenizer boundary mismatch: {row['record_id']}:{row['field_name']}")
        if len(completion) != row["supervised_tokens"]:
            raise ValueError(f"Declared supervised token count differs from tokenizer output: {row['record_id']}:{row['field_name']}")
        if len(combined) > max_seq_len:
            raise ValueError(f"Sequence exceeds max_seq_len for {row['record_id']}:{row['field_name']}")
        encoded.append({
            "input_ids": list(combined),
            "labels": [-100] * len(prompt) + list(completion),
            "prompt_tokens": len(prompt),
            "supervised_tokens": len(completion),
            "record_id": row["record_id"],
            "field_name": row["field_name"],
        })
    return encoded


def _model_load_options(torch_module: Any) -> dict[str, Any]:
    return {
        "revision": MODEL_REVISION,
        "local_files_only": True,
        "dtype": torch_module.bfloat16,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }


def _load_model(device: str, initial_adapter: Path | None = None) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3_5ForCausalLM
    except ImportError as exc:
        raise RuntimeError(
            "Qwen3.5 text-only loading requires a Transformers build with Qwen3_5ForCausalLM support (v5.2+)."
        ) from exc

    # AutoModel unwraps the composite checkpoint's text_config, avoiding loading its vision tower.
    base = AutoModelForCausalLM.from_pretrained(MODEL_ID, **_model_load_options(torch))
    if not isinstance(base, Qwen3_5ForCausalLM):
        raise RuntimeError(f"Expected text-only {ARCHITECTURE}, found {type(base).__name__}")
    target_counts = validate_lora_targets(name for name, module in base.named_modules() if hasattr(module, "weight"))
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=list(LORA_TARGETS),
    )
    if initial_adapter is None:
        model = get_peft_model(base, lora_config)
    else:
        model = PeftModel.from_pretrained(base, str(initial_adapter / "adapter"), is_trainable=True)
        loaded = model.peft_config.get("default")
        if loaded is None or set(loaded.target_modules or ()) != set(LORA_TARGETS):
            raise ValueError("Resume adapter target modules differ from the pinned contract")
    model.to(torch.device(device))
    model.train()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    head = model.get_base_model().get_output_embeddings()
    hidden_owner = model.get_base_model().model
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    if trainable <= 0 or head is None or hidden_owner is None:
        raise RuntimeError("LoRA model has no trainable parameters or text output components")
    return model, tokenizer, hidden_owner, head, {"target_counts": target_counts, "trainable_parameters": trainable}


def _collate(items: list[dict[str, Any]], pad_id: int, device: Any) -> tuple[Any, Any, Any]:
    import torch

    width = max(len(item["input_ids"]) for item in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long, device=device)
    labels = torch.full((len(items), width), -100, dtype=torch.long, device=device)
    mask = torch.zeros((len(items), width), dtype=torch.long, device=device)
    for index, item in enumerate(items):
        length = len(item["input_ids"])
        ids[index, :length] = torch.tensor(item["input_ids"], dtype=torch.long, device=device)
        labels[index, :length] = torch.tensor(item["labels"], dtype=torch.long, device=device)
        mask[index, :length] = 1
    return ids, labels, mask


def _assistant_loss(model: Any, hidden_owner: Any, head: Any, ids: Any, labels: Any, mask: Any) -> tuple[Any, int]:
    import torch.nn.functional as F

    hidden = hidden_owner(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    wanted = labels[:, 1:] != -100
    selected_hidden = hidden[:, :-1, :][wanted]
    selected_labels = labels[:, 1:][wanted]
    if selected_labels.numel() == 0:
        raise ValueError("Batch has no supervised assistant tokens")
    # Projection is performed only for supervised prediction positions.
    logits = head(selected_hidden)
    return F.cross_entropy(logits.float(), selected_labels, reduction="sum"), int(selected_labels.numel())


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _checkpoint(
    *, model: Any, optimizer: Any, scheduler: Any, output_dir: Path,
    step: int, supervised_tokens: int, prompt_tokens: int, exposure: list[tuple[str, str]],
    sampler_position: int, next_milestone: int, milestones_reached: list[int],
    reasons: list[str], checkpoint_loss: float,
    run_start: dict[str, int], previous_boundary: dict[str, int],
    dataset_content_hash: str, row_order_hash: str, telemetry: dict[str, Any],
    config: TrainingConfig,
) -> Path:
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    final = output_dir / f"step_{step:06d}_tokens_{supervised_tokens:08d}"
    if final.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {final}")
    staging = Path(tempfile.mkdtemp(prefix=f".{final.name}.", dir=output_dir))
    try:
        model.save_pretrained(staging / "adapter", safe_serialization=True)
        torch.save({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "python_rng": random.getstate(),
            "step": step,
            "supervised_tokens": supervised_tokens,
            "prompt_tokens": prompt_tokens,
            "exposure": exposure,
            "sampler_position": sampler_position,
            "next_milestone": next_milestone,
            "dataset_content_identity_sha256": dataset_content_hash,
            "row_order_identity_sha256": row_order_hash,
            "run_start_accounting": run_start,
            "previous_boundary_accounting": previous_boundary,
            "telemetry": telemetry,
            "config": asdict(config),
        }, staging / "training_state.pt")
        accounting = exposure_accounting(
            cumulative_supervised_tokens=supervised_tokens,
            cumulative_prompt_tokens=prompt_tokens,
            cumulative_optimizer_steps=step,
            cumulative_examples=len(exposure),
            run_start=run_start,
            previous_boundary=previous_boundary,
        )
        _atomic_json(staging / "checkpoint.json", {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "seed": config.seed,
            "architecture": ARCHITECTURE,
            "step": step,
            "supervised_tokens": supervised_tokens,
            "prompt_tokens": prompt_tokens,
            "examples_seen": len(exposure),
            "exposure_identity_sha256": sha256_json(exposure),
            "sampler_position": sampler_position,
            "next_milestone": next_milestone,
            "milestones_reached": milestones_reached,
            "checkpoint_reasons": reasons,
            "checkpoint_loss": checkpoint_loss,
            "dataset_content_identity_sha256": dataset_content_hash,
            "row_order_identity_sha256": row_order_hash,
            "exposure_accounting": accounting,
            "telemetry": telemetry,
            "canonical_test_accessed": False,
        })
        files = sorted(path for path in staging.rglob("*") if path.is_file())
        manifest = {str(path.relative_to(staging)): sha256_file(path) for path in files}
        _atomic_json(staging / "hash_manifest.json", {
            "schema_version": "phase27-checkpoint-hashes-v1",
            "files": manifest,
            "checkpoint_sha256": sha256_json(manifest),
        })
        os.replace(staging, final)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return final


def _verify_checkpoint(path: Path) -> dict[str, Any]:
    manifest_path = path / "hash_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, digest in manifest["files"].items():
        if sha256_file(path / name) != digest:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
    if sha256_json(manifest["files"]) != manifest["checkpoint_sha256"]:
        raise ValueError("Checkpoint hash manifest digest mismatch")
    return json.loads((path / "checkpoint.json").read_text(encoding="utf-8"))


def checkpoint_manifest(output_dir: Path) -> list[dict[str, Any]]:
    entries = []
    for path in sorted(output_dir.glob("step_*")):
        if not path.is_dir() or not (path / "checkpoint.json").is_file():
            continue
        metadata = _verify_checkpoint(path)
        entries.append({
            "path": str(path),
            "step": metadata["step"],
            "supervised_tokens_cumulative": metadata["supervised_tokens"],
            "checkpoint_reasons": metadata.get("checkpoint_reasons", []),
            "milestones_reached": metadata.get("milestones_reached", []),
            "exposure_accounting": metadata.get("exposure_accounting"),
            "checkpoint_loss": metadata.get("checkpoint_loss"),
            "telemetry": metadata.get("telemetry"),
            "checkpoint_sha256": json.loads((path / "hash_manifest.json").read_text(encoding="utf-8"))["checkpoint_sha256"],
        })
    return entries


def _evaluate_loss(
    model: Any, hidden_owner: Any, head: Any, items: list[dict[str, Any]], pad_id: int,
    microbatch_size: int,
) -> float:
    import torch

    loss_total = 0.0
    token_total = 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(items), microbatch_size):
            batch = items[start : start + microbatch_size]
            ids_t, labels_t, mask_t = _collate(batch, pad_id, model.device)
            loss_sum, count = _assistant_loss(model, hidden_owner, head, ids_t, labels_t, mask_t)
            loss_total += float(loss_sum.float().item())
            token_total += count
    model.train()
    if token_total == 0:
        raise ValueError("Gate evaluation has no supervised assistant tokens")
    return loss_total / token_total


def train_overfit_gate(
    rows: list[dict[str, Any]], *, output_dir: Path, config: TrainingConfig,
    device: str,
) -> dict[str, Any]:
    """Run an isolated 8-record, 3-step overfit gate without pilot checkpoints."""
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not device.startswith("cuda") or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The overfit gate requires a CUDA BF16 device")
    if config.seed != DEFAULT_SEED:
        raise ValueError(f"Phase 27 gate seed is locked to {DEFAULT_SEED}")
    if config.microbatch_size < 1 or config.effective_batch_size < config.microbatch_size:
        raise ValueError("batch sizes must be positive and effective batch >= microbatch")
    if config.effective_batch_size % config.microbatch_size:
        raise ValueError("effective batch size must be divisible by microbatch size")
    gate_rows = select_gate_rows(rows, config.seed, max(GATE_MIN_RECORDS, config.effective_batch_size))
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite gate output: {output_dir}")
    run_started = time.perf_counter()
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.reset_peak_memory_stats(device)
    model_load_started = time.perf_counter()
    model, tokenizer, hidden_owner, head, model_meta = _load_model(device)
    model_load_seconds = time.perf_counter() - model_load_started
    tokenization_started = time.perf_counter()
    items = tokenize_rows(gate_rows, tokenizer, config.max_seq_len)
    tokenization_seconds = time.perf_counter() - tokenization_started
    pad_id = int(tokenizer.pad_token_id)
    initial_loss = _evaluate_loss(model, hidden_owner, head, items, pad_id, config.microbatch_size)
    trainable = [param for param in model.parameters() if param.requires_grad]
    initial_parameters = [param.detach().cpu().clone() for param in trainable]
    optimizer = torch.optim.AdamW(trainable, lr=config.learning_rate, weight_decay=config.weight_decay)
    train_losses: list[float] = []
    seen: list[tuple[str, str]] = []
    batches = deterministic_gate_batches(items, config.effective_batch_size)
    training_started = time.perf_counter()
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        batch_count = 0
        batch_loss = 0.0
        for start in range(0, len(batch), config.microbatch_size):
            micro = batch[start : start + config.microbatch_size]
            ids_t, labels_t, mask_t = _collate(micro, pad_id, model.device)
            loss_sum, count = _assistant_loss(model, hidden_owner, head, ids_t, labels_t, mask_t)
            (loss_sum / sum(item["supervised_tokens"] for item in batch)).backward()
            batch_loss += float(loss_sum.detach().float().item())
            batch_count += count
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        train_losses.append(batch_loss / batch_count)
        seen.extend((item["record_id"], item["field_name"]) for item in batch)
    training_seconds = time.perf_counter() - training_started
    final_loss = _evaluate_loss(model, hidden_owner, head, items, pad_id, config.microbatch_size)
    changed_tensors = sum(
        not torch.equal(before, after.detach().cpu())
        for before, after in zip(initial_parameters, trainable, strict=True)
    )
    validate_gate_result(
        initial_loss=initial_loss,
        final_loss=final_loss,
        step_losses=train_losses,
        changed_parameter_tensors=changed_tensors,
        record_count=len({row["record_id"] for row in gate_rows}),
        optimizer_steps=len(train_losses),
    )
    content_hash = dataset_content_identity(rows)
    order_hash = row_order_identity(rows)
    gate_exposure = [item for batch in batches for item in batch]
    telemetry = build_training_telemetry(
        torch_module=torch,
        device=device,
        model_load_seconds=model_load_seconds,
        tokenization_seconds=tokenization_seconds,
        training_seconds=training_seconds,
        total_run_seconds=time.perf_counter() - run_started,
        added_steps=len(train_losses),
        added_examples=len(gate_exposure),
        added_supervised_tokens=sum(item["supervised_tokens"] for item in gate_exposure),
        added_prompt_tokens=sum(item["prompt_tokens"] for item in gate_exposure),
        cumulative_steps=len(train_losses),
        cumulative_examples=len(gate_exposure),
        cumulative_supervised_tokens=sum(item["supervised_tokens"] for item in gate_exposure),
        cumulative_prompt_tokens=sum(item["prompt_tokens"] for item in gate_exposure),
    )
    summary = {
        "schema_version": "phase27-qwen4b-overfit-gate-v1",
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "seed": config.seed,
        "gate_record_count": len(gate_rows),
        "gate_record_identity_sha256": sha256_json([row["record_id"] for row in gate_rows]),
        "optimizer_steps": GATE_OPTIMIZER_STEPS,
        "effective_batch_size": config.effective_batch_size,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "optimizer_step_losses": train_losses,
        "changed_trainable_parameter_tensors": changed_tensors,
        "examples_exposed": len(seen),
        "dataset_content_identity_sha256": content_hash,
        "row_order_identity_sha256": order_hash,
        "target_counts": model_meta["target_counts"],
        "trainable_parameters": model_meta["trainable_parameters"],
        "telemetry": telemetry,
        "canonical_test_accessed": False,
        "long_run_checkpoint_created": False,
    }
    staging_parent = output_dir.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=staging_parent))
    try:
        model.save_pretrained(staging / "adapter", safe_serialization=True)
        _atomic_json(staging / "gate_summary.json", summary)
        os.replace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return summary


def train(
    rows: list[dict[str, Any]], *, output_dir: Path, config: TrainingConfig,
    device: str, resume: Path | None = None,
) -> dict[str, Any]:
    import torch

    run_started = time.perf_counter()
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not device.startswith("cuda"):
        raise ValueError("Actual training requires a CUDA BF16 device; use --verify-only on CPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("The selected CUDA device does not support BF16 training")
    if config.seed != DEFAULT_SEED or config.milestones != DEFAULT_MILESTONES:
        raise ValueError("Phase 27 pilot seed and full milestone contract are locked")
    schedule = verify_schedule(rows, config)
    content_hash = dataset_content_identity(rows)
    order_hash = row_order_identity(rows)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    resume_state = None
    if resume:
        resume_meta = _verify_checkpoint(resume)
        if resume_meta.get("model_id") != MODEL_ID or resume_meta.get("revision") != MODEL_REVISION:
            raise ValueError("Resume checkpoint model pin differs")
        if resume_meta.get("dataset_content_identity_sha256") != content_hash:
            raise ValueError("Resume dataset content identity differs")
        if resume_meta.get("row_order_identity_sha256") != order_hash:
            raise ValueError("Resume row-order identity differs")
        resume_state = torch.load(resume / "training_state.pt", map_location="cpu", weights_only=False)
        validate_resume_state(rows=rows, config=config, metadata=resume_meta, state=resume_state)
    torch.cuda.reset_peak_memory_stats(device)
    model_load_started = time.perf_counter()
    model, tokenizer, hidden_owner, head, model_meta = _load_model(device, resume)
    model_load_seconds = time.perf_counter() - model_load_started
    tokenization_started = time.perf_counter()
    items = tokenize_rows(rows, tokenizer, config.max_seq_len)
    tokenization_seconds = time.perf_counter() - tokenization_started
    ids = sorted(range(len(items)), key=lambda index: hashlib.sha256(
        f"phase27-qwen4b-{config.seed}\x1f{items[index]['record_id']}\x1f{items[index]['field_name']}".encode()
    ).digest())
    items = [items[index] for index in ids]
    pad_id = int(tokenizer.pad_token_id)
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=config.learning_rate, weight_decay=config.weight_decay)
    projected_tokens = 0
    projected_steps = 0
    while projected_tokens < config.milestones[-1]:
        for offset in range(config.effective_batch_size):
            projected_tokens += items[(offset + projected_steps * config.effective_batch_size) % len(items)]["supervised_tokens"]
        projected_steps += 1
    total_steps = max(1, projected_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    previous_telemetry = resume_state["telemetry"] if resume_state is not None else None
    step = supervised = prompt_tokens = cursor = next_milestone = 0
    exposure: list[tuple[str, str]] = []
    run_start = {"supervised_tokens": 0, "prompt_tokens": 0, "optimizer_steps": 0, "examples": 0}
    if resume_state is not None:
        restore_training_state(resume_state, optimizer, scheduler, torch)
        step = resume_state["step"]
        supervised = resume_state["supervised_tokens"]
        prompt_tokens = resume_state["prompt_tokens"]
        exposure = resume_state["exposure"]
        run_start = {
            "supervised_tokens": supervised,
            "prompt_tokens": prompt_tokens,
            "optimizer_steps": step,
            "examples": len(exposure),
        }
        cursor = resume_state["sampler_position"]
        next_milestone = resume_state["next_milestone"]
        item_by_key = {(item["record_id"], item["field_name"]): item for item in items}
        try:
            restored_items = [item_by_key[(str(record_id), str(field_name))] for record_id, field_name in exposure]
        except KeyError as exc:
            raise ValueError("Resume exposure references a row absent from this dataset") from exc
        if sum(item["supervised_tokens"] for item in restored_items) != supervised:
            raise ValueError("Resume cumulative supervised tokens disagree with saved exposure")
        if sum(item["prompt_tokens"] for item in restored_items) != prompt_tokens:
            raise ValueError("Resume cumulative prompt tokens disagree with saved exposure")
    if output_dir.exists() and not resume:
        raise FileExistsError(f"Refusing to overwrite run output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_boundary = dict(run_start)
    last_saved_step = resume_state["step"] if resume_state is not None else -1
    batches: list[tuple[list[dict[str, Any]], int]] = []
    current: list[dict[str, Any]] = []
    scheduled_sup = supervised
    while scheduled_sup < config.milestones[-1]:
        for _ in range(config.effective_batch_size):
            item = items[cursor % len(items)]
            current.append(item)
            cursor += 1
            scheduled_sup += item["supervised_tokens"]
        batches.append((current, cursor))
        current = []
    training_started = time.perf_counter()
    stop_context = deadline_stop_request()
    stop_request = stop_context.__enter__()
    for batch, batch_cursor in batches:
        batch_loss = 0.0
        batch_count = 0
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(batch), config.microbatch_size):
            micro = batch[start : start + config.microbatch_size]
            ids_t, labels_t, mask_t = _collate(micro, pad_id, model.device)
            loss_sum, count = _assistant_loss(model, hidden_owner, head, ids_t, labels_t, mask_t)
            (loss_sum / sum(item["supervised_tokens"] for item in batch)).backward()
            batch_loss += float(loss_sum.detach().item())
            batch_count += count
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1
        supervised += batch_count
        prompt_tokens += sum(item["prompt_tokens"] for item in batch)
        exposure.extend((item["record_id"], item["field_name"]) for item in batch)
        reached_now: list[int] = []
        while next_milestone < len(config.milestones) and supervised >= config.milestones[next_milestone]:
            reached_now.append(config.milestones[next_milestone])
            next_milestone += 1
        reasons = add_deadline_checkpoint_reason(
            checkpoint_reasons(step, reached_now), stop_request["signal"]
        )
        if reasons:
            current_telemetry = build_training_telemetry(
                torch_module=torch,
                device=device,
                model_load_seconds=model_load_seconds,
                tokenization_seconds=tokenization_seconds,
                training_seconds=time.perf_counter() - training_started,
                total_run_seconds=time.perf_counter() - run_started,
                added_steps=step - run_start["optimizer_steps"],
                added_examples=len(exposure) - run_start["examples"],
                added_supervised_tokens=supervised - run_start["supervised_tokens"],
                added_prompt_tokens=prompt_tokens - run_start["prompt_tokens"],
                cumulative_steps=step,
                cumulative_examples=len(exposure),
                cumulative_supervised_tokens=supervised,
                cumulative_prompt_tokens=prompt_tokens,
                previous=previous_telemetry,
            )
            _checkpoint(
                model=model, optimizer=optimizer, scheduler=scheduler, output_dir=output_dir,
                step=step, supervised_tokens=supervised, prompt_tokens=prompt_tokens,
                exposure=exposure, sampler_position=batch_cursor, next_milestone=next_milestone,
                milestones_reached=reached_now, reasons=reasons,
                checkpoint_loss=batch_loss / batch_count, run_start=run_start,
                previous_boundary=previous_boundary,
                dataset_content_hash=content_hash, row_order_hash=order_hash,
                telemetry=current_telemetry,
                config=config,
            )
            last_saved_step = step
            previous_boundary = {
                "supervised_tokens": supervised,
                "prompt_tokens": prompt_tokens,
                "optimizer_steps": step,
                "examples": len(exposure),
            }
        if stop_request["signal"] is not None:
            if last_saved_step != step:
                deadline_reasons = add_deadline_checkpoint_reason(
                    checkpoint_reasons(step, reached_now), stop_request["signal"]
                )
                current_telemetry = build_training_telemetry(
                    torch_module=torch,
                    device=device,
                    model_load_seconds=model_load_seconds,
                    tokenization_seconds=tokenization_seconds,
                    training_seconds=time.perf_counter() - training_started,
                    total_run_seconds=time.perf_counter() - run_started,
                    added_steps=step - run_start["optimizer_steps"],
                    added_examples=len(exposure) - run_start["examples"],
                    added_supervised_tokens=supervised - run_start["supervised_tokens"],
                    added_prompt_tokens=prompt_tokens - run_start["prompt_tokens"],
                    cumulative_steps=step,
                    cumulative_examples=len(exposure),
                    cumulative_supervised_tokens=supervised,
                    cumulative_prompt_tokens=prompt_tokens,
                    previous=previous_telemetry,
                )
                _checkpoint(
                    model=model, optimizer=optimizer, scheduler=scheduler, output_dir=output_dir,
                    step=step, supervised_tokens=supervised, prompt_tokens=prompt_tokens,
                    exposure=exposure, sampler_position=batch_cursor, next_milestone=next_milestone,
                    milestones_reached=reached_now, reasons=deadline_reasons,
                    checkpoint_loss=batch_loss / batch_count, run_start=run_start,
                    previous_boundary=previous_boundary,
                    dataset_content_hash=content_hash, row_order_hash=order_hash,
                    telemetry=current_telemetry, config=config,
                )
                last_saved_step = step
            break
    stop_context.__exit__(None, None, None)
    training_seconds = time.perf_counter() - training_started
    telemetry = build_training_telemetry(
        torch_module=torch,
        device=device,
        model_load_seconds=model_load_seconds,
        tokenization_seconds=tokenization_seconds,
        training_seconds=training_seconds,
        total_run_seconds=time.perf_counter() - run_started,
        added_steps=step - run_start["optimizer_steps"],
        added_examples=len(exposure) - run_start["examples"],
        added_supervised_tokens=supervised - run_start["supervised_tokens"],
        added_prompt_tokens=prompt_tokens - run_start["prompt_tokens"],
        cumulative_steps=step,
        cumulative_examples=len(exposure),
        cumulative_supervised_tokens=supervised,
        cumulative_prompt_tokens=prompt_tokens,
        previous=previous_telemetry,
    )
    accounting = exposure_accounting(
        cumulative_supervised_tokens=supervised,
        cumulative_prompt_tokens=prompt_tokens,
        cumulative_optimizer_steps=step,
        cumulative_examples=len(exposure),
        run_start=run_start,
        previous_boundary=previous_boundary,
    )
    all_checkpoints = checkpoint_manifest(output_dir)
    summary = {"schema_version": SCHEMA_VERSION, **schedule, "actual_supervised_tokens": supervised,
               "actual_prompt_tokens": prompt_tokens,
               "optimizer_steps": step,
               "exposure_accounting": accounting,
               "dataset_content_identity_sha256": content_hash,
               "row_order_identity_sha256": order_hash,
               "checkpoint_manifest": all_checkpoints,
               "checkpoints": [
                   item for item in all_checkpoints
                   if "milestone" in item["checkpoint_reasons"]
               ],
               "recovery_checkpoints": [
                   item for item in all_checkpoints
                   if "recovery" in item["checkpoint_reasons"]
               ],
               "stopped_for_signal": stop_request["signal"],
               "telemetry": telemetry,
               "target_counts": model_meta["target_counts"], "trainable_parameters": model_meta["trainable_parameters"]}
    _atomic_json(output_dir / "run_summary.json", summary)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("verify-only", "train", "gate"), default="verify-only")
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--effective-batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = TrainingConfig(
        seed=args.seed,
        microbatch_size=args.microbatch_size,
        effective_batch_size=args.effective_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_seq_len=args.max_seq_len,
    )
    rows = read_rows(args.rows)
    if args.mode == "verify-only":
        if args.resume:
            raise ValueError("--resume is available only in train mode")
        print(json.dumps(verify_schedule(rows, config), sort_keys=True))
        return
    if args.mode == "gate":
        if args.resume:
            raise ValueError("The short gate cannot resume pilot checkpoints")
        output = args.output or Path("artifacts/phase27_training/qwen35_4b_gate_seed2701")
        result = train_overfit_gate(rows, output_dir=output, config=config, device=args.device)
    else:
        output = args.output or Path("artifacts/phase27_training/qwen35_4b_seed2701")
        result = train(rows, output_dir=output, config=config, device=args.device, resume=args.resume)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
