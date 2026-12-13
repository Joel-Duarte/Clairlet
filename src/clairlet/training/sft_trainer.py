"""Experiment A: Audited Qwen3.5-0.8B BF16 LoRA supervised fine-tuning pipeline."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class SFTTrainConfig(BaseModel):
    model_id: str = "Qwen/Qwen3.5-0.8B"
    revision: str = "2fc06364715b"
    train_path: Path = Path("artifacts/train_verified_sft.jsonl")
    val_path: Path = Path("artifacts/validation_sft.jsonl")
    output_dir: Path = Path("artifacts/exp_a_smoke_out")
    metrics_out: Path = Path("artifacts/exp_a_smoke_metrics.json")
    max_seq_len: int = 2048
    micro_batch_size: int = 1
    grad_accum_steps: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    epochs: float | None = None
    max_steps: int | None = 5
    save_every_steps: int = 200
    eval_every_steps: int = 200
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    gradient_checkpointing: bool = True
    seed: int = 42
    max_train_samples: int | None = 16
    max_val_samples: int | None = 8
    resume_from: Path | None = None


def build_masked_sft_tokens(
    prompt: str,
    completion: str,
    tokenizer: Any,
    max_seq_len: int = 2048,
    *,
    require_eos: bool = True,
) -> dict[str, list[int]] | None:
    """Tokenize prompt + completion with assistant-only loss masking (-100 on prompt).

    Never silently truncates a completion: returns None when ``len(prompt) + len(completion) > max_seq_len``.
    """
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    comp_ids = list(tokenizer.encode(completion, add_special_tokens=False))
    if not prompt_ids or not comp_ids:
        return None
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if require_eos and eos_id is not None and comp_ids[-1] != eos_id:
        return None
    if len(prompt_ids) + len(comp_ids) > max_seq_len:
        return None
    input_ids = prompt_ids + comp_ids
    labels = [-100] * len(prompt_ids) + comp_ids
    if all(lbl == -100 for lbl in labels):
        return None
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def assert_disjoint_splits(train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]) -> None:
    """Ensure training and validation splits share zero record_ids or document_ids."""
    train_rids = {r.get("record_id") for r in train_rows if r.get("record_id") is not None}
    val_rids = {r.get("record_id") for r in val_rows if r.get("record_id") is not None}
    rid_overlap = train_rids & val_rids
    if rid_overlap:
        raise ValueError(f"Train/val record_id leakage detected ({len(rid_overlap)} shared IDs)")

    train_dids = {r.get("document_id") for r in train_rows if r.get("document_id") is not None}
    val_dids = {r.get("document_id") for r in val_rows if r.get("document_id") is not None}
    did_overlap = train_dids & val_dids
    if did_overlap:
        raise ValueError(f"Train/val document_id leakage detected ({len(did_overlap)} shared IDs)")


def load_masked_sft_dataset(
    jsonl_path: Path,
    tokenizer: Any,
    *,
    max_seq_len: int = 2048,
    max_samples: int | None = None,
    require_eos: bool = True,
) -> tuple[list[dict[str, Any]], int, int]:
    """Load masked SFT examples plus truncation count and raw row count."""
    items: list[dict[str, Any]] = []
    skipped_truncated = 0
    raw_rows = _read_jsonl_rows(jsonl_path)
    for obj in raw_rows:
        item = build_masked_sft_tokens(
            obj["prompt"],
            obj["completion"],
            tokenizer,
            max_seq_len=max_seq_len,
            require_eos=require_eos,
        )
        if item is None:
            skipped_truncated += 1
            continue
        items.append({
            **item,
            "record_id": obj.get("record_id"),
            "document_id": obj.get("document_id"),
            "verification_tier": obj.get("verification_tier"),
        })
        if max_samples is not None and len(items) >= max_samples:
            break
    return items, skipped_truncated, len(raw_rows)


def shuffled_epoch_indices(n_items: int, seed: int, epoch: int) -> list[int]:
    """Deterministic per-epoch permutation of dataset indices."""
    order = list(range(n_items))
    random.Random(seed + epoch).shuffle(order)
    return order


def _collate_batch(items: list[dict[str, Any]], pad_id: int) -> dict[str, Any]:
    import torch

    max_len = max(len(x["input_ids"]) for x in items)
    input_ids, attn_mask, labels = [], [], []
    for x in items:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad_n)
        attn_mask.append(x["attention_mask"] + [0] * pad_n)
        labels.append(x["labels"] + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def shifted_supervised_token_count(labels: Any) -> int:
    """Exact count of supervised next-token targets after causal shift."""
    return int((labels[:, 1:] != -100).sum().item())


def _evaluate_val(
    model: Any,
    val_items: list[dict[str, Any]],
    pad_id: int,
    device: Any,
) -> tuple[float | None, int]:
    """Evaluate token-weighted validation cross-entropy loss across supervised tokens."""
    import torch

    if not val_items:
        return None, 0
    model.eval()
    total_nll = 0.0
    total_sup_tokens = 0
    with torch.no_grad():
        for item in val_items:
            batch = _collate_batch([item], pad_id)
            n_sup = shifted_supervised_token_count(batch["labels"])
            if n_sup <= 0:
                continue
            gpu_batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**gpu_batch)
            total_nll += float(out.loss.detach().cpu()) * n_sup
            total_sup_tokens += n_sup
    model.train()
    if total_sup_tokens == 0:
        return None, 0
    return round(total_nll / total_sup_tokens, 4), total_sup_tokens


def _make_cosine_lr_scheduler(optimizer: Any, total_steps: int, warmup_steps: int) -> Any:
    import torch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _save_checkpoint(
    ckpt_dir: Path,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    state: dict[str, Any],
) -> None:
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    torch.save(scheduler.state_dict(), ckpt_dir / "scheduler.pt")
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_sft_experiment(cfg: SFTTrainConfig) -> dict[str, Any]:
    """Run audited BF16 LoRA SFT (pilot or full training) on Qwen/Qwen3.5-0.8B."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_items, train_skipped, raw_train_rows = load_masked_sft_dataset(
        cfg.train_path,
        tokenizer,
        max_seq_len=cfg.max_seq_len,
        max_samples=cfg.max_train_samples,
    )
    val_items, val_skipped, _raw_val_rows = load_masked_sft_dataset(
        cfg.val_path,
        tokenizer,
        max_seq_len=cfg.max_seq_len,
        max_samples=cfg.max_val_samples,
    )
    if not train_items:
        raise RuntimeError("No valid training examples fit within max_seq_len.")
    assert_disjoint_splits(train_items, val_items)

    effective_batch = cfg.micro_batch_size * cfg.grad_accum_steps
    steps_per_epoch = max(1, math.ceil(len(train_items) / effective_batch))
    if cfg.max_steps is not None:
        planned_steps = cfg.max_steps
    elif cfg.epochs is not None:
        planned_steps = max(1, math.ceil(cfg.epochs * steps_per_epoch))
    else:
        planned_steps = 5

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        cfg.model_id,
        revision=cfg.revision,
        dtype=dtype,
    ).to(device)

    if cfg.gradient_checkpointing:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base_model.enable_input_require_grads()

    start_step = 0
    epoch = 0
    cursor = 0
    total_tokens = 0
    supervised_tokens = 0

    if cfg.resume_from is not None and cfg.resume_from.exists():
        model = PeftModel.from_pretrained(base_model, str(cfg.resume_from), is_trainable=True)
        state_file = cfg.resume_from / "trainer_state.json"
        if state_file.exists():
            saved_state = json.loads(state_file.read_text(encoding="utf-8"))
            start_step = int(saved_state.get("step", 0))
            epoch = int(saved_state.get("epoch", 0))
            cursor = int(saved_state.get("cursor", 0))
            total_tokens = int(saved_state.get("total_tokens_processed", 0))
            supervised_tokens = int(saved_state.get("supervised_tokens_processed", 0))
    else:
        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=cfg.target_modules,
        )
        model = get_peft_model(base_model, lora_cfg)

    load_seconds = round(time.perf_counter() - t_load0, 2)
    post_load_vram_mb = round(torch.cuda.memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    warmup_steps = max(1, int(planned_steps * cfg.warmup_ratio)) if planned_steps > 2 else 0
    scheduler = _make_cosine_lr_scheduler(optimizer, planned_steps, warmup_steps)

    if cfg.resume_from is not None and (cfg.resume_from / "optimizer.pt").exists():
        optimizer.load_state_dict(torch.load(cfg.resume_from / "optimizer.pt", map_location=device))
    if cfg.resume_from is not None and (cfg.resume_from / "scheduler.pt").exists():
        scheduler.load_state_dict(torch.load(cfg.resume_from / "scheduler.pt", map_location=device))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    step = start_step
    epoch_order = shuffled_epoch_indices(len(train_items), cfg.seed, epoch)
    step_logs: list[dict[str, float | int | None]] = []
    val_logs: list[dict[str, float | int | None]] = []
    checkpoints_saved: list[str] = []
    t_train0 = time.perf_counter()

    while step < planned_steps:
        micro_batches: list[tuple[dict[str, Any], int]] = []
        accum_sup_tokens = 0
        for _ in range(cfg.grad_accum_steps):
            batch_items: list[dict[str, Any]] = []
            for _m in range(cfg.micro_batch_size):
                if cursor >= len(epoch_order):
                    epoch += 1
                    cursor = 0
                    epoch_order = shuffled_epoch_indices(len(train_items), cfg.seed, epoch)
                batch_items.append(train_items[epoch_order[cursor]])
                cursor += 1
            batch = _collate_batch(batch_items, tokenizer.pad_token_id)
            n_sup = shifted_supervised_token_count(batch["labels"])
            total_tokens += int(batch["attention_mask"].sum().item())
            accum_sup_tokens += n_sup
            micro_batches.append((batch, n_sup))

        if accum_sup_tokens <= 0:
            raise RuntimeError(f"Zero supervised tokens encountered at step {step}.")

        optimizer.zero_grad(set_to_none=True)
        accum_nll_weighted = 0.0
        for batch, n_sup in micro_batches:
            if n_sup <= 0:
                continue
            gpu_batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**gpu_batch).loss * (float(n_sup) / float(accum_sup_tokens))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss detected at step {step + 1}: {loss.item()}")
            loss.backward()
            accum_nll_weighted += float(loss.detach().cpu())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).detach().cpu())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite grad_norm detected at step {step + 1}: {grad_norm}")

        current_lr = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
        step += 1
        supervised_tokens += accum_sup_tokens

        step_logs.append({
            "step": step,
            "epoch": epoch,
            "train_loss": round(accum_nll_weighted, 4),
            "supervised_tokens": accum_sup_tokens,
            "grad_norm": round(grad_norm, 4),
            "lr": round(current_lr, 8),
        })
        if step == 1 or step % 20 == 0 or step == planned_steps:
            elapsed = max(0.01, time.perf_counter() - t_train0)
            print(
                f"[exp_a] step={step}/{planned_steps} epoch={epoch} "
                f"loss={accum_nll_weighted:.4f} gnorm={grad_norm:.3f} lr={current_lr:.2e} "
                f"tok/s={total_tokens / elapsed:.1f}",
                flush=True,
            )

        if cfg.eval_every_steps > 0 and step % cfg.eval_every_steps == 0 and step < planned_steps:
            mid_val_loss, mid_val_sup = _evaluate_val(model, val_items, tokenizer.pad_token_id, device)
            val_logs.append({"step": step, "val_loss": mid_val_loss, "val_supervised_tokens": mid_val_sup})
            print(f"[exp_a] eval step={step} val_loss={mid_val_loss} sup_tokens={mid_val_sup}", flush=True)

        if cfg.save_every_steps > 0 and step % cfg.save_every_steps == 0:
            ckpt_dir = cfg.output_dir / f"checkpoint-step-{step}"
            _save_checkpoint(
                ckpt_dir,
                model,
                optimizer,
                scheduler,
                {
                    "step": step,
                    "epoch": epoch,
                    "cursor": cursor,
                    "total_tokens_processed": total_tokens,
                    "supervised_tokens_processed": supervised_tokens,
                },
            )
            checkpoints_saved.append(str(ckpt_dir))

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = round(time.perf_counter() - t_train0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    final_val_loss, val_sup_tokens = _evaluate_val(model, val_items, tokenizer.pad_token_id, device)
    val_logs.append({"step": step, "val_loss": final_val_loss, "val_supervised_tokens": val_sup_tokens})

    final_dir = cfg.output_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))

    metrics = {
        "model_id": cfg.model_id,
        "revision": cfg.revision,
        "dataset": {
            "train_path": str(cfg.train_path),
            "val_path": str(cfg.val_path),
            "raw_train_rows": raw_train_rows,
            "train_examples_loaded": len(train_items),
            "train_skipped_over_max_seq_len": train_skipped,
            "val_examples_loaded": len(val_items),
            "val_skipped_over_max_seq_len": val_skipped,
        },
        "hyperparams": {
            "max_seq_len": cfg.max_seq_len,
            "micro_batch_size": cfg.micro_batch_size,
            "grad_accum_steps": cfg.grad_accum_steps,
            "effective_batch_size": effective_batch,
            "learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "warmup_steps": warmup_steps,
            "lora_r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "planned_steps": planned_steps,
            "epochs_completed": epoch + (cursor / max(1, len(train_items))),
            "seed": cfg.seed,
        },
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "dtype": str(dtype),
        "load_seconds": load_seconds,
        "post_load_vram_mb": post_load_vram_mb,
        "peak_vram_mb": peak_vram_mb,
        "total_params": total_params,
        "trainable_lora_params": trainable_params,
        "trainable_fraction": round(trainable_params / max(1, total_params), 5),
        "start_step": start_step,
        "final_step": step,
        "total_tokens_processed": total_tokens,
        "supervised_tokens_processed": supervised_tokens,
        "train_seconds": train_seconds,
        "tokens_per_second": round(total_tokens / max(0.01, train_seconds), 2),
        "supervised_tokens_per_second": round(supervised_tokens / max(0.01, train_seconds), 2),
        "val_loss": final_val_loss,
        "val_supervised_tokens": val_sup_tokens,
        "val_logs": val_logs,
        "step_logs": step_logs,
        "checkpoints_saved": checkpoints_saved,
        "final_adapter_dir": str(final_dir),
    }
    cfg.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    cfg.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
