"""Real Qwen3.5 tokenizer statistics across all splits and training-only views."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from clairlet.preparation.formatters import format_clairic_field_prompt, serialize_sft_record
from clairlet.schemas.canonical import CanonicalRecord, SplitName

logger = logging.getLogger("clairlet.preparation.tokenizer")


class DistributionSummary(BaseModel):
    count: int
    total: int
    mean: float
    p50: float
    p90: float
    p95: float
    p99: float
    max: int


class TokenizerStatsReport(BaseModel):
    tokenizer_id: str
    tokenizer_revision: str
    measured_with_real_tokenizer: bool
    record_count: int
    train_record_count: int = 0
    document_tokens: DistributionSummary
    schema_tokens: DistributionSummary
    answer_tokens: DistributionSummary
    full_record_tokens: DistributionSummary
    sft_tokens: DistributionSummary
    field_level_tokens: DistributionSummary
    train_sft_tokens: DistributionSummary
    train_field_level_tokens: DistributionSummary
    estimated_sft_tokens_per_epoch: int
    estimated_field_level_tokens_per_epoch: int
    train_only_sft_tokens_per_epoch: int = 0
    train_only_field_level_tokens_per_epoch: int = 0
    notes: list[str] = Field(default_factory=list)


def load_qwen_tokenizer(
    model_id: str = "Qwen/Qwen3.5-0.8B", revision: str = "2fc06364715b"
) -> tuple[Any, bool]:
    """Download/load Qwen3.5 tokenizer.json via huggingface_hub + tokenizers."""
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tok_path = hf_hub_download(repo_id=model_id, filename="tokenizer.json", revision=revision)
        return Tokenizer.from_file(tok_path), True
    except Exception as exc:
        logger.warning("Could not load HF tokenizer %s (%s): %s", model_id, revision, exc)
        return None, False


def _count_tokens(tokenizer: Any, text: str) -> int:
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False).ids)
    return max(1, len(text.encode("utf-8")) // 4)


def _summarize(values: list[int]) -> DistributionSummary:
    if not values:
        return DistributionSummary(count=0, total=0, mean=0.0, p50=0.0, p90=0.0, p95=0.0, p99=0.0, max=0)
    arr = np.array(values, dtype=np.int64)
    return DistributionSummary(
        count=int(arr.size),
        total=int(arr.sum()),
        mean=round(float(arr.mean()), 2),
        p50=round(float(np.percentile(arr, 50)), 2),
        p90=round(float(np.percentile(arr, 90)), 2),
        p95=round(float(np.percentile(arr, 95)), 2),
        p99=round(float(np.percentile(arr, 99)), 2),
        max=int(arr.max()),
    )


def compute_tokenizer_stats(
    records: list[CanonicalRecord],
    *,
    model_id: str = "Qwen/Qwen3.5-0.8B",
    revision: str = "2fc06364715b",
    cache_dir: Path | None = None,
) -> TokenizerStatsReport:
    del cache_dir
    tok, is_real = load_qwen_tokenizer(model_id=model_id, revision=revision)
    doc_lens: list[int] = []
    schema_lens: list[int] = []
    ans_lens: list[int] = []
    full_lens: list[int] = []
    sft_lens: list[int] = []
    field_lens: list[int] = []
    train_sft_lens: list[int] = []
    train_field_lens: list[int] = []
    train_count = 0

    for rec in records:
        doc_lens.append(_count_tokens(tok, rec.document_text))
        schema_str = json.dumps({k: v.model_dump(mode="json", exclude_none=True) for k, v in rec.fields.items()}, ensure_ascii=False)
        schema_lens.append(_count_tokens(tok, schema_str))
        labels = rec.effective_labels()
        ans_str = json.dumps({k: v.value for k, v in labels.items()}, ensure_ascii=False)
        ans_lens.append(_count_tokens(tok, ans_str))
        full_lens.append(_count_tokens(tok, rec.model_dump_json()))

        sft_row = serialize_sft_record(rec)
        sft_n = _count_tokens(tok, sft_row["prompt"] + sft_row["completion"])
        sft_lens.append(sft_n)
        is_train = rec.split == SplitName.TRAIN and not rec.quarantined
        if is_train:
            train_count += 1
            train_sft_lens.append(sft_n)

        for fname, fspec in rec.fields.items():
            prompt_str, target_str = format_clairic_field_prompt(rec, fname, fspec, labels.get(fname))
            fn = _count_tokens(tok, prompt_str + target_str)
            field_lens.append(fn)
            if is_train:
                train_field_lens.append(fn)

    sft_sum = _summarize(sft_lens)
    fld_sum = _summarize(field_lens)
    tr_sft_sum = _summarize(train_sft_lens)
    tr_fld_sum = _summarize(train_field_lens)
    notes = []
    if not is_real:
        notes.append("WARNING: HF tokenizer download failed; fallback UTF-8/4 heuristic was used.")
    else:
        notes.append(f"Measured directly with {model_id}@{revision} tokenizer.json.")

    return TokenizerStatsReport(
        tokenizer_id=model_id,
        tokenizer_revision=revision,
        measured_with_real_tokenizer=is_real,
        record_count=len(records),
        train_record_count=train_count,
        document_tokens=_summarize(doc_lens),
        schema_tokens=_summarize(schema_lens),
        answer_tokens=_summarize(ans_lens),
        full_record_tokens=_summarize(full_lens),
        sft_tokens=sft_sum,
        field_level_tokens=fld_sum,
        train_sft_tokens=tr_sft_sum,
        train_field_level_tokens=tr_fld_sum,
        estimated_sft_tokens_per_epoch=sft_sum.total,
        estimated_field_level_tokens_per_epoch=fld_sum.total,
        train_only_sft_tokens_per_epoch=tr_sft_sum.total,
        train_only_field_level_tokens_per_epoch=tr_fld_sum.total,
        notes=notes,
    )
