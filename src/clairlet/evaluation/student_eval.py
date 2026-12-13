"""Reusable generative student evaluator on fixed stratified validation slices."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from clairlet.evaluation.metrics import EvaluationReport, _slice_summary, evaluate_teacher_runs
from clairlet.preparation.formatters import serialize_sft_record
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldType,
    SplitName,
    TeacherFieldPrediction,
    TeacherRun,
    ValueStatus,
)
from clairlet.schemas.storage import read_jsonl
from clairlet.verification.verifiers import values_match

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def select_stratified_val_records(
    records: list[CanonicalRecord],
    *,
    limit: int = 150,
    fixed_ids_path: Path | None = None,
) -> list[CanonicalRecord]:
    """Select (or reload) a deterministic stratified validation slice across source, tier, and difficulty."""
    val_records = [r for r in records if r.split == SplitName.VALIDATION and not r.quarantined]
    by_id = {r.record_id: r for r in val_records}

    if fixed_ids_path is not None and fixed_ids_path.exists():
        saved = json.loads(fixed_ids_path.read_text(encoding="utf-8"))
        id_list = saved["record_ids"] if isinstance(saved, dict) else saved
        missing = [rid for rid in id_list if rid not in by_id]
        if missing:
            raise KeyError(f"Saved validation IDs missing from canonical validation split: {missing[:3]}")
        return [by_id[rid] for rid in id_list]

    if limit >= len(val_records):
        selected = sorted(val_records, key=lambda r: r.record_id)
    else:
        buckets: dict[tuple[str, str, str], list[CanonicalRecord]] = defaultdict(list)
        for rec in sorted(val_records, key=lambda r: r.record_id):
            buckets[(rec.source_dataset, rec.verification_tier.value, rec.difficulty.value)].append(rec)

        bucket_keys = sorted(buckets.keys())
        selected: list[CanonicalRecord] = []
        idx_map = {k: 0 for k in bucket_keys}
        # Round-robin across strata until limit is reached so rare slices stay represented
        while len(selected) < limit:
            progressed = False
            for k in bucket_keys:
                if len(selected) >= limit:
                    break
                pos = idx_map[k]
                if pos < len(buckets[k]):
                    selected.append(buckets[k][pos])
                    idx_map[k] = pos + 1
                    progressed = True
            if not progressed:
                break

    if fixed_ids_path is not None:
        fixed_ids_path.parent.mkdir(parents=True, exist_ok=True)
        fixed_ids_path.write_text(
            json.dumps(
                {
                    "count": len(selected),
                    "record_ids": [r.record_id for r in selected],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return selected


def parse_generated_json(raw_text: str) -> tuple[dict[str, Any] | None, bool, bool]:
    """Parse model output into a JSON dict, returning (parsed, strict_valid, fallback_valid)."""
    cleaned = raw_text.strip()
    if "<|im_end|>" in cleaned:
        cleaned = cleaned.split("<|im_end|>", 1)[0].strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, True, True
    except json.JSONDecodeError:
        pass

    fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    match = _JSON_BLOCK_RE.search(fenced)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed, False, True
        except json.JSONDecodeError:
            pass
    return None, False, False


def build_teacher_run_from_json(
    record: CanonicalRecord,
    parsed: dict[str, Any] | None,
    *,
    model_name: str,
    model_id: str,
    latency_ms: float,
    peak_vram_mb: float | None = None,
) -> TeacherRun:
    """Convert a parsed JSON output dict into a TeacherRun aligned with record.fields."""
    preds: dict[str, TeacherFieldPrediction] = {}
    for fname, _fspec in record.fields.items():
        if parsed is None:
            preds[fname] = TeacherFieldPrediction(value=None, status=ValueStatus.FAILED_EXTRACTION)
        elif fname not in parsed:
            preds[fname] = TeacherFieldPrediction(value=None, status=ValueStatus.MISSING)
        else:
            val = parsed[fname]
            status = ValueStatus.EXPLICIT_NULL if val is None else ValueStatus.PRESENT
            preds[fname] = TeacherFieldPrediction(value=val, status=status)
    return TeacherRun(
        run_id=f"{model_name}::{record.record_id}",
        teacher_name=model_name,
        teacher_model_id=model_id,
        teacher_revision="local",
        backend="transformers_local",
        request_hash=record.record_id,
        predictions=preds,
        latency_ms=round(latency_ms, 2),
        peak_vram_mb=peak_vram_mb,
        raw_response={} if parsed is not None else {"parse_error": "invalid_json"},
        error=None,
    )


def score_student_predictions(
    records: list[CanonicalRecord],
    runs_by_id: dict[str, TeacherRun],
    strict_flags: dict[str, bool],
    fallback_flags: dict[str, bool],
    *,
    model_name: str,
) -> dict[str, Any]:
    """Evaluate student TeacherRuns with schema validity, verification tiers, length buckets, and error taxonomy."""
    scored_records: list[CanonicalRecord] = []
    by_tier: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    by_doc_len: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    errors: dict[str, int] = defaultdict(int)
    latencies: list[float] = []

    for rec in records:
        run = runs_by_id[rec.record_id]
        if run.latency_ms is not None:
            latencies.append(run.latency_ms)
        clone = rec.model_copy(deep=True)
        clone.teacher_runs = [run]
        scored_records.append(clone)

        if not strict_flags.get(rec.record_id, False):
            errors["invalid_json_strict"] += 1
        if not fallback_flags.get(rec.record_id, False):
            errors["invalid_json_total"] += 1

        parsed_ok = fallback_flags.get(rec.record_id, False)
        len_bucket = "long_ge_1500_chars" if len(rec.document_text) >= 1500 else "short_lt_1500_chars"
        labels = rec.effective_labels()
        for fname, spec in rec.fields.items():
            lbl = labels.get(fname)
            pred = run.predictions.get(fname)
            if lbl is None or pred is None or spec.type in {FieldType.ESTIMATE, FieldType.FORECAST}:
                continue
            norm_ok = values_match(spec, lbl, pred.value, pred.status, reference_date=rec.reference_date)
            exact_ok = pred.value == lbl.value
            by_tier[rec.verification_tier.value].append((exact_ok, norm_ok))
            by_doc_len[len_bucket].append((exact_ok, norm_ok))

            if norm_ok:
                continue
            exp_null = lbl.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or lbl.value is None
            pred_null = pred.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or pred.value is None
            if parsed_ok and pred.status == ValueStatus.MISSING:
                errors["missing_key_when_json_valid"] += 1
            if exp_null and not pred_null:
                errors["hallucinated_non_null"] += 1
            elif not exp_null and pred_null:
                errors["missed_present_value"] += 1
            elif spec.type in {FieldType.NUMBER, FieldType.DURATION, FieldType.COMPUTE}:
                errors["numeric_mismatch"] += 1
            elif spec.type in {FieldType.DATE, FieldType.TIME, FieldType.DATETIME}:
                errors["temporal_mismatch"] += 1
            elif spec.type == FieldType.LIST:
                errors["list_mismatch"] += 1
            elif spec.type == FieldType.BOOLEAN:
                errors["boolean_mismatch"] += 1
            else:
                errors["text_mismatch"] += 1

    base_report: EvaluationReport = evaluate_teacher_runs(scored_records, teacher_name=model_name)
    report_dict = base_report.model_dump()
    sorted_lat = sorted(latencies)
    p50_lat = round(sorted_lat[len(sorted_lat) // 2], 2) if sorted_lat else None
    p95_lat = round(sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))], 2) if sorted_lat else None
    report_dict["schema_validity_rate"] = round(
        sum(1 for r in records if strict_flags.get(r.record_id, False)) / max(1, len(records)),
        4,
    )
    report_dict["fallback_json_validity_rate"] = round(
        sum(1 for r in records if fallback_flags.get(r.record_id, False)) / max(1, len(records)),
        4,
    )
    report_dict["p50_latency_ms"] = p50_lat
    report_dict["p95_latency_ms"] = p95_lat
    report_dict["by_verification_tier"] = {k: _slice_summary(v).model_dump() for k, v in sorted(by_tier.items())}
    report_dict["by_document_length"] = {k: _slice_summary(v).model_dump() for k, v in sorted(by_doc_len.items())}
    report_dict["error_taxonomy"] = dict(sorted(errors.items()))
    return report_dict


def rescore_saved_predictions(
    *,
    preds_path: Path,
    canonical_path: Path = Path("data/canonical.jsonl"),
    val_ids_path: Path = Path("artifacts/phase4_val_eval_ids.json"),
    model_id: str = "Qwen/Qwen3.5-0.8B",
    revision: str | None = "2fc06364715b",
    adapter_dir: Path | None = None,
    model_label: str = "qwen35_0.8b_baseline",
    metrics_out: Path = Path("artifacts/phase4_baseline_qwen08b.json"),
    prior_metrics_path: Path | None = None,
) -> dict[str, Any]:
    """Re-score saved raw JSONL predictions without re-running model inference."""
    all_records = read_jsonl(canonical_path)
    by_id = {r.record_id: r for r in all_records}
    raw_rows = [json.loads(line) for line in preds_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_records = [by_id[r["record_id"]] for r in raw_rows]

    prior_vram = None
    if prior_metrics_path is not None and prior_metrics_path.exists():
        prior_vram = json.loads(prior_metrics_path.read_text(encoding="utf-8")).get("peak_vram_mb")

    runs_by_id: dict[str, TeacherRun] = {}
    strict_flags: dict[str, bool] = {}
    fallback_flags: dict[str, bool] = {}
    for row in raw_rows:
        rid = row["record_id"]
        rec = by_id[rid]
        strict_flags[rid] = bool(row.get("strict_json_valid", False))
        fallback_flags[rid] = bool(row.get("fallback_json_valid", False))
        runs_by_id[rid] = build_teacher_run_from_json(
            rec,
            row.get("parsed_prediction"),
            model_name=model_label,
            model_id=f"{model_id}@{revision}" if revision else model_id,
            latency_ms=float(row.get("latency_ms", 0.0)),
            peak_vram_mb=prior_vram,
        )

    report = score_student_predictions(eval_records, runs_by_id, strict_flags, fallback_flags, model_name=model_label)
    report["model_id"] = model_id
    report["revision"] = revision
    report["adapter_dir"] = str(adapter_dir) if adapter_dir else None
    report["val_ids_path"] = str(val_ids_path)
    report["generation_config"] = {"do_sample": False, "max_new_tokens": 512}
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_generative_eval(
    *,
    model_id: str,
    revision: str | None = None,
    adapter_dir: Path | None = None,
    canonical_path: Path = Path("data/canonical.jsonl"),
    val_ids_path: Path = Path("artifacts/phase4_val_eval_ids.json"),
    limit: int = 150,
    max_new_tokens: int = 512,
    model_label: str = "student",
    metrics_out: Path = Path("artifacts/phase4_eval.json"),
    preds_out: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic local greedy generation evaluation on a fixed validation slice."""
    import os

    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    all_records = read_jsonl(canonical_path)
    eval_records = select_stratified_val_records(all_records, limit=limit, fixed_ids_path=val_ids_path)

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_conditional_gen = False
    if adapter_dir is not None and (adapter_dir / "adapter_model.safetensors").exists():
        st_keys = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu").keys()
        use_conditional_gen = any(".language_model." in k for k in st_keys)

    if use_conditional_gen:
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, revision=revision, dtype=dtype).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype).to(device)

    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        lora_b_norm = sum(
            float(p.detach().abs().sum().cpu())
            for n, p in model.named_parameters()
            if "lora_B" in n
        )
        if lora_b_norm == 0.0:
            raise RuntimeError(f"Loaded LoRA adapter from {adapter_dir} has zero lora_B norm (architecture mismatch).")
    model.eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    runs_by_id: dict[str, TeacherRun] = {}
    strict_flags: dict[str, bool] = {}
    fallback_flags: dict[str, bool] = {}
    raw_pred_rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(eval_records, start=1):
        sft_row = serialize_sft_record(rec)
        prompt = sft_row["prompt"]
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
        prompt_len = enc["input_ids"].shape[1]

        t0 = time.perf_counter()
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        gen_text = tokenizer.decode(gen_ids[0, prompt_len:], skip_special_tokens=False)
        parsed, strict_ok, fallback_ok = parse_generated_json(gen_text)
        strict_flags[rec.record_id] = strict_ok
        fallback_flags[rec.record_id] = fallback_ok
        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0

        run = build_teacher_run_from_json(
            rec,
            parsed,
            model_name=model_label,
            model_id=f"{model_id}@{revision}" if revision else model_id,
            latency_ms=lat_ms,
            peak_vram_mb=peak_mb,
        )
        runs_by_id[rec.record_id] = run

        labels = rec.effective_labels()
        raw_pred_rows.append({
            "record_id": rec.record_id,
            "source_dataset": rec.source_dataset,
            "verification_tier": rec.verification_tier.value,
            "difficulty": rec.difficulty.value,
            "language": rec.language,
            "doc_chars": len(rec.document_text),
            "strict_json_valid": strict_ok,
            "fallback_json_valid": fallback_ok,
            "latency_ms": round(lat_ms, 2),
            "raw_generation": gen_text,
            "parsed_prediction": parsed,
            "reference": {
                k: (None if v.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} else v.value)
                for k, v in labels.items()
            },
        })
        if idx % 10 == 0 or idx == len(eval_records):
            print(f"[{model_label}] evaluated {idx}/{len(eval_records)} (last={lat_ms:.0f}ms)", flush=True)

    report = score_student_predictions(
        eval_records,
        runs_by_id,
        strict_flags,
        fallback_flags,
        model_name=model_label,
    )
    report["model_id"] = model_id
    report["revision"] = revision
    report["adapter_dir"] = str(adapter_dir) if adapter_dir else None
    report["val_ids_path"] = str(val_ids_path)
    report["generation_config"] = {"do_sample": False, "max_new_tokens": max_new_tokens}

    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if preds_out is not None:
        preds_out.parent.mkdir(parents=True, exist_ok=True)
        with open(preds_out, "w", encoding="utf-8") as f:
            for row in raw_pred_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return report
