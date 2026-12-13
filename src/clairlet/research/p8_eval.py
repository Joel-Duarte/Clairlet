"""Phase 8 unified generative evaluator with per-field token confidence alignment and paired bootstrap CIs."""

from __future__ import annotations

import gc
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from clairlet.evaluation.student_eval import parse_generated_json, score_student_predictions
from clairlet.preparation.formatters import serialize_sft_record
from clairlet.research.kernels import inspect_qwen35_kernel_dispatch
from clairlet.research.oracle import paired_document_bootstrap_ci
from clairlet.research.p8_counterfactuals import evaluate_counterfactual_metrics
from clairlet.research.progress import progress_iter
from clairlet.runtime.adaptive import coerce_batch_field_value
from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldType,
    TeacherFieldPrediction,
    TeacherRun,
    ValueStatus,
)
from clairlet.verification.verifiers import values_match


def _find_json_value_span(text: str, field_name: str) -> tuple[int, int] | None:
    """Locate the JSON value substring span [start, end) for a field key in generated text."""
    m = re.search(rf'"{re.escape(field_name)}"\s*:\s*', text)
    if not m:
        return None
    i = m.end()
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return None

    ch = text[i]
    start = i
    if ch == '"':
        i += 1
        escaped = False
        while i < n:
            c = text[i]
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                i += 1
                break
            i += 1
        return start, i

    if ch in "{[":
        close_ch = "}" if ch == "{" else "]"
        depth = 0
        in_str = False
        escaped = False
        while i < n:
            c = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
            i += 1
        return start, i

    while i < n and text[i] not in ",}\r\n":
        i += 1
    while i > start and text[i - 1].isspace():
        i -= 1
    return start, max(start + 1, i)


def extract_field_token_confidences(
    gen_text: str,
    token_pieces: list[str],
    token_logprobs: list[float],
    field_names: list[str],
) -> dict[str, dict[str, Any]]:
    """Align token log-probabilities to JSON field values, falling back cleanly to document-level stats."""
    valid_lps = [float(x) for x in token_logprobs if math.isfinite(x)]
    if valid_lps:
        doc_mean_lp = sum(valid_lps) / len(valid_lps)
        doc_min_lp = min(valid_lps)
    else:
        doc_mean_lp = math.log(0.5)
        doc_min_lp = math.log(0.5)
    doc_mean_prob = round(math.exp(doc_mean_lp), 6)
    doc_min_prob = round(math.exp(doc_min_lp), 6)

    joined = "".join(token_pieces) if token_pieces else gen_text
    spans: list[tuple[int, int, float]] = []
    pos = 0
    for piece, lp in zip(token_pieces, token_logprobs, strict=False):
        nxt = pos + len(piece)
        spans.append((pos, nxt, float(lp)))
        pos = nxt

    out: dict[str, dict[str, Any]] = {}
    for fn in field_names:
        vspan = _find_json_value_span(joined, fn)
        f_lps: list[float] = []
        if vspan is not None:
            vs, ve = vspan
            f_lps = [lp for ts, te, lp in spans if te > vs and ts < ve and math.isfinite(lp)]
        if f_lps:
            mean_lp = sum(f_lps) / len(f_lps)
            min_lp = min(f_lps)
            out[fn] = {
                "field_mean_prob": round(math.exp(mean_lp), 6),
                "field_min_prob": round(math.exp(min_lp), 6),
                "field_mean_logprob": round(mean_lp, 6),
                "doc_mean_prob": doc_mean_prob,
                "doc_min_prob": doc_min_prob,
                "conf_matched": True,
            }
        else:
            out[fn] = {
                "field_mean_prob": doc_mean_prob,
                "field_min_prob": doc_min_prob,
                "field_mean_logprob": round(doc_mean_lp, 6),
                "doc_mean_prob": doc_mean_prob,
                "doc_min_prob": doc_min_prob,
                "conf_matched": False,
            }
    return out


def _build_per_field_rows_and_runs(
    records: list[CanonicalRecord],
    runs: dict[str, TeacherRun],
    strict_flags: dict[str, bool],
    fallback_flags: dict[str, bool],
    conf_by_rec: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    per_field_rows: list[dict[str, Any]] = []
    unseen_hits: list[bool] = []
    unseen_docs: set[str] = set()
    cf_records: list[CanonicalRecord] = []
    cf_preds: dict[str, dict[str, Any]] = {}

    for rec in records:
        labels = rec.effective_labels()
        run = runs[rec.record_id]
        s_ok = strict_flags.get(rec.record_id, False)
        f_ok = fallback_flags.get(rec.record_id, False)
        rec_conf = conf_by_rec.get(rec.record_id, {})

        if rec.source_dataset == "clairlet/p8-counterfactual":
            cf_records.append(rec)
            cf_preds[rec.record_id] = {
                fn: {"value": pred.value, "status": pred.status.value}
                for fn, pred in run.predictions.items()
            }

        for fn, spec in rec.fields.items():
            lbl = labels.get(fn)
            pred = run.predictions.get(fn)
            if lbl is None or pred is None or spec.type in {FieldType.ESTIMATE, FieldType.FORECAST}:
                continue
            ok = bool(values_match(spec, lbl, pred.value, pred.status, reference_date=rec.reference_date))
            exact_ok = pred.value == lbl.value
            fc = rec_conf.get(
                fn,
                {
                    "field_mean_prob": 0.5,
                    "field_min_prob": 0.5,
                    "field_mean_logprob": math.log(0.5),
                    "doc_mean_prob": 0.5,
                    "doc_min_prob": 0.5,
                    "conf_matched": False,
                },
            )
            if rec.source_dataset == "clairlet/p8-unseen-nl":
                unseen_hits.append(ok)
                unseen_docs.add(rec.record_id)
            per_field_rows.append(
                {
                    "record_id": rec.record_id,
                    "document_id": rec.document_id,
                    "source_dataset": rec.source_dataset,
                    "schema_family": rec.schema_family,
                    "language": rec.language,
                    "verification_tier": rec.verification_tier.value,
                    "field_name": fn,
                    "field_type": spec.type.value,
                    "pred_status": pred.status.value,
                    "expected_status": lbl.status.value,
                    "correct": ok,
                    "exact_correct": exact_ok,
                    "strict_json_ok": s_ok,
                    "fallback_json_ok": f_ok,
                    **fc,
                }
            )

    unseen_summary = {
        "documents": len(unseen_docs),
        "fields": len(unseen_hits),
        "accuracy": round(sum(unseen_hits) / max(1, len(unseen_hits)), 4),
    }
    cf_summary = evaluate_counterfactual_metrics(cf_records, cf_preds) if cf_records else None
    return per_field_rows, unseen_summary, cf_summary


def evaluate_records_generative(
    records: list[CanonicalRecord],
    *,
    model_id: str,
    revision: str,
    adapter_dir: Path | None = None,
    label: str,
    max_new_tokens: int = 384,
    progress_desc: str | None = None,
) -> dict[str, Any]:
    """Run greedy local inference + per-field confidence scoring on Phase 8 records."""
    import os

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    dispatch = inspect_qwen35_kernel_dispatch()
    if "Qwen3.5-2B" in model_id and dispatch["backend"] != "reference":
        raise RuntimeError(
            f"Refusing non-reference backend {dispatch['backend']!r} for {model_id}: 2B optimized kernels failed parity."
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_id,
        revision=revision,
        dtype=dtype,
        local_files_only=True,
    ).to(dev)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir)).eval() if adapter_dir else base_model.eval()

    runs: dict[str, TeacherRun] = {}
    strict_flags: dict[str, bool] = {}
    fallback_flags: dict[str, bool] = {}
    conf_by_rec: dict[str, dict[str, dict[str, Any]]] = {}
    latencies_ms: list[float] = []
    eos_id = tok.eos_token_id

    with torch.inference_mode():
        for rec in progress_iter(records, desc=progress_desc or f"p8:{label}", total=len(records), min_interval_s=3.0):
            prompt = serialize_sft_record(rec)["prompt"]
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=eos_id,
                eos_token_id=eos_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            if dev.type == "cuda":
                torch.cuda.synchronize()
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(lat_ms)

            prompt_len = int(enc["input_ids"].shape[1])
            gen_ids = gen_out.sequences[0, prompt_len:].tolist()
            scores = getattr(gen_out, "scores", None) or ()
            token_pieces: list[str] = []
            token_lps: list[float] = []
            for idx, tid in enumerate(gen_ids):
                if eos_id is not None and tid == eos_id:
                    break
                piece = tok.decode([tid], skip_special_tokens=False)
                token_pieces.append(piece)
                if idx < len(scores):
                    lp = float(torch.log_softmax(scores[idx][0].float(), dim=-1)[tid].item())
                else:
                    lp = math.log(0.5)
                token_lps.append(lp)

            raw_txt = tok.decode(gen_out.sequences[0, prompt_len:], skip_special_tokens=False)
            parsed, s_ok, f_ok = parse_generated_json(raw_txt)
            strict_flags[rec.record_id] = s_ok
            fallback_flags[rec.record_id] = f_ok
            conf_by_rec[rec.record_id] = extract_field_token_confidences(
                raw_txt, token_pieces, token_lps, list(rec.fields.keys())
            )

            preds: dict[str, TeacherFieldPrediction] = {}
            for fn, sp in rec.fields.items():
                if sp.type in {FieldType.ESTIMATE, FieldType.FORECAST}:
                    preds[fn] = TeacherFieldPrediction(value=None, status=ValueStatus.UNSUPPORTED)
                elif parsed is None:
                    preds[fn] = TeacherFieldPrediction(value=None, status=ValueStatus.FAILED_EXTRACTION)
                elif fn not in parsed:
                    preds[fn] = TeacherFieldPrediction(value=None, status=ValueStatus.MISSING)
                else:
                    v, st = coerce_batch_field_value(parsed[fn], sp, rec.reference_date)
                    preds[fn] = TeacherFieldPrediction(value=v, status=st)

            runs[rec.record_id] = TeacherRun(
                run_id=f"{label}::{rec.record_id}",
                teacher_name=label,
                teacher_model_id=model_id,
                teacher_revision=revision,
                backend=f"transformers_{dispatch['backend']}",
                request_hash=rec.record_id,
                predictions=preds,
                latency_ms=round(lat_ms, 2),
            )

    peak_vram_mb = round(torch.cuda.max_memory_allocated(dev) / (1024**2), 2) if dev.type == "cuda" else 0.0
    del model, base_model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    rep = score_student_predictions(records, runs, strict_flags, fallback_flags, model_name=label)
    sorted_lat = sorted(latencies_ms)
    n_lat = len(sorted_lat)
    rep["mean_latency_ms"] = round(sum(sorted_lat) / max(1, n_lat), 2)
    rep["p50_latency_ms"] = round(sorted_lat[n_lat // 2], 2) if n_lat else 0.0
    rep["p95_latency_ms"] = round(sorted_lat[min(n_lat - 1, int(0.95 * n_lat))], 2) if n_lat else 0.0
    rep["peak_vram_mb"] = peak_vram_mb
    rep["backend"] = dispatch["backend"]

    per_field_rows, unseen_summary, cf_summary = _build_per_field_rows_and_runs(
        records, runs, strict_flags, fallback_flags, conf_by_rec
    )
    rep["unseen_nl"] = unseen_summary
    if cf_summary is not None:
        rep["counterfactual"] = cf_summary
    return {"summary": rep, "per_field_rows": per_field_rows, "runs": runs}


def compare_arms_paired_bootstrap(
    records: list[CanonicalRecord],
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired document-cluster bootstrap CIs comparing arm A minus arm B across slices."""
    idx_a = {(r["record_id"], r["field_name"]): r for r in rows_a}
    idx_b = {(r["record_id"], r["field_name"]): r for r in rows_b}
    keys = sorted(idx_a.keys())
    if keys != sorted(idx_b.keys()):
        raise ValueError("Aligned (record_id, field_name) key mismatch between arm A and arm B.")

    doc_map = {r.record_id: r.document_id for r in records}
    doc_ids = [doc_map.get(k[0], idx_a[k]["document_id"]) for k in keys]
    hits_a = [bool(idx_a[k]["correct"]) for k in keys]
    hits_b = [bool(idx_b[k]["correct"]) for k in keys]

    overall = paired_document_bootstrap_ci(doc_ids, hits_a, hits_b, repeats=n_boot, seed=seed)

    by_ftype: dict[str, list[int]] = defaultdict(list)
    by_src: dict[str, list[int]] = defaultdict(list)
    unseen_idx: list[int] = []
    cf_idx: list[int] = []
    for pos, k in enumerate(keys):
        row = idx_a[k]
        by_ftype[row["field_type"]].append(pos)
        by_src[row["source_dataset"]].append(pos)
        if row["source_dataset"] == "clairlet/p8-unseen-nl":
            unseen_idx.append(pos)
        elif row["source_dataset"] == "clairlet/p8-counterfactual":
            cf_idx.append(pos)

    def _subset(idxs: list[int], sub_seed: int) -> dict[str, Any]:
        return paired_document_bootstrap_ci(
            [doc_ids[i] for i in idxs],
            [hits_a[i] for i in idxs],
            [hits_b[i] for i in idxs],
            repeats=n_boot,
            seed=sub_seed,
        )

    return {
        "overall": overall,
        "by_field_type": {ft: _subset(idxs, seed + i + 1) for i, (ft, idxs) in enumerate(sorted(by_ftype.items()))},
        "by_source_dataset": {src: _subset(idxs, seed + 100 + i) for i, (src, idxs) in enumerate(sorted(by_src.items()))},
        "unseen_nl": _subset(unseen_idx, seed + 500) if unseen_idx else None,
        "counterfactual": _subset(cf_idx, seed + 600) if cf_idx else None,
    }
