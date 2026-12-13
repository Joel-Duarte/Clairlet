"""Unified System 1 evaluation metrics, strict vs historical scoring, and end-to-end latency profiling."""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any

from clairlet.preparation.system1_candidates import strict_values_match
from clairlet.preparation.system1_targets import (
    SYSTEM1_SUPPORTED_TYPES,
    TargetAdmissionPolicy,
    compile_targets,
)
from clairlet.research.progress import progress_iter
from clairlet.runtime.system1 import (
    System1Result,
    extract,
    extract_deterministic_candidate_control,
)
from clairlet.schemas.canonical import CanonicalRecord
from clairlet.verification.verifiers import values_match

REACHABLE_PRESENT_STATUSES = {
    "reachable_direct",
    "reachable_unit_convert",
    "reachable_relative_date",
    "reachable_year_inferred",
    "reachable_locale_alt",
}


def _pct(num: int, den: int) -> float:
    return round(num / den, 4) if den > 0 else 0.0


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[idx], 2)


def _missing_f1(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = fp = fn = 0
    for r in rows:
        exp_abs = r["expected_status"] in {"missing", "explicit_null"}
        pred_abs = r["pred_status"] in {"missing", "explicit_null"}
        if exp_abs and pred_abs:
            tp += 1
        elif not exp_abs and pred_abs:
            fp += 1
        elif exp_abs and not pred_abs:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def score_system1_results(
    records: list[CanonicalRecord],
    results: list[System1Result],
    tokenizer: Any,
    *,
    max_doc_tokens: int = 1024,
    peak_alloc_mb: float = 0.0,
    peak_reserved_mb: float = 0.0,
    model_params: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute comprehensive three-denominator System 1 metrics and per-field ledger rows."""
    adm = TargetAdmissionPolicy(max_doc_tokens=max_doc_tokens, allow_train_positive_injection=False)
    rows: list[dict[str, Any]] = []

    latencies: list[float] = []
    assembly_valid_docs = 0
    doc_exact_supported = 0
    doc_exact_all = 0
    total_encoder_passes = 0
    total_generated_tokens = 0
    total_candidates_scored = 0
    route_counts: Counter[str] = Counter()

    for rec, res in zip(records, results, strict=True):
        ex = compile_targets(rec, tokenizer, admission=adm)
        ft_by_name = {ft.field_name: ft for ft in ex.field_targets}
        labels = rec.effective_labels()

        latencies.append(res.trace.latency_ms)
        total_encoder_passes += res.trace.document_encoder_passes
        total_generated_tokens += res.trace.generated_tokens
        total_candidates_scored += res.trace.candidates_scored
        for rk, rv in res.trace.route_counts.items():
            route_counts[rk] += rv
        if res.assembly_valid:
            assembly_valid_docs += 1

        all_ok_doc = True
        supp_ok_doc = True
        has_supp = False

        for fname, spec in rec.fields.items():
            lbl = labels.get(fname)
            if lbl is None:
                continue
            fr = res.fields[fname]
            ft = ft_by_name[fname]
            supported = spec.type in SYSTEM1_SUPPORTED_TYPES and ft.supported

            strict_ok = strict_values_match(
                spec,
                lbl,
                fr.value,
                fr.status,
                reference_date=rec.reference_date,
                abstained=fr.abstained,
            )
            hist_ok = (
                False
                if fr.abstained
                else values_match(spec, lbl, fr.value, fr.status, reference_date=rec.reference_date)
            )

            # Evidence grounding check (whether predicted evidence span exists verbatim in doc)
            grounded = False
            if fr.evidence_spans:
                sp = fr.evidence_spans[0]
                grounded = 0 <= sp.start < sp.end <= len(rec.document_text) and (
                    rec.document_text[sp.start : sp.end] == sp.text
                )

            if not strict_ok:
                all_ok_doc = False
                if supported:
                    supp_ok_doc = False
            if supported:
                has_supp = True

            rows.append(
                {
                    "record_id": rec.record_id,
                    "source_dataset": rec.source_dataset,
                    "language": rec.language,
                    "schema_family": rec.schema_family,
                    "field_name": fname,
                    "field_type": spec.type.value,
                    "supported": supported,
                    "expected_status": lbl.status.value,
                    "expected_value": lbl.value,
                    "pred_status": fr.status.value,
                    "pred_value": fr.value,
                    "abstained": fr.abstained,
                    "p_null": fr.p_null,
                    "p_correct": fr.p_correct,
                    "route": fr.route,
                    "reach_status": ft.reach_status,
                    "strict_correct": strict_ok,
                    "historical_correct": hist_ok,
                    "grounded": grounded,
                    "schema_valid": fr.schema_valid,
                    "failure_reason": fr.failure_reason,
                }
            )

        if all_ok_doc:
            doc_exact_all += 1
        if has_supp and supp_ok_doc:
            doc_exact_supported += 1

    supp_rows = [r for r in rows if r["supported"]]
    n_all = len(rows)
    n_supp = len(supp_rows)
    n_docs = len(records)

    # Per-type breakdown + candidate reach + conditional selection accuracy
    by_type: dict[str, Any] = {}
    type_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        type_groups[r["field_type"]].append(r)

    for tname, trows in sorted(type_groups.items()):
        present_rows = [r for r in trows if r["expected_status"] == "present"]
        reach_rows = [r for r in present_rows if r["reach_status"] in REACHABLE_PRESENT_STATUSES]
        by_type[tname] = {
            "total": len(trows),
            "supported": sum(1 for r in trows if r["supported"]),
            "strict_correct": sum(1 for r in trows if r["strict_correct"]),
            "strict_accuracy": _pct(sum(1 for r in trows if r["strict_correct"]), len(trows)),
            "historical_accuracy": _pct(sum(1 for r in trows if r["historical_correct"]), len(trows)),
            "present_total": len(present_rows),
            "candidate_reachable": len(reach_rows),
            "candidate_recall": _pct(len(reach_rows), len(present_rows)),
            "selection_acc_given_reachable": _pct(
                sum(1 for r in reach_rows if r["strict_correct"]), len(reach_rows)
            ),
            "grounded_rate_when_present_pred": _pct(
                sum(1 for r in trows if r["pred_status"] == "present" and r["grounded"]),
                sum(1 for r in trows if r["pred_status"] == "present"),
            ),
        }

    # Per-source and unseen-schema breakdown
    by_source: dict[str, Any] = {}
    src_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in supp_rows:
        src_groups[r["source_dataset"]].append(r)
    for sname, srows in sorted(src_groups.items()):
        by_source[sname] = {
            "supported_fields": len(srows),
            "strict_accuracy": _pct(sum(1 for r in srows if r["strict_correct"]), len(srows)),
            "historical_accuracy": _pct(sum(1 for r in srows if r["historical_correct"]), len(srows)),
        }

    unseen_rows = [r for r in supp_rows if r["source_dataset"] == "clairlet/p8-unseen-nl"]
    cf_rows = [r for r in supp_rows if r["source_dataset"] == "clairlet/p8-counterfactual"]

    total_time_s = sum(latencies) / 1000.0
    summary = {
        "documents": n_docs,
        "all_requested_fields": n_all,
        "supported_fields": n_supp,
        "supported_field_coverage": _pct(n_supp, n_all),
        "supported_strict_accuracy": _pct(sum(1 for r in supp_rows if r["strict_correct"]), n_supp),
        "supported_historical_accuracy": _pct(sum(1 for r in supp_rows if r["historical_correct"]), n_supp),
        "all_requested_strict_accuracy": _pct(sum(1 for r in rows if r["strict_correct"]), n_all),
        "all_requested_historical_accuracy": _pct(sum(1 for r in rows if r["historical_correct"]), n_all),
        "doc_exact_supported": _pct(doc_exact_supported, n_docs),
        "doc_exact_all_requested": _pct(doc_exact_all, n_docs),
        "missing_value_metrics_supported": _missing_f1(supp_rows),
        "assembly_validity_rate": _pct(assembly_valid_docs, n_docs),
        "field_schema_validity_supported": _pct(sum(1 for r in supp_rows if r["schema_valid"]), n_supp),
        "unseen_schema_supported": {
            "fields": len(unseen_rows),
            "strict_accuracy": _pct(sum(1 for r in unseen_rows if r["strict_correct"]), len(unseen_rows)),
        },
        "counterfactual_supported": {
            "fields": len(cf_rows),
            "strict_accuracy": _pct(sum(1 for r in cf_rows if r["strict_correct"]), len(cf_rows)),
        },
        "per_type": by_type,
        "per_source_supported": by_source,
        "efficiency": {
            "latency_p50_ms": _quantile(latencies, 0.50),
            "latency_p95_ms": _quantile(latencies, 0.95),
            "latency_mean_ms": round(statistics.mean(latencies), 2) if latencies else 0.0,
            "docs_per_sec": round(n_docs / total_time_s, 2) if total_time_s > 0 else 0.0,
            "supported_fields_per_sec": round(n_supp / total_time_s, 2) if total_time_s > 0 else 0.0,
            "all_fields_per_sec": round(n_all / total_time_s, 2) if total_time_s > 0 else 0.0,
            "peak_allocated_vram_mb": round(peak_alloc_mb, 2),
            "peak_reserved_vram_mb": round(peak_reserved_mb, 2),
            "model_params": model_params,
            "total_encoder_passes": total_encoder_passes,
            "encoder_passes_per_doc": round(total_encoder_passes / max(1, n_docs), 3),
            "total_generated_tokens": total_generated_tokens,
            "total_candidates_scored": total_candidates_scored,
            "route_counts": dict(sorted(route_counts.items())),
        },
    }
    return summary, rows


def evaluate_system1_model(
    model: Any,
    tokenizer: Any,
    records: list[CanonicalRecord],
    *,
    max_doc_tokens: int = 1024,
    device: Any = "cuda",
    use_amp_bf16: bool = True,
    warmup_docs: int = 3,
    desc: str = "Eval System1",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run warmed-up end-to-end System 1 evaluation across records with exact device timing and VRAM tracking."""
    import torch

    model.eval()
    adm = TargetAdmissionPolicy(max_doc_tokens=max_doc_tokens, allow_train_positive_injection=False)

    # Warmup (excluded from measured latency & peak VRAM)
    for rec in records[: min(warmup_docs, len(records))]:
        extract(
            model,
            tokenizer,
            rec.document_text,
            rec.fields,
            reference_date=rec.reference_date,
            language=rec.language,
            admission=adm,
            device=device,
            use_amp_bf16=use_amp_bf16,
        )

    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    results: list[System1Result] = []
    for rec in progress_iter(records, desc=desc):
        res = extract(
            model,
            tokenizer,
            rec.document_text,
            rec.fields,
            reference_date=rec.reference_date,
            language=rec.language,
            admission=adm,
            device=device,
            use_amp_bf16=use_amp_bf16,
        )
        results.append(res)

    peak_alloc = torch.cuda.max_memory_allocated() / (1024**2) if is_cuda else 0.0
    peak_res = torch.cuda.max_memory_reserved() / (1024**2) if is_cuda else 0.0
    model_params = model.parameter_summary()["total_params"] if hasattr(model, "parameter_summary") else 0

    return score_system1_results(
        records,
        results,
        tokenizer,
        max_doc_tokens=max_doc_tokens,
        peak_alloc_mb=peak_alloc,
        peak_reserved_mb=peak_res,
        model_params=model_params,
    )


def evaluate_deterministic_control(
    tokenizer: Any,
    records: list[CanonicalRecord],
    *,
    max_doc_tokens: int = 1024,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate the zero-neural deterministic candidate-selection baseline on the exact same cohort."""
    adm = TargetAdmissionPolicy(max_doc_tokens=max_doc_tokens, allow_train_positive_injection=False)
    results = [
        extract_deterministic_candidate_control(
            rec.document_text,
            rec.fields,
            tokenizer=tokenizer,
            reference_date=rec.reference_date,
            language=rec.language,
            admission=adm,
        )
        for rec in records
    ]
    return score_system1_results(records, results, tokenizer, max_doc_tokens=max_doc_tokens)
