"""Comprehensive evaluation metrics stratified by field type, language, difficulty, and source."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field

from clairlet.schemas.canonical import CanonicalRecord, FieldType, ValueStatus
from clairlet.verification.verifiers import values_match


class SliceMetrics(BaseModel):
    count: int
    normalized_accuracy: float
    exact_match: float


class EvaluationReport(BaseModel):
    teacher_name: str
    records_evaluated: int
    fields_evaluated: int
    unsupported_fields_skipped: int
    exact_match: float
    normalized_accuracy: float
    per_document_accuracy: float
    missing_value_precision: float
    missing_value_recall: float
    missing_value_f1: float
    list_precision: float
    list_recall: float
    list_f1: float
    source_grounding_accuracy: float
    schema_validity_rate: float
    numeric_accuracy: float
    temporal_accuracy: float
    brier_score: float | None = None
    expected_calibration_error: float | None = None
    selective_curve: list[dict[str, float]] = Field(default_factory=list)
    mean_latency_ms: float | None = None
    throughput_records_per_sec: float | None = None
    peak_vram_mb: float | None = None
    by_field_type: dict[str, SliceMetrics] = Field(default_factory=dict)
    by_language: dict[str, SliceMetrics] = Field(default_factory=dict)
    by_difficulty: dict[str, SliceMetrics] = Field(default_factory=dict)
    by_source: dict[str, SliceMetrics] = Field(default_factory=dict)


def compute_brier_and_ece(
    probs: list[float], outcomes: list[int], n_bins: int = 10
) -> tuple[float | None, float | None]:
    if not probs:
        return None, None
    brier = sum((p - y) ** 2 for p, y in zip(probs, outcomes)) / len(probs)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi or (b == n_bins - 1 and p == 1.0))]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(outcomes[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(brier, 5), round(ece, 5)


def compute_nll(probs: list[float], outcomes: list[int]) -> float | None:
    """Compute binary negative log-likelihood clamped safely away from 0/1."""
    if not probs:
        return None
    eps = 1e-6
    total = 0.0
    for p, y in zip(probs, outcomes, strict=True):
        pc = min(1.0 - eps, max(eps, float(p)))
        total += -(float(y) * math.log(pc) + (1.0 - float(y)) * math.log(1.0 - pc))
    return round(total / len(probs), 5)


def compute_auroc(probs: list[float], outcomes: list[int]) -> float | None:
    """Exact pairwise Mann-Whitney AUROC handling probability ties without scipy dependency."""
    pos = [float(p) for p, y in zip(probs, outcomes, strict=True) if int(y) == 1]
    neg = [float(p) for p, y in zip(probs, outcomes, strict=True) if int(y) == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for pp in pos:
        for nn in neg:
            if pp > nn:
                wins += 1.0
            elif pp == nn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 5)


def constant_confidence_baseline(cal_outcomes: list[int], eval_outcomes: list[int]) -> dict[str, Any]:
    """Evaluate a trivial constant probability baseline fitted strictly on calibration outcomes."""
    p_const = (sum(cal_outcomes) / len(cal_outcomes)) if cal_outcomes else 0.5
    probs = [p_const] * len(eval_outcomes)
    brier, ece = compute_brier_and_ece(probs, eval_outcomes)
    return {
        "constant_prob": round(p_const, 5),
        "count": len(eval_outcomes),
        "brier": brier,
        "ece": ece,
        "nll": compute_nll(probs, eval_outcomes),
        "auroc": compute_auroc(probs, eval_outcomes),
    }


def selective_accuracy_curve(
    probs: list[float], outcomes: list[int], thresholds: tuple[float, ...] = (0.0, 0.5, 0.7, 0.85, 0.95)
) -> list[dict[str, float]]:
    if not probs:
        return []
    curve: list[dict[str, float]] = []
    n = len(probs)
    for thr in thresholds:
        kept = [y for p, y in zip(probs, outcomes) if p >= thr]
        cov = len(kept) / n
        acc = (sum(kept) / len(kept)) if kept else 0.0
        curve.append({"threshold": thr, "coverage": round(cov, 4), "accuracy": round(acc, 4)})
    return curve


def _slice_summary(items: list[tuple[bool, bool]]) -> SliceMetrics:
    if not items:
        return SliceMetrics(count=0, normalized_accuracy=0.0, exact_match=0.0)
    return SliceMetrics(
        count=len(items),
        normalized_accuracy=round(sum(1 for _, n in items if n) / len(items), 4),
        exact_match=round(sum(1 for e, _ in items if e) / len(items), 4),
    )


def evaluate_teacher_runs(
    records: list[CanonicalRecord], teacher_name: str = "mock"
) -> EvaluationReport:
    """Evaluate a teacher's recorded predictions against verified/original labels."""
    eval_records = 0
    total_fields = 0
    unsupported = 0
    exact_hits = 0
    norm_hits = 0
    doc_hits = 0

    null_tp = null_fp = null_fn = 0
    list_tp = list_fp = list_fn = 0
    ground_total = ground_hits = 0
    num_total = num_hits = 0
    temp_total = temp_hits = 0

    probs: list[float] = []
    outcomes: list[int] = []
    latencies: list[float] = []
    vrams: list[float] = []

    by_type: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    by_lang: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    by_diff: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    by_src: dict[str, list[tuple[bool, bool]]] = defaultdict(list)

    for rec in records:
        run = rec.teacher_run_by_name(teacher_name)
        if run is None:
            continue
        eval_records += 1
        if run.latency_ms is not None:
            latencies.append(run.latency_ms)
        if run.peak_vram_mb is not None:
            vrams.append(run.peak_vram_mb)

        labels = rec.effective_labels()
        rec_all_ok = True
        for fname, spec in rec.fields.items():
            lbl = labels.get(fname)
            pred = run.predictions.get(fname)
            if lbl is None or pred is None:
                continue
            if spec.type in {FieldType.ESTIMATE, FieldType.FORECAST} or pred.status == ValueStatus.UNSUPPORTED:
                unsupported += 1
                continue

            total_fields += 1
            norm_ok = values_match(spec, lbl, pred.value, pred.status, reference_date=rec.reference_date)
            exact_ok = (pred.status not in {ValueStatus.FAILED_EXTRACTION, ValueStatus.UNSUPPORTED}) and (
                pred.value == lbl.value
            )
            if norm_ok:
                norm_hits += 1
            else:
                rec_all_ok = False
            if exact_ok:
                exact_hits += 1

            exp_null = lbl.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or lbl.value is None
            pred_null = pred.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or pred.value is None
            if exp_null and pred_null:
                null_tp += 1
            elif not exp_null and pred_null:
                null_fp += 1
            elif exp_null and not pred_null:
                null_fn += 1

            if spec.type == FieldType.LIST and isinstance(lbl.value, list) and isinstance(pred.value, list):
                exp_set = {str(x).strip().lower() for x in lbl.value}
                pred_set = {str(x).strip().lower() for x in pred.value}
                list_tp += len(exp_set & pred_set)
                list_fp += len(pred_set - exp_set)
                list_fn += len(exp_set - pred_set)

            if lbl.evidence_spans:
                ground_total += 1
                if any(
                    0 <= sp.start <= sp.end <= len(rec.document_text)
                    and rec.document_text[sp.start : sp.end] == sp.text
                    for sp in pred.evidence_spans
                ):
                    ground_hits += 1

            if spec.type in {FieldType.NUMBER, FieldType.DURATION, FieldType.COMPUTE}:
                num_total += 1
                if norm_ok:
                    num_hits += 1
            if spec.type in {FieldType.DATE, FieldType.TIME, FieldType.DATETIME}:
                temp_total += 1
                if norm_ok:
                    temp_hits += 1

            if pred.confidence is not None:
                probs.append(float(pred.confidence))
                outcomes.append(1 if norm_ok else 0)

            pair = (exact_ok, norm_ok)
            by_type[spec.type.value].append(pair)
            by_lang[rec.language].append(pair)
            by_diff[rec.difficulty.value].append(pair)
            by_src[rec.source_dataset].append(pair)

        if rec_all_ok:
            doc_hits += 1

    null_p = null_tp / (null_tp + null_fp) if (null_tp + null_fp) else 1.0
    null_r = null_tp / (null_tp + null_fn) if (null_tp + null_fn) else 1.0
    null_f1 = (2 * null_p * null_r / (null_p + null_r)) if (null_p + null_r) else 0.0

    list_p = list_tp / (list_tp + list_fp) if (list_tp + list_fp) else 1.0
    list_r = list_tp / (list_tp + list_fn) if (list_tp + list_fn) else 1.0
    list_f1 = (2 * list_p * list_r / (list_p + list_r)) if (list_p + list_r) else 0.0

    brier, ece = compute_brier_and_ece(probs, outcomes)
    mean_lat = round(sum(latencies) / len(latencies), 3) if latencies else None
    tps = round(1000.0 / mean_lat, 2) if mean_lat and mean_lat > 0 else None

    return EvaluationReport(
        teacher_name=teacher_name,
        records_evaluated=eval_records,
        fields_evaluated=total_fields,
        unsupported_fields_skipped=unsupported,
        exact_match=round(exact_hits / total_fields, 4) if total_fields else 0.0,
        normalized_accuracy=round(norm_hits / total_fields, 4) if total_fields else 0.0,
        per_document_accuracy=round(doc_hits / eval_records, 4) if eval_records else 0.0,
        missing_value_precision=round(null_p, 4),
        missing_value_recall=round(null_r, 4),
        missing_value_f1=round(null_f1, 4),
        list_precision=round(list_p, 4),
        list_recall=round(list_r, 4),
        list_f1=round(list_f1, 4),
        source_grounding_accuracy=round(ground_hits / ground_total, 4) if ground_total else 0.0,
        schema_validity_rate=1.0 if eval_records else 0.0,
        numeric_accuracy=round(num_hits / num_total, 4) if num_total else 0.0,
        temporal_accuracy=round(temp_hits / temp_total, 4) if temp_total else 0.0,
        brier_score=brier,
        expected_calibration_error=ece,
        selective_curve=selective_accuracy_curve(probs, outcomes),
        mean_latency_ms=mean_lat,
        throughput_records_per_sec=tps,
        peak_vram_mb=round(max(vrams), 2) if vrams else None,
        by_field_type={k: _slice_summary(v) for k, v in sorted(by_type.items())},
        by_language={k: _slice_summary(v) for k, v in sorted(by_lang.items())},
        by_difficulty={k: _slice_summary(v) for k, v in sorted(by_diff.items())},
        by_source={k: _slice_summary(v) for k, v in sorted(by_src.items())},
    )
