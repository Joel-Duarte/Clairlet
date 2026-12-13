"""Adjudication tiers, teacher disagreement tracking, and stratified audit sampling."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from clairlet.schemas.canonical import (
    CanonicalRecord,
    FieldLabel,
    TeacherAgreementSummary,
    TeacherRun,
    VerificationTier,
)
from clairlet.verification.verifiers import (
    classify_prediction_error,
    values_match,
    verify_record,
)


def adjudicate_record(record: CanonicalRecord) -> CanonicalRecord:
    """Validate ground-truth labels and compare latest teacher runs without overwriting verified truth."""
    outcome = verify_record(record)
    error_categories: dict[str, str] = {}

    labels = record.effective_labels()
    latest_runs: dict[str, TeacherRun] = {}
    for run in record.teacher_runs:
        if run.error is None:
            latest_runs[run.teacher_name] = run

    # Compare each teacher against verified/original ground truth
    for run in latest_runs.values():
        for fname, spec in record.fields.items():
            lbl = labels.get(fname)
            pred = run.predictions.get(fname)
            if lbl is None or pred is None:
                continue
            ok = values_match(spec, lbl, pred.value, pred.status, reference_date=record.reference_date)
            if not ok:
                error_categories[f"{run.teacher_name}:{fname}"] = classify_prediction_error(
                    spec, lbl, pred.value, pred.status, record.document_text
                )

    # Compare multiple teachers if >=2 exist
    teacher_names = sorted(latest_runs.keys())
    if len(teacher_names) >= 2:
        t1, t2 = latest_runs[teacher_names[0]], latest_runs[teacher_names[1]]
        per_field_agree: dict[str, bool] = {}
        disagreements: list[str] = []
        for fname, spec in record.fields.items():
            p1, p2 = t1.predictions.get(fname), t2.predictions.get(fname)
            if p1 is None or p2 is None:
                continue
            dummy_lbl = FieldLabel(value=p1.value, status=p1.status)
            agree = values_match(spec, dummy_lbl, p2.value, p2.status, reference_date=record.reference_date)
            per_field_agree[fname] = agree
            if not agree:
                disagreements.append(fname)
        rate = sum(per_field_agree.values()) / len(per_field_agree) if per_field_agree else None
        record.teacher_agreement = TeacherAgreementSummary(
            compared_teachers=[t1.teacher_name, t2.teacher_name],
            per_field_agreement=per_field_agree,
            overall_agreement_rate=rate,
            disagreement_fields=disagreements,
        )

    outcome.error_categories = error_categories
    record.validation = outcome
    if not outcome.is_valid:
        record.quarantined = True
        record.quarantine_reason = "failed_deterministic_verification"
        record.verification_tier = VerificationTier.REJECTED
    else:
        # Preserve highest valid tier
        tiers = set(outcome.field_tiers.values())
        if tiers == {VerificationTier.GOLD}:
            record.verification_tier = VerificationTier.GOLD
        elif VerificationTier.BRONZE not in tiers and VerificationTier.REJECTED not in tiers:
            record.verification_tier = VerificationTier.SILVER
        else:
            record.verification_tier = VerificationTier.BRONZE
    return record


def validate_dataset(records: list[CanonicalRecord]) -> tuple[list[CanonicalRecord], dict[str, Any]]:
    """Run adjudication across all records and summarize acceptance/error rates."""
    validated: list[CanonicalRecord] = []
    tier_counts: dict[str, int] = defaultdict(int)
    error_counts: dict[str, int] = defaultdict(int)
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for rec in records:
        adj = adjudicate_record(rec)
        validated.append(adj)
        t = adj.verification_tier.value
        tier_counts[t] += 1
        by_source[adj.source_dataset][t] += 1
        if adj.validation:
            for err_cat in adj.validation.error_categories.values():
                error_counts[err_cat] += 1
            for errs in adj.validation.field_errors.values():
                for e in errs:
                    error_counts[e.split(":")[0]] += 1

    summary = {
        "total": len(validated),
        "valid": sum(1 for r in validated if r.validation and r.validation.is_valid),
        "quarantined": sum(1 for r in validated if r.quarantined),
        "tier_counts": dict(tier_counts),
        "by_source": {k: dict(v) for k, v in by_source.items()},
        "error_counts": dict(error_counts),
    }
    return validated, summary


def sample_for_audit(
    records: list[CanonicalRecord], sample_size: int = 100, seed: int = 42
) -> list[dict[str, Any]]:
    """Stratified audit sampler covering agreements, disagreements, sources, and difficulties."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str, bool], list[CanonicalRecord]] = defaultdict(list)
    for rec in records:
        has_disagreement = bool(
            rec.validation and any(k for k in rec.validation.error_categories)
        ) or bool(rec.teacher_agreement and rec.teacher_agreement.disagreement_fields)
        buckets[(rec.source_dataset, rec.difficulty.value, has_disagreement)].append(rec)

    selected: list[CanonicalRecord] = []
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    idx = 0
    while len(selected) < min(sample_size, len(records)) and any(buckets.values()):
        k = keys[idx % len(keys)]
        if buckets[k]:
            selected.append(buckets[k].pop())
        idx += 1

    audit_rows: list[dict[str, Any]] = []
    for rec in selected:
        labels = rec.effective_labels()
        latest_teacher = rec.teacher_runs[-1] if rec.teacher_runs else None
        audit_rows.append(
            {
                "record_id": rec.record_id,
                "source_dataset": rec.source_dataset,
                "language": rec.language,
                "difficulty": rec.difficulty.value,
                "verification_tier": rec.verification_tier.value,
                "quarantined": rec.quarantined,
                "document_preview": rec.document_text[:280],
                "field_count": len(rec.fields),
                "ground_truth": {k: v.value for k, v in labels.items()},
                "latest_teacher": latest_teacher.teacher_name if latest_teacher else None,
                "teacher_predictions": (
                    {k: v.value for k, v in latest_teacher.predictions.items()}
                    if latest_teacher
                    else {}
                ),
                "error_categories": rec.validation.error_categories if rec.validation else {},
                "human_review_status": "pending",
                "human_notes": "",
            }
        )
    return audit_rows


def export_audit_sample(audit_rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in audit_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
