"""Phase 17 evaluation scoring, paired comparison, calibration, and decision rules.

All scoring rules, threshold grids, milestone selection criteria, and regression
tolerances are pure functions designed to be frozen prior to GPU training.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from typing import Any

from clairlet.runtime.flash import (
    FLASH_COMMON_TYPES,
    match_flash_prediction,
)
from clairlet.runtime.list_member_evidence import score_list_member_evidence
from clairlet.schemas.canonical import CanonicalRecord, FieldLabel, FieldSpec, ValueStatus

PHASE17_DENOMINATORS: dict[str, set[str] | None] = {
    "C5": set(FLASH_COMMON_TYPES),
    "Sup7": {"text", "number", "date", "boolean", "enum", "list", "object"},
    "Sup8": {"text", "number", "date", "boolean", "enum", "list", "object", "duration"},
    "Sup9": {"text", "number", "date", "boolean", "enum", "list", "object", "duration", "time"},
    "All-Req": None,
}

# Frozen predeclared quantitative regression tolerances and research criteria (Section 8).
PHASE17_SUCCESS_CRITERIA: dict[str, Any] = {
    "version": "phase17-protocol-1.0.0",
    "milestone_selection_rule": {
        "cohort": "search_only",
        "primary_metric": "mean_matched_search_composite",
        "components": {
            "squad_search_accepted_text_accuracy": 0.50,
            "phase14_hotpot_search_all_accuracy": 0.25,
            "phase13_search_sup9_accuracy": 0.25,
        },
        "tie_breaker": "lower_milestone_tokens_then_higher_squad_search_accepted_text_accuracy",
        "matched_arm_comparison_rule": (
            "Primary A vs C comparison is always conducted at matched supervised-token milestones "
            "(6000, 12000, 18000, 24000) across all three paired seeds (17017, 17018, 17019), "
            "plus per-arm search-selected milestone reported separately without selecting best seed on held-out data."
        ),
    },
    "calibration_grid": {
        "min_target_coverage": 0.80,
        "threshold_grid": [round(i * 0.05, 2) for i in range(21)],
        "min_examples_per_type_for_platt": 16,
        "require_both_classes_for_calibration": True,
        "positive_only_squad_claim_guard": (
            "SQuAD calibration contains present text positives only (0 missing rows); "
            "it supports present-text correctness confidence diagnostics only and cannot "
            "establish comprehensive or missingness calibration."
        ),
    },
    "regression_tolerances": {
        "squad_present_text_min_mean_gain_pp": 1.0,
        "squad_present_text_require_all_seeds_nonnegative": True,
        "false_missingness_meaningful_reduction_pp": 2.0,
        "max_false_presence_increase_pp": 3.0,
        "max_boolean_true_regression_pp": 3.0,
        "max_boolean_false_regression_pp": 3.0,
        "max_boolean_false_as_null_increase_pp": 3.0,
        "max_typed_list_regression_pp": 2.0,
        "max_typed_object_regression_pp": 2.0,
        "max_typed_temporal_regression_pp": 2.0,
        "max_sup9_regression_pp": 1.5,
        "max_structural_validity_regression_pp": 0.5,
        "max_latency_p50_ratio_vs_A": 1.10,
    },
    "release_gates_unchanged": {
        "all_requested_target": 0.85,
        "requires_comprehensive_natural_benchmark": True,
        "requires_independent_human_adjudication": True,
        "requires_original_non_inferiority": True,
        "canonical_test_sealed": True,
    },
}


def record_family_key(record: CanonicalRecord) -> str:
    """Return the true document-family key for family-clustered uncertainty."""
    prov_group = record.provenance.get("phase16_split_group")
    if isinstance(prov_group, str) and prov_group.strip():
        return prov_group.strip()
    if record.split_group_id and record.split_group_id.strip():
        return record.split_group_id.strip()
    return record.schema_family


def _norm_text(value: Any) -> str:
    return " ".join(str(value).split()).casefold()


def exact_primary_text_match(label: FieldLabel, pred_row: dict[str, Any]) -> bool:
    """Exact match against the primary gold text string (excluding accepted_alternatives)."""
    pred_state = str(pred_row.get("state", "invalid")).casefold()
    exp_absent = label.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL} or label.value is None
    pred_absent = pred_state in {"missing", "explicit_null", "null"} or pred_row.get("value") is None
    if exp_absent and pred_absent:
        return True
    if exp_absent != pred_absent or pred_state != "present":
        return False
    return _norm_text(label.value) == _norm_text(pred_row.get("value"))


def score_field_prediction(
    record: CanonicalRecord,
    name: str,
    spec: FieldSpec,
    label: FieldLabel,
    pred_row: dict[str, Any],
) -> dict[str, Any]:
    """Produce a complete per-field evaluation record with exact, accepted, status, and evidence metrics."""
    kind = spec.type.value
    accepted_correct = bool(match_flash_prediction(spec, label, pred_row, record.reference_date))
    exact_text = exact_primary_text_match(label, pred_row) if kind == "text" else accepted_correct
    pred_state = str(pred_row.get("state", "invalid")).casefold()
    gold_missing = label.status in {ValueStatus.MISSING, ValueStatus.EXPLICIT_NULL}
    pred_missing = pred_state in {"missing", "explicit_null", "null"}
    gold_present = label.status == ValueStatus.PRESENT
    pred_present = pred_state == "present"
    valid = bool(pred_row.get("valid"))
    member_evidence_score = (
        score_list_member_evidence(record, spec, label, pred_row)
        if kind == "list"
        else None
    )

    # Evidence reachability and exact evidence match
    evidence_exact: bool | None = None
    evidence_overlap: bool | None = None
    if gold_present and label.evidence_spans:
        observed = {tuple(span) for span in pred_row.get("spans", [])}
        wanted = {(span.start, span.end) for span in label.evidence_spans}
        evidence_exact = wanted.issubset(observed)
        evidence_overlap = any(a < d and c < b for a, b in observed for c, d in wanted)

    return {
        "record_id": record.record_id,
        "family": record_family_key(record),
        "schema_family": record.schema_family,
        "source": record.source_dataset,
        "field_name": name,
        "type": kind,
        "gold_status": label.status.value,
        "gold_value": label.value,
        "accepted_alternatives": list(label.accepted_alternatives),
        "pred_status": pred_state,
        "pred_value": pred_row.get("value"),
        "correct": accepted_correct,
        "exact_primary_correct": exact_text,
        "valid": valid,
        "gold_present": gold_present,
        "pred_present": pred_present,
        "gold_missing": gold_missing,
        "pred_missing": pred_missing,
        "evidence_exact": evidence_exact,
        # Kept for historical comparison; list fields also have occurrence-aware scores.
        "legacy_flat_offset_coverage": evidence_exact,
        "evidence_overlap": evidence_overlap,
        "joint_value_evidence": (
            bool(accepted_correct and evidence_exact) if evidence_exact is not None else None
        ),
        "confidence": pred_row.get("confidence"),
        "raw_confidence": pred_row.get("raw_confidence"),
        "confidence_including_terminal": pred_row.get("confidence_including_terminal"),
        "route": pred_row.get("route"),
        "finish": pred_row.get("finish"),
        "member_evidence_status": pred_row.get("member_evidence_status"),
        "member_evidence_score": member_evidence_score,
        "cf_group": record.provenance.get("cf_group"),
        "cf_changed_keys": list(record.provenance.get("cf_changed_keys", [])),
    }


def _rate(num: int, den: int) -> float | None:
    return num / den if den > 0 else None


def summarize_scored_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute comprehensive metrics over a list of scored field rows."""
    n = len(rows)
    correct = sum(int(r["correct"]) for r in rows)
    exact_primary = sum(int(r["exact_primary_correct"]) for r in rows)
    valid = sum(int(r["valid"]) for r in rows)

    # Present / missingness breakdown
    gold_present_rows = [r for r in rows if r["gold_present"]]
    gold_missing_rows = [r for r in rows if r["gold_missing"]]
    present_recalled_correct = sum(int(r["correct"]) for r in gold_present_rows)
    present_predicted_present = sum(int(r["pred_present"]) for r in gold_present_rows)
    false_missing_n = sum(int(r["pred_missing"]) for r in gold_present_rows)
    false_present_n = sum(int(r["pred_present"]) for r in gold_missing_rows)

    miss_tp = sum(int(r["gold_missing"] and r["pred_missing"]) for r in rows)
    miss_fp = sum(int((not r["gold_missing"]) and r["pred_missing"]) for r in rows)
    miss_fn = sum(int(r["gold_missing"] and (not r["pred_missing"])) for r in rows)
    miss_prec = _rate(miss_tp, miss_tp + miss_fp)
    miss_rec = _rate(miss_tp, miss_tp + miss_fn)
    miss_f1 = (
        2.0 * miss_prec * miss_rec / (miss_prec + miss_rec)
        if miss_prec is not None and miss_rec is not None and (miss_prec + miss_rec) > 0
        else (0.0 if (miss_tp + miss_fp + miss_fn) > 0 else None)
    )

    # Text-specific exact vs accepted-equivalent
    text_rows = [r for r in rows if r["type"] == "text"]
    text_exact = sum(int(r["exact_primary_correct"]) for r in text_rows)
    text_accepted = sum(int(r["correct"]) for r in text_rows)

    # Boolean breakdown
    bool_rows = [r for r in rows if r["type"] == "boolean"]
    bool_true = [r for r in bool_rows if r["gold_present"] and r["gold_value"] is True]
    bool_false = [r for r in bool_rows if r["gold_present"] and r["gold_value"] is False]
    bool_miss = [r for r in bool_rows if r["gold_missing"]]
    bool_false_as_null = sum(int(r["pred_missing"]) for r in bool_false)
    bool_miss_tp = sum(int(r["gold_missing"] and r["pred_missing"]) for r in bool_rows)
    bool_miss_fp = sum(int((not r["gold_missing"]) and r["pred_missing"]) for r in bool_rows)
    bool_miss_fn = sum(int(r["gold_missing"] and (not r["pred_missing"])) for r in bool_rows)
    bm_p = _rate(bool_miss_tp, bool_miss_tp + bool_miss_fp)
    bm_r = _rate(bool_miss_tp, bool_miss_tp + bool_miss_fn)
    bm_f1 = (
        2.0 * bm_p * bm_r / (bm_p + bm_r)
        if bm_p is not None and bm_r is not None and (bm_p + bm_r) > 0
        else (0.0 if (bool_miss_tp + bool_miss_fp + bool_miss_fn) > 0 else None)
    )

    # Evidence and joint value/evidence
    ev_rows = [r for r in rows if r["evidence_exact"] is not None]
    ev_exact_n = sum(int(bool(r["evidence_exact"])) for r in ev_rows)
    ev_overlap_n = sum(int(bool(r["evidence_overlap"])) for r in ev_rows)
    joint_n = sum(int(bool(r["joint_value_evidence"])) for r in ev_rows)

    # Occurrence-aware list evidence, with unsupported alignments visible in coverage.
    list_rows = [r for r in rows if r["type"] == "list"]
    member_evidence_rows = [
        r for r in list_rows if isinstance(r.get("member_evidence_score"), dict)
    ]
    member_scores = [r["member_evidence_score"] for r in member_evidence_rows]
    member_expected = sum(int(score["expected_members"]) for score in member_scores)
    member_emitted = sum(int(score["emitted_members"]) for score in member_scores)
    member_matched = sum(int(score["matched_members"]) for score in member_scores)
    member_complete = sum(int(bool(score["support_complete"])) for score in member_scores)
    member_joint = sum(
        int(bool(row["correct"]) and bool(row["member_evidence_score"]["support_complete"]))
        for row in member_evidence_rows
    )
    member_contract_count = sum(
        int(row.get("member_evidence_status") in {"surface_aligned_unverified", "empty_list"})
        for row in list_rows
    )

    # Counterfactual changed vs invariant
    cf_rows = [r for r in rows if r.get("cf_group")]
    cf_changed = [r for r in cf_rows if r["field_name"] in set(r.get("cf_changed_keys", []))]
    cf_invariant = [r for r in cf_rows if r["field_name"] not in set(r.get("cf_changed_keys", []))]

    # Denominators
    denominators: dict[str, Any] = {}
    for dname, allowed in PHASE17_DENOMINATORS.items():
        sub = rows if allowed is None else [r for r in rows if r["type"] in allowed]
        sub_c = sum(int(r["correct"]) for r in sub)
        sub_v = sum(int(r["valid"]) for r in sub)
        denominators[dname] = {
            "correct": sub_c,
            "total": len(sub),
            "accuracy": _rate(sub_c, len(sub)),
            "valid": sub_v,
            "structural_validity": _rate(sub_v, len(sub)),
        }

    # Per-type breakdown
    by_type: dict[str, Any] = {}
    grouped_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped_type[r["type"]].append(r)
    for kind, sub in sorted(grouped_type.items()):
        sc = sum(int(r["correct"]) for r in sub)
        sv = sum(int(r["valid"]) for r in sub)
        se = [r for r in sub if r["evidence_exact"] is not None]
        sj = sum(int(bool(r["joint_value_evidence"])) for r in se)
        by_type[kind] = {
            "correct": sc,
            "total": len(sub),
            "accuracy": _rate(sc, len(sub)),
            "valid": sv,
            "structural_validity": _rate(sv, len(sub)),
            "evidence_total": len(se),
            "joint_value_evidence_accuracy": _rate(sj, len(se)),
        }

    # Temporal aggregate (date + time + duration)
    temporal_rows = [r for r in rows if r["type"] in {"date", "time", "duration"}]
    temporal_c = sum(int(r["correct"]) for r in temporal_rows)

    return {
        "fields": n,
        "families": len({r["family"] for r in rows}),
        "correct": correct,
        "accuracy": _rate(correct, n),
        "exact_primary_correct": exact_primary,
        "exact_primary_accuracy": _rate(exact_primary, n),
        "valid": valid,
        "structural_validity": _rate(valid, n),
        "text": {
            "total": len(text_rows),
            "exact_primary_correct": text_exact,
            "exact_primary_accuracy": _rate(text_exact, len(text_rows)),
            "accepted_equivalent_correct": text_accepted,
            "accepted_equivalent_accuracy": _rate(text_accepted, len(text_rows)),
        },
        "present_and_missing": {
            "gold_present_total": len(gold_present_rows),
            "present_value_recall_exact_or_accepted": _rate(
                present_recalled_correct, len(gold_present_rows)
            ),
            "present_predicted_present_rate": _rate(
                present_predicted_present, len(gold_present_rows)
            ),
            "false_missing_count": false_missing_n,
            "false_missing_rate": _rate(false_missing_n, len(gold_present_rows)),
            "gold_missing_total": len(gold_missing_rows),
            "false_present_count": false_present_n,
            "false_present_rate": _rate(false_present_n, len(gold_missing_rows)),
            "missing_tp": miss_tp,
            "missing_fp": miss_fp,
            "missing_fn": miss_fn,
            "missing_precision": miss_prec,
            "missing_recall": miss_rec,
            "missing_f1": miss_f1,
        },
        "boolean": {
            "total": len(bool_rows),
            "true_total": len(bool_true),
            "true_correct": sum(int(r["correct"]) for r in bool_true),
            "true_accuracy": _rate(sum(int(r["correct"]) for r in bool_true), len(bool_true)),
            "false_total": len(bool_false),
            "false_correct": sum(int(r["correct"]) for r in bool_false),
            "false_accuracy": _rate(sum(int(r["correct"]) for r in bool_false), len(bool_false)),
            "false_as_null": bool_false_as_null,
            "false_as_null_rate": _rate(bool_false_as_null, len(bool_false)),
            "missing_total": len(bool_miss),
            "missing_tp": bool_miss_tp,
            "missing_fp": bool_miss_fp,
            "missing_fn": bool_miss_fn,
            "missing_precision": bm_p,
            "missing_recall": bm_r,
            "missing_f1": bm_f1,
        },
        "counterfactual": {
            "changed_total": len(cf_changed),
            "changed_correct": sum(int(r["correct"]) for r in cf_changed),
            "changed_accuracy": _rate(
                sum(int(r["correct"]) for r in cf_changed), len(cf_changed)
            ),
            "invariant_total": len(cf_invariant),
            "invariant_correct": sum(int(r["correct"]) for r in cf_invariant),
            "invariant_accuracy": _rate(
                sum(int(r["correct"]) for r in cf_invariant), len(cf_invariant)
            ),
        },
        "evidence": {
            "evidence_total": len(ev_rows),
            "evidence_exact_count": ev_exact_n,
            "evidence_exact_rate": _rate(ev_exact_n, len(ev_rows)),
            "evidence_overlap_count": ev_overlap_n,
            "evidence_overlap_rate": _rate(ev_overlap_n, len(ev_rows)),
            "joint_value_evidence_count": joint_n,
            "joint_value_evidence_accuracy": _rate(joint_n, len(ev_rows)),
        },
        "legacy_flat_offset_coverage": {
            "evidence_total": len(ev_rows),
            "covered_count": ev_exact_n,
            "coverage_rate": _rate(ev_exact_n, len(ev_rows)),
        },
        "member_evidence": {
            "requested_list_fields": len(list_rows),
            "prediction_contract_fields": member_contract_count,
            "scored_fields": len(member_evidence_rows),
            "scored_field_coverage": _rate(len(member_evidence_rows), len(list_rows)),
            "expected_members": member_expected,
            "emitted_members": member_emitted,
            "matched_members": member_matched,
            "missing_members": sum(int(score["missing_members"]) for score in member_scores),
            "extra_members": sum(int(score["extra_members"]) for score in member_scores),
            "extra_citations": sum(int(score["extra_citations"]) for score in member_scores),
            "wrong_row_citations": sum(int(score["wrong_row_citations"]) for score in member_scores),
            "reused_citations": sum(int(score["reused_citations"]) for score in member_scores),
            "occurrence_precision": _rate(member_matched, member_emitted),
            "occurrence_recall": _rate(member_matched, member_expected),
            "support_complete_fields": member_complete,
            "support_complete_rate_scored": _rate(member_complete, len(member_evidence_rows)),
            "joint_correct_and_complete_fields": member_joint,
            "joint_correct_and_complete_rate_all_list_fields": _rate(member_joint, len(list_rows)),
            "alignment_status_counts": dict(
                Counter(
                    str(row.get("member_evidence_status", "not_provided"))
                    for row in list_rows
                )
            ),
        },
        "temporal": {
            "total": len(temporal_rows),
            "correct": temporal_c,
            "accuracy": _rate(temporal_c, len(temporal_rows)),
        },
        "denominators": denominators,
        "by_type": by_type,
    }


def _mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant pairs (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return min(1.0, 2.0 * tail)


def paired_field_comparison(
    rows_c: list[dict[str, Any]],
    rows_a: list[dict[str, Any]],
    *,
    metric_key: str = "correct",
    seed: int = 17017,
    bootstrap_n: int = 10000,
) -> dict[str, Any]:
    """Compare aligned C vs A field predictions with transitions, McNemar p, and family-clustered bootstrap."""
    by_key_a = {(r["record_id"], r["field_name"]): r for r in rows_a}
    by_key_c = {(r["record_id"], r["field_name"]): r for r in rows_c}
    keys = sorted(set(by_key_a) & set(by_key_c))
    if len(keys) != len(by_key_a) or len(keys) != len(by_key_c):
        raise ValueError(
            f"Denominator mismatch in paired comparison: A={len(by_key_a)}, C={len(by_key_c)}, overlap={len(keys)}"
        )
    if not keys:
        return {"n": 0, "families": 0, "delta_c_minus_a": None, "ci95": None}

    both_right = both_wrong = c_wins = a_wins = 0
    fam_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])  # [c_hits, a_hits, count]
    for key in keys:
        rc, ra = by_key_c[key], by_key_a[key]
        vc = int(bool(rc[metric_key]))
        va = int(bool(ra[metric_key]))
        if vc and va:
            both_right += 1
        elif vc and not va:
            c_wins += 1
        elif (not vc) and va:
            a_wins += 1
        else:
            both_wrong += 1
        st = fam_stats[rc["family"]]
        st[0] += vc
        st[1] += va
        st[2] += 1

    families = sorted(fam_stats)
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(bootstrap_n):
        sample = [rng.choice(families) for _ in families]
        ch = sum(fam_stats[f][0] for f in sample)
        ah = sum(fam_stats[f][1] for f in sample)
        tot = sum(fam_stats[f][2] for f in sample)
        deltas.append((ch - ah) / tot)
    deltas.sort()
    c_total = sum(v[0] for v in fam_stats.values())
    a_total = sum(v[1] for v in fam_stats.values())
    n = len(keys)
    return {
        "n": n,
        "families": len(families),
        "c_rate": c_total / n,
        "a_rate": a_total / n,
        "delta_c_minus_a": (c_total - a_total) / n,
        "ci95": [deltas[int(0.025 * bootstrap_n)], deltas[min(bootstrap_n - 1, int(0.975 * bootstrap_n))]],
        "transitions": {
            "both_correct": both_right,
            "c_only_correct": c_wins,
            "a_only_correct": a_wins,
            "both_wrong": both_wrong,
            "net_c_gain_fields": c_wins - a_wins,
        },
        "mcnemar_exact_p": _mcnemar_exact_p(c_wins, a_wins),
        "bootstrap_resamples": bootstrap_n,
    }


def aggregate_seed_deltas(per_seed_values: dict[str, float | None]) -> dict[str, Any]:
    """Summarize paired C - A deltas across seeds without cherry-picking."""
    valid = {k: v for k, v in sorted(per_seed_values.items()) if v is not None}
    vals = list(valid.values())
    if not vals:
        return {"seeds": valid, "mean": None, "std": None, "min": None, "max": None, "all_positive": None}
    return {
        "seeds": valid,
        "mean": statistics.mean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
        "all_positive": all(v > 0 for v in vals),
        "all_nonnegative": all(v >= 0 for v in vals),
    }


def _auc(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ordered = sorted(zip(scores, labels, strict=True))
    rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = (index + 1 + end) / 2.0
        rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def calibration_diagnostics(
    rows: list[dict[str, Any]],
    *,
    min_coverage: float = 0.80,
    threshold_grid: list[float] | None = None,
) -> dict[str, Any]:
    """Compute confidence calibration diagnostics only on supported types and statuses."""
    grid = threshold_grid or PHASE17_SUCCESS_CRITERIA["calibration_grid"]["threshold_grid"]
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_type[row["type"]].append(row)

    result: dict[str, Any] = {}
    supported_types: list[str] = []
    underpowered_types: list[str] = []
    for kind, subset in sorted(by_type.items()):
        scored = [r for r in subset if isinstance(r.get("confidence"), (int, float))]
        scores = [float(r["confidence"]) for r in scored]
        labels = [int(bool(r["correct"])) for r in scored]
        statuses_present = sorted({str(r["gold_status"]) for r in subset})
        has_both_outcomes = len(set(labels)) >= 2
        has_missing_status = any(s in {"missing", "explicit_null"} for s in statuses_present)

        ece: float | None = None
        brier: float | None = None
        if scores:
            brier = sum((s - y) ** 2 for s, y in zip(scores, labels, strict=True)) / len(scores)
            bins: list[list[tuple[float, int]]] = [[] for _ in range(10)]
            for s, y in zip(scores, labels, strict=True):
                bins[min(9, int(max(0.0, min(0.999999, s)) * 10))].append((s, y))
            ece = sum(
                len(b) / len(scores) * abs(sum(s for s, _ in b) / len(b) - sum(y for _, y in b) / len(b))
                for b in bins
                if b
            )

        locked_threshold: dict[str, Any]
        if len(scored) < 16 or not has_both_outcomes:
            underpowered_types.append(kind)
            locked_threshold = {
                "status": "fixed_uncalibrated_underpowered",
                "threshold": None,
                "reason": (
                    f"n={len(scored)} (<16) or single outcome class ({set(labels)}); "
                    "threshold left fixed per protocol"
                ),
            }
        else:
            supported_types.append(kind)
            choices = []
            for thr in grid:
                acc_rows = [r for r in scored if float(r["confidence"]) >= thr]
                cov = len(acc_rows) / len(scored)
                if cov >= min_coverage and acc_rows:
                    sel_acc = sum(int(bool(r["correct"])) for r in acc_rows) / len(acc_rows)
                    choices.append((sel_acc, thr, cov, len(acc_rows)))
            if choices:
                sel_acc, thr, cov, acc_n = max(choices, key=lambda x: (x[0], x[1]))
                locked_threshold = {
                    "status": "calibrated",
                    "threshold": thr,
                    "coverage": cov,
                    "accepted_n": acc_n,
                    "selective_accuracy": sel_acc,
                }
            else:
                locked_threshold = {
                    "status": "calibrated_fallback_zero",
                    "threshold": 0.0,
                    "coverage": 1.0,
                    "accepted_n": len(scored),
                    "selective_accuracy": sum(labels) / len(labels),
                }

        result[kind] = {
            "n": len(subset),
            "scored_n": len(scored),
            "gold_statuses_represented": statuses_present,
            "missing_status_represented": has_missing_status,
            "accuracy": _rate(sum(labels), len(labels)),
            "auroc_correctness": _auc(scores, labels),
            "brier": brier,
            "ece_10bin": ece,
            "selective_threshold": locked_threshold,
        }

    all_types = {"text", "number", "date", "time", "duration", "boolean", "enum", "object", "list"}
    return {
        "supported_calibrated_types": sorted(supported_types),
        "underpowered_or_fixed_types": sorted(underpowered_types),
        "unrepresented_types": sorted(all_types - set(by_type)),
        "by_type": result,
    }
